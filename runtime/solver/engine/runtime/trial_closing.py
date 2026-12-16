"""Uniform closing with native in-memory geometry and one reusable node cache.

Only small progress/timing JSON is written here. Heavy persistence is controlled
by the caller's checkpoint policy, never by the numerical closing operator.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,gc
import numpy as np
import cupy as cp
from cupyx.scipy.ndimage import zoom
import trimesh
from skimage.measure import marching_cubes
from env import ROOT,HERE,SEED
from physical_parameters import settings
from gpu_geometry import GPUScene
from construction_state import ContinuousClosingState
from implicit_collision import ImplicitClosingOracle
from sign_seed_cache import SeedCertifiedNodalEnvelope
from nominal_R_initialization import canonical_mesh
from winding_only import CachedWindingSign
from uniform_tets import extract as extract_tetrahedra
from native_geometry import audit_mesh,InitialUnion
from exact_cleanup import clean as clean_exact_degeneracies
from source_band import CappedSourceQuery
from cache_accel import GridCacheAccel
from accelerated_union import InitialUnion as AcceleratedInitialUnion
PARAMS=settings();R=PARAMS['tool']['scaled_radius'];SCALE=PARAMS['tool']['scale']
N=PARAMS['field_resolution'];H=2/(N-1);FINE_N=N;HF=2/(FINE_N-1)
RAW_DISTANCE=SEED/'exact_input_sdf256.npy'
_INITIAL_UNION=None
_RAW_REFERENCE=None

def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
 q.write_text(json.dumps(d,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n');q.replace(p)

def initial_union():
 global _INITIAL_UNION
 if _INITIAL_UNION is None:
  initial=trimesh.load(SEED/'dilated_mesh.off',process=False,force='mesh')
  _INITIAL_UNION=AcceleratedInitialUnion(initial.vertices,initial.faces)
 return _INITIAL_UNION

def raw_reference():
 global _RAW_REFERENCE
 if _RAW_REFERENCE is None:_RAW_REFERENCE=np.load(RAW_DISTANCE,mmap_mode='r')
 return _RAW_REFERENCE

def mesh_audit(mesh):
 result=audit_mesh(mesh.vertices,mesh.faces)
 if not mesh.is_watertight or not mesh.is_winding_consistent or result['self_intersection'] or not result['closed']:
  raise RuntimeError('closing proposal is not closed embedded oriented geometry '+str(result))
 return result

class _WindingSignBuild:
 """One immutable proposal's independent sign reference, optionally overlapped.

 ctypes.CDLL releases the GIL during winding_create. The worker only reads the
 retained vertex/face buffers. Always join it before those buffers can leave
 scope, including GPU failures before the sign gate.
 """
 def __init__(self,vertices,faces,*,enabled=True,clock_origin=None):
  self.vertices=vertices;self.faces=faces;self.enabled=bool(enabled)
  self.clock_origin=time.perf_counter() if clock_origin is None else clock_origin
  self.executor=None;self.future=None;self.reference=None;self.metrics=None
 def _build(self):
  begin=time.perf_counter();reference=CachedWindingSign(self.vertices,self.faces)
  return reference,begin,time.perf_counter()
 def __enter__(self):
  self.started=time.perf_counter()
  if self.enabled:
   self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='closing-winding')
   try:self.future=self.executor.submit(self._build)
   except BaseException:
    self.executor.shutdown(wait=True);self.executor=None;raise
  return self
 def result(self):
  if self.reference is not None:return self.reference
  wait_started=time.perf_counter()
  reference,build_started,build_finished=self.future.result() if self.enabled else self._build()
  received=time.perf_counter();self.reference=reference
  self.metrics=dict(enabled=self.enabled,build_async_start_seconds=self.started-self.clock_origin if self.enabled else None,
       build_start_seconds=build_started-self.clock_origin,build_seconds=build_finished-build_started,
       wait_seconds=received-wait_started,elapsed_before_wait_seconds=wait_started-self.started,
       overlap_elapsed_seconds=max(0.,min(wait_started,build_finished)-build_started) if self.enabled else 0.,
       geometry='same immutable current raw proposal',construction_count=1)
  return reference
 def __exit__(self,exception_type,exception,traceback):
  if self.executor is not None:self.executor.shutdown(wait=True)
  return False

def close_proposal(current_phi,raw_phi,current_oracle,folder,progress=None,*,overlap_sign_build=True):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter();timing={};details={}
 report=dict(status='RAW_PROPOSAL',R_mm=PARAMS['tool']['radius_mm'],scale=SCALE,grid=N,uniform_raw_surface_lattice=FINE_N,extraction_grids=dict(control=256,source=FINE_N,D=256),
             proposal='Phi_current(x)+Q1(raw_nodes-current_nodes)(x)',accepted_geometry='max(sd_D+R,floor-z)<=0',
             original_material_union='raw proposal union original input A before dilation',timing=timing,detailed_timing=details,
             storage='memory only; no mesh or dense field saved by closing')
 def stage(label):
  report['status']=label;report['seconds']=time.perf_counter()-start;dump(folder/'closing.json',report)
  if progress:progress(label,report)
 t=time.perf_counter();delta=np.asarray(raw_phi-current_phi,np.float32)
 derivative=[float(np.max(np.abs(np.diff(delta,axis=i))))/H for i in range(3)];lip=1+np.linalg.norm(derivative)
 E=np.sqrt(3)*H/2+current_oracle.cache.node_error_bound+64*np.finfo(np.float32).eps*max(1.,float(np.max(np.abs(current_phi))))
 band=E+lip*np.sqrt(3)*HF+64*np.finfo(np.float32).eps*max(1.,float(np.max(np.abs(raw_phi))))
 def upsample(a):
  v=zoom(cp.asarray(a),FINE_N/N,output=cp.float32,order=1,prefilter=False,grid_mode=False)
  cp.cuda.get_current_stream().synchronize();return cp.asnumpy(v)
 dense=upsample(raw_phi);dd=upsample(delta);ids=np.flatnonzero(np.abs(dense.ravel())<=band)
 unsigned_safe=band+E+float(np.max(np.abs(delta)))<R
 for begin in range(0,len(ids),262144):
  idx=ids[begin:begin+262144];p=-1+np.c_[idx//(FINE_N*FINE_N),(idx//FINE_N)%FINE_N,idx%FINE_N]*HF
  if unsigned_safe:
   old=R-np.sqrt(current_oracle.state._scene.query_squared_distance(p))
   if current_oracle.floor_z is not None:old=np.maximum(old,current_oracle.floor_z-p[:,2])
  else:old=current_oracle.phi(p)
  dense.ravel()[idx]=(old+dd.ravel()[idx]).astype(np.float32)
 del dd,ids;gc.collect();details['raw_sampling_seconds']=time.perf_counter()-t
 tt=time.perf_counter();extraction_level=16*current_oracle.guard
 source_inside=dense<extraction_level
 mesh=extract_tetrahedra(dense,spacing=HF,level=extraction_level);del dense;gc.collect()
 details['raw_extraction_seconds']=time.perf_counter()-tt;tt=time.perf_counter()
 report['raw_extraction']=dict(method='globally uniform fixed six tetrahedra with shared float64 edge roots',level=extraction_level,
                              numerical_level_shift_um=extraction_level*1000/SCALE,no_local_refinement=True)
 report['raw_mesh']=dict(vertices=len(mesh.vertices),faces=len(mesh.faces),audit=mesh_audit(mesh))
 details['raw_audit_seconds']=time.perf_counter()-tt;timing['raw_surface_seconds']=time.perf_counter()-t;stage('SOURCE_DISTANCE')
 t=time.perf_counter()
 with _WindingSignBuild(mesh.vertices,mesh.faces,enabled=overlap_sign_build,clock_origin=start) as sign_build:
  tt=time.perf_counter();source=GPUScene(mesh.vertices,mesh.faces)
  details['source_scene_build_seconds']=time.perf_counter()-tt;tt=time.perf_counter()
  source_query=CappedSourceQuery(source)
  level,source_acceleration=source_query.level(source_inside,raw_reference(),R,H)
  report['source_distance_acceleration']=source_acceleration
  details['source_nodal_distance_seconds']=time.perf_counter()-tt;tt=time.perf_counter()
  ids=np.random.default_rng(20261031).choice(source_inside.size,16384,replace=False);p=-1+np.c_[ids//(N*N),(ids//N)%N,ids%N]*H
  known_distance=np.sqrt(source.query_squared_distance(p))
  sign_reference=sign_build.result();details['source_sign_build']=sign_build.metrics
  inside=sign_reference.inside(p,known_distance=known_distance);mismatch=source_inside.ravel()[ids]!=inside
  report['source_sign_audit']=dict(count=len(ids),mismatches=int(mismatch.sum()),maximum_distance_error=None,
       scope='same independent CPU winding-sign gate; redundant diagnostic CPU nearest-distance omitted',
       boundary_fallback_count=sign_reference.fallback_count,winding=sign_reference.info())
  if mismatch.any():raise RuntimeError('source sign parity failed')
  details['source_sign_audit_seconds']=time.perf_counter()-tt
 del sign_reference,sign_build
 tt=time.perf_counter();v,f,_,_=marching_cubes(level,0,spacing=(H,)*3,method='lorensen',gradient_direction='ascent',allow_degenerate=False)
 D=canonical_mesh(v-1,f)
 D,report['D_exact_cleanup']=clean_exact_degeneracies(D)
 report['unprotected_D_audit']=mesh_audit(D)
 details['dilation_extraction_audit_seconds']=time.perf_counter()-tt;tt=time.perf_counter()
 v,f,union=initial_union().union(D.vertices,D.faces);D=trimesh.Trimesh(v,f,process=False)
 report['initial_material_projection']=dict(operation='global set union with immutable initial D0 before erosion',
      exact_boolean=union,seconds=time.perf_counter()-tt,
      implication='Dnew contains D0 => erosion(Dnew,R) contains erosion(D0,R); same floor preserves containment',
      export='same17-digit exact input parsing and float64 output in memory')
 details['initial_union_seconds']=time.perf_counter()-tt
 report['D_audit']=union.get('float64_audit',union.get('audit'))
 if report['D_audit'] is None:report['D_audit']=mesh_audit(D)
 report['D']=dict(vertices=len(D.vertices),faces=len(D.faces),components=int(D.body_count))
 timing['dilation_seconds']=time.perf_counter()-t
 del source_query,source,source_inside,level,mesh;gc.collect();stage('EXACT_D_CACHE')
 t=time.perf_counter();state=ContinuousClosingState((D.vertices,D.faces),R,scale=SCALE,backend='gpu')
 oracle=ImplicitClosingOracle(state,floor_z=current_oracle.floor_z);oracle.cache=GridCacheAccel(oracle)
 def cache_progress(row):
  if row['completed_nodes']%(262144*16)==0:report['cache_progress']=row;stage('EXACT_D_CACHE')
 oracle.cache.complete(progress=cache_progress);report['accelerated_sign_cache']=oracle.cache.certificate
 phi=(oracle.cache.values+R).astype(np.float32);z=-1+np.arange(N)*H
 if oracle.floor_z is not None:phi=np.maximum(phi,np.asarray(oracle.floor_z-z,np.float32)[None,None,:])
 timing['exact_cache_seconds']=time.perf_counter()-t
 report['numerical_equivalent_D_radius_mm']=PARAMS['tool']['radius_mm']
 report['per_round_dilation']='direct positive distance-R, without the initialization squared-grid padding'
 report['reuse_contract']=dict(state_object=id(state),oracle_object=id(oracle),nodal_array_object=id(oracle.cache.values),
      field_object=id(phi),cache_complete_calls=1,cache_node_queries=oracle.cache.node_queries,next_collision_uses_returned_objects=True)
 stage('CLOSING_COMPLETE');return state,oracle,phi,report
