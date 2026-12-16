"""Rebuild only missing seed stages, preserving the input and physical radius."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import trimesh
from skimage.measure import marching_cubes
from seed_geometry import parameters,canonical_mesh,save_mesh
from exact_cleanup import clean
from native_geometry import audit_mesh
from construction_state import ContinuousClosingState
from implicit_collision import ImplicitClosingOracle
from cache_accel import GridCacheAccel
from continuous_surface_sampler import FeatureSurfaceSampler

def prepare(seed,source,config,progress):
 started=time.perf_counter();seed=Path(seed);seed.mkdir(parents=True,exist_ok=True)
 source_mesh=trimesh.load(source,process=False,force='mesh');floor=float(source_mesh.bounds[0,2]);R=config['tool']['scaled_radius'];h=2/255
 info=dict(source=str(source),floor_z=floor,radius=R,fresh_initialization=True)
 if source_mesh.is_watertight and source_mesh.is_winding_consistent and source_mesh.volume<0:
  from regional_repair_20261024.fast_tolerance.cached_signed import CachedSignedDistance
  original_volume=float(source_mesh.volume);source_mesh.invert()
  info['input_orientation_repair']=dict(original_volume=original_volume,corrected_volume=float(source_mesh.volume),vertex_displacement=0.,operation='reverse face winding only',closed=True)
  np.savez(seed/'oriented_input.npz',vertices=source_mesh.vertices,faces=source_mesh.faces)
  if not (seed/'exact_input_sdf256.npy').exists():
   progress('ORIENTATION_CORRECTED_INPUT_SDF')
   ref=CachedSignedDistance(source_mesh.vertices,source_mesh.faces);sd=np.empty((256,)*3,np.float32);flat=sd.ravel()
   for a in range(0,len(flat),262144):
    ids=np.arange(a,min(a+262144,len(flat)));p=-1+np.c_[ids//65536,(ids//256)%256,ids%256]*h;flat[ids]=ref(p).astype(np.float32)
   if not (sd<0).any():raise RuntimeError('orientation-corrected input still has no interior grid nodes')
   np.save(seed/'exact_input_sdf256.npy',sd);info['negative_input_nodes']=int((sd<0).sum());del ref,sd
 if (seed/'state/construction_state.json').exists() and (seed/'exact_nodal256/cache.json').exists():
  progress('RESTORE_VERIFIED_INITIAL_CACHE')
  state=ContinuousClosingState.load(seed/'state',backend='gpu',expected_Rclose=R,expected_scale=config['tool']['scale'])
  oracle=ImplicitClosingOracle(state,floor_z=None);oracle.cache.load(seed/'exact_nodal256')
  phi=np.load(seed/'sdf_grid.npy');info['reused_initial_geometry']=True
 else:
  progress('INITIAL_D_EXACT_CLEANUP')
  sd=np.load(seed/'exact_input_sdf256.npy');params=parameters(R)
  level=(np.maximum(sd.astype(float),0)**2-params['threshold_squared']).astype(np.float32)
  v,f,_,_=marching_cubes(level,0,spacing=(h,)*3,method='lorensen',gradient_direction='ascent',allow_degenerate=False)
  D=trimesh.Trimesh(np.asarray(v,np.float64)-1,f,process=False)
  if D.volume<0:D.invert()
  D,cleanup=clean(D);audit=audit_mesh(D.vertices,D.faces)
  if audit['self_intersection'] or not audit['closed'] or not audit['outward']:raise RuntimeError('initial D audit failed '+str(audit))
  save_mesh(D,seed);info.update(exact_cleanup=cleanup,D_audit=audit,parameters=params)
  progress('INITIAL_CONTINUOUS_EROSION_CACHE')
  state=ContinuousClosingState(seed/'dilated_mesh.off',R,scale=config['tool']['scale'],backend='gpu')
  oracle=ImplicitClosingOracle(state,floor_z=None);oracle.cache=GridCacheAccel(oracle)
  meta=oracle.cache.save(seed/'exact_nodal256',dtype='float32',complete=True)
  ids=np.random.default_rng(20261103).choice(256**3,8192,replace=False);p=-1+np.c_[ids//65536,(ids//256)%256,ids%256]*h
  exact=oracle._signed_D_exact(p,force_reference_sign=True,return_geometry=False)['signed_distance'];values=oracle.cache.values.ravel()[ids]
  if np.max(np.abs(exact-values))>1e-12 or not np.array_equal(exact<0,values<0):raise RuntimeError('initial cache reference parity failed')
  phi=(oracle.cache.values+R).astype(np.float32);np.save(seed/'sdf_grid.npy',phi);state.attach_nodal_cache(phi,metadata=state.make_cache_metadata(phi),kind='phi');state.save(seed/'state')
  info.update(cache=meta,independent_cache_checks=len(ids),maximum_cache_error=float(np.max(np.abs(exact-values))))
 z=-1+np.arange(256)*h;clamped=np.maximum(phi,np.asarray(floor-z,np.float32)[None,None,:])
 if not clamped.min()<0<clamped.max():raise RuntimeError('initial C256 has no zero level: minimum='+str(clamped.min()))
 progress('INITIAL_MATERIAL_GUARD_SAMPLING')
 samples=FeatureSurfaceSampler(state).sample(80000,seed=20261031,min_z=floor+h);info['guard_sampling']=samples.pop('report')
 np.savez_compressed(seed/'manufacturing_domain_80000.npz',**samples)
 info.update(source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),seconds=time.perf_counter()-started)
 (seed/'COMPLETE.json').write_text(json.dumps(info,indent=2));return info
