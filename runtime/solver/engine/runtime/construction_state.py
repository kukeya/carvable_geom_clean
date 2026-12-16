"""Continuous closing authority with an explicitly non-authoritative nodal cache.

Phi(x) = sd_D(x) + Rclose.  The 256^3 array contains node samples only;
trilinear interpolation is deliberately unavailable as a state authority.
Normals below are nearest-D construction directions, not normals estimated
by fitting a local polynomial to the nodal cache. Target points are not moved.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
import trimesh
import igl

REPO=Path(__file__).resolve().parents[2]
BALL=REPO/'engine/deps/ball'
FAST=REPO/'engine/deps/fast'
REPRESENTATION='continuous_signed_distance_to_dilated_mesh_plus_offset_v1'

class ConstructionContractError(ValueError):pass

def _digest_array(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
def _file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _signature(d):return hashlib.sha256(json.dumps({k:v for k,v in d.items() if k!='signature'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _same(a,b):return math.isclose(float(a),float(b),rel_tol=1e-13,abs_tol=1e-14)
def _points(points):
 p=np.asarray(points,np.float64);single=p.ndim==1
 if single:p=p[None,:]
 if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 points required')
 return np.ascontiguousarray(p),single

def reject_q1_consumer(consumer):
 if str(consumer).lower() in ['q1','q1_only','gridstate','trilinear_authority']:
  raise ConstructionContractError('Q1-only consumer rejected:256 nodes are samples, not the continuous surface authority')
 if consumer not in ['continuous','nodal_samples','diagnostic']:
  raise ConstructionContractError('unknown representation consumer '+str(consumer))

class ContinuousClosingState:
 def __init__(self,D_mesh,Rclose,grid256=None,*,scale=1/30,radius_mm=None,backend='auto',device=0,cache_metadata=None,cache_kind='phi',consumer='continuous',expected_mesh_sha256=None):
  reject_q1_consumer(consumer)
  if not all(math.isfinite(float(x)) and float(x)>0 for x in [Rclose,scale]):raise ValueError('positive finite calculation radius and scale required')
  self.Rclose=float(Rclose);self.scale=float(scale);self.radius_mm=self.Rclose/self.scale
  if radius_mm is not None and not _same(float(radius_mm)*self.scale,self.Rclose):raise ConstructionContractError('Rclose/physical radius/scale mismatch')
  self.source_file=None
  if isinstance(D_mesh,(str,Path)):
   self.source_file=Path(D_mesh).resolve()
   if self.source_file.suffix=='.npz':
    with np.load(self.source_file) as z:m=trimesh.Trimesh(z['vertices'],z['faces'],process=False)
   else:m=trimesh.load(self.source_file,force='mesh',process=False)
  elif isinstance(D_mesh,tuple):m=trimesh.Trimesh(*D_mesh,process=False)
  else:m=D_mesh.copy()
  self.V=np.ascontiguousarray(m.vertices,np.float64).copy();self.F=np.ascontiguousarray(m.faces,np.int64).copy()
  if not len(self.F) or not np.isfinite(self.V).all() or not m.is_watertight or not m.is_winding_consistent or m.volume<=0:raise ConstructionContractError('closed, consistently oriented, positive-volume D required')
  header=json.dumps([list(self.V.shape),list(self.F.shape)],separators=(',',':')).encode()
  self.mesh_sha256=hashlib.sha256(header+self.V.tobytes()+self.F.tobytes()).hexdigest()
  if expected_mesh_sha256 is not None and expected_mesh_sha256!=self.mesh_sha256:raise ConstructionContractError('D geometry hash mismatch')
  self.body_count=int(m.body_count);self.extent=max(1.,float(np.linalg.norm(np.ptp(self.V,axis=0))))
  self.numeric_tolerance=512*np.finfo(np.float64).eps*self.extent
  self.V.setflags(write=False);self.F.setflags(write=False)
  self._tree=None;self._winding=None;self._scene=None;self._triangles=None;self._triangle_bounds=None
  if backend not in ['auto','cpu','gpu']:raise ValueError('backend must be auto, cpu or gpu')
  if backend in ['auto','gpu']:
   try:
    from gpu_geometry import GPUScene
    self._scene=GPUScene(self.V,self.F,device=device);self.backend='gpu'
   except Exception:
    if backend=='gpu':raise
    self.backend='cpu'
  else:self.backend='cpu'
  # Match the production material-sign policy for multiple boundary components.
  self.sign_policy='exact_winding' if self.backend=='cpu' or self.body_count!=1 else 'gpu_feature_pseudonormal_with_reference_fallback'
  self._cache=None;self._cache_kind=None;self._cache_metadata=None
  if grid256 is not None:self.attach_nodal_cache(grid256,metadata=cache_metadata,kind=cache_kind)

 def _cpu_tree(self):
  if self._tree is None:self._tree=igl.AABB();self._tree.init(self.V,self.F)
  return self._tree
 def _exact_sign(self,points,known_distance=None):
  if self._winding is None:
   from winding_only import CachedWindingSign
   self._winding=CachedWindingSign(self.V,self.F)
  return self._winding.inside(points,known_distance=known_distance)
 def _query(self,points):
  p,single=_points(points)
  if self.backend=='gpu':
   q=self._scene.query(p);d2=q['squared_distance'];face=q['face'];closest=q['closest_point'];inside=q['signed_distance']<0
  else:
   d2,face,closest=self._cpu_tree().squared_distance(self.V,self.F,p);inside=self._exact_sign(p,np.sqrt(np.maximum(d2,0)))
  if self.sign_policy=='exact_winding' and self.backend=='gpu':inside=self._exact_sign(p,np.sqrt(np.maximum(d2,0)))
  if not np.isfinite(d2).all() or np.any(face<0) or not np.isfinite(closest).all():raise RuntimeError('undefined D distance')
  distance=np.sqrt(np.maximum(d2,0));signed=np.where(inside,-distance,distance)
  return dict(points=p,single=single,distance=distance,signed_distance=signed,inside=inside,face=np.asarray(face),closest_point=closest)
 def value(self,points):
  p,single=_points(points)
  if self.backend=='gpu' and self.sign_policy!='exact_winding':
   signed=self._scene.query_signed_distance(p,geometric_magnitude=True)
  else:
   if self.backend=='gpu':d2=self._scene.query_squared_distance(p)
   else:d2=self._cpu_tree().squared_distance(self.V,self.F,p)[0]
   distance=np.sqrt(np.maximum(d2,0));inside=self._exact_sign(p,distance);signed=np.where(inside,-distance,distance)
  v=signed+self.Rclose
  return float(v[0]) if single else v

 def _unique_closest(self,p,d,closest):
  """Complete triangle-AABB candidate scan, appropriate for bounded diagnostics.

  It identifies numerical ties between distinct nearest points. Adjacent faces
  that give the same edge/vertex nearest point are not incorrectly called medial.
  No claim of symbolic exactness is made below the floating tolerance.
  """
  if self._triangles is None:
   self._triangles=self.V[self.F];self._triangle_bounds=(np.nextafter(self._triangles.min(1),-np.inf),np.nextafter(self._triangles.max(1),np.inf))
  low,high=self._triangle_bounds;tol=self.numeric_tolerance
  offset=np.maximum(np.maximum(low-p,p-high),0);candidate=np.flatnonzero(np.sum(offset*offset,axis=1)<=(d+tol)**2)
  if not len(candidate):return False,'nearest_candidate_missing',0
  triangles=self._triangles[candidate]
  with np.errstate(all='ignore'):cp=trimesh.triangles.closest_point(triangles,np.broadcast_to(p,(len(candidate),3)))
  if not np.isfinite(cp).all():return False,'degenerate_or_undefined_candidate',len(candidate)
  dd=np.linalg.norm(cp-p,axis=1);tied=np.abs(dd-d)<=tol
  if not tied.any():return False,'nearest_distance_inconsistent',len(candidate)
  different=np.linalg.norm(cp[tied]-closest,axis=1)>32*tol
  return not different.any(),('numerically_unique' if not different.any() else 'medial_nonunique'),len(candidate)

 def construction_normal(self,points,*,check_uniqueness=True):
  q=self._query(points);p=q['points'];d=q['distance'];valid=q['inside']&(d>self.numeric_tolerance);normal=np.full_like(p,np.nan);normal[valid]=(q['closest_point'][valid]-p[valid])/d[valid,None]
  status=np.full(len(p),'outside_D_or_boundary',object);unique=np.zeros(len(p),bool);candidates=np.zeros(len(p),np.int64)
  for i in np.flatnonzero(valid):
   if not check_uniqueness:status[i]='uniqueness_unchecked';valid[i]=False;continue
   unique[i],status[i],candidates[i]=self._unique_closest(p[i],d[i],q['closest_point'][i]);valid[i]&=unique[i]
  normal[~valid]=np.nan
  return dict(normal=normal,valid=valid,status=status,inside_D=q['inside'],nearest_point=q['closest_point'],distance_to_D=d,phi=q['signed_distance']+self.Rclose,numerically_unique=unique,candidate_triangle_count=candidates,points_unchanged=True,scope='Inside-D nearest construction direction. Outside/boundary/medial or unverified points are unknown. Complete CPU tie scan is intentionally a bounded diagnostic, not an80k throughput promise.')

 @property
 def metadata(self):
  d=dict(schema_version=1,representation=REPRESENTATION,authority='Phi(x)=signed_distance_to_D_mesh(x)+Rclose',not_exact_signed_distance_to_C=True,nodal_cache_is_authority=False,q1_equivalent=False,q1_only_consumers_allowed=False,offset_radius_calculation=self.Rclose,offset_radius_mm=self.radius_mm,scale=self.scale,length_scale_multiplications=1,D_geometry_sha256=self.mesh_sha256,D_source_file=str(self.source_file) if self.source_file else None,D_source_file_sha256=_file_sha(self.source_file) if self.source_file else None,D_body_count=self.body_count,sign_policy=self.sign_policy,backend=self.backend,grid=dict(shape=[256]*3,min_bound=[-1]*3,max_bound=[1]*3,spacing=[2/255]*3,axis_order='xyz',dtype='float32',role='node samples only'),normal_source='inside-D nearest point, with numerical uniqueness validation; targets never moved',numeric_uniqueness_tolerance=self.numeric_tolerance)
  return d
 def make_cache_metadata(self,array,*,kind='phi'):
  a=np.asarray(array)
  if kind not in ['phi','sd_D']:raise ValueError('cache kind phi or sd_D required')
  d=dict(representation=REPRESENTATION,D_geometry_sha256=self.mesh_sha256,offset_radius_calculation=self.Rclose,scale=self.scale,kind=kind,shape=list(a.shape),dtype=str(a.dtype),array_sha256=_digest_array(a),q1_equivalent=False)
  d['signature']=_signature(d);return d
 def attach_nodal_cache(self,array,*,metadata,kind='phi'):
  if isinstance(array,(str,Path)):array=np.load(array,mmap_mode='r',allow_pickle=False)
  a=np.asarray(array)
  if metadata is None:raise ConstructionContractError('bare256 array has no construction provenance; explicit cache metadata required')
  if metadata.get('signature')!=_signature(metadata):raise ConstructionContractError('cache metadata signature invalid')
  expected=self.make_cache_metadata(a,kind=kind)
  for key in ['representation','D_geometry_sha256','offset_radius_calculation','scale','kind','shape','dtype','array_sha256','q1_equivalent']:
   if metadata.get(key)!=expected[key]:raise ConstructionContractError('cache mismatch '+key)
  if a.shape!=(256,)*3 or a.dtype!=np.float32 or not np.isfinite(a).all():raise ConstructionContractError('finite float32 uniform256 cache required')
  rng=np.random.default_rng(20261030);indices=np.r_[np.array([[0,0,0],[255,255,255],[127,128,127],[128,127,128]]),rng.integers(0,256,size=(20,3))]
  pts=-1+indices*(2/255);truth=np.asarray(self.value(pts));cached=a[tuple(indices.T)].astype(float)+(self.Rclose if kind=='sd_D' else 0)
  tolerance=8*np.finfo(np.float32).eps*max(1.,self.extent+self.Rclose)
  error=float(np.max(np.abs(cached-truth)))
  if error>tolerance:raise ConstructionContractError('cached values are not samples of this continuous construction')
  self._cache=np.array(a,copy=True);self._cache.setflags(write=False);self._cache_kind=kind;self._cache_metadata=dict(metadata,node_validation_sample_count=len(indices),node_validation_max_error=error,node_validation_tolerance=tolerance)
 def sample_grid256(self,indices=None,*,compute=False,chunk=262144):
  if indices is not None:
   ids=np.asarray(indices)
   if ids.ndim!=2 or ids.shape[1]!=3 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>255):raise ValueError('integer Nx3 lattice indices0..255 required')
   if self._cache is not None:return self._cache[tuple(ids.T)].astype(float)+(self.Rclose if self._cache_kind=='sd_D' else 0)
   return self.value(-1+ids*(2/255))
  if self._cache is not None:return self._cache if self._cache_kind=='phi' else (self._cache+np.float32(self.Rclose))
  if not compute:raise ConstructionContractError('full256 sampling requires explicit compute=True or a validated existing cache')
  out=np.empty((256,)*3,np.float32);flat=out.ravel()
  for a in range(0,len(flat),chunk):
   ids=np.arange(a,min(len(flat),a+chunk));ind=np.c_[ids//(256*256),(ids//256)%256,ids%256];flat[a:a+len(ids)]=self.value(-1+ind*(2/255))
  self.attach_nodal_cache(out,metadata=self.make_cache_metadata(out),kind='phi');return self._cache
 def q1_value_diagnostic(self,points):
  if self._cache is None:raise ConstructionContractError('Q1 diagnostic requires cache; it is never authoritative')
  from scipy.ndimage import map_coordinates
  p,single=_points(points)
  if np.any(p< -1) or np.any(p>1):raise ValueError('point outside nodal cache domain')
  q=map_coordinates(self._cache,((p+1)/(2/255)).T,order=1,prefilter=False)+(self.Rclose if self._cache_kind=='sd_D' else 0)
  return float(q[0]) if single else q
 def save(self,folder):
  folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'D_mesh.npz',vertices=self.V,faces=self.F);d=self.metadata;d['saved_D_file_sha256']=_file_sha(folder/'D_mesh.npz')
  if self._cache is not None:
   np.save(folder/'grid256.npy',self._cache);d['cache_metadata']=self._cache_metadata;d['cache_kind']=self._cache_kind
  d['signature']=_signature(d);(folder/'construction_state.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
 @classmethod
 def load(cls,folder,*,consumer='continuous',expected_Rclose=None,expected_scale=None,expected_mesh_sha256=None,backend='auto',device=0):
  reject_q1_consumer(consumer);folder=Path(folder);d=json.loads((folder/'construction_state.json').read_text())
  if d.get('signature')!=_signature(d) or d.get('representation')!=REPRESENTATION:raise ConstructionContractError('construction metadata invalid')
  if expected_Rclose is not None and not _same(expected_Rclose,d['offset_radius_calculation']):raise ConstructionContractError('closing radius mismatch')
  if expected_scale is not None and not _same(expected_scale,d['scale']):raise ConstructionContractError('scale mismatch')
  if expected_mesh_sha256 is not None and expected_mesh_sha256!=d['D_geometry_sha256']:raise ConstructionContractError('D hash mismatch')
  if _file_sha(folder/'D_mesh.npz')!=d['saved_D_file_sha256']:raise ConstructionContractError('saved D file changed')
  obj=cls(folder/'D_mesh.npz',d['offset_radius_calculation'],scale=d['scale'],backend=backend,device=device,expected_mesh_sha256=d['D_geometry_sha256'])
  if 'cache_metadata' in d:
   meta={k:v for k,v in d['cache_metadata'].items() if not k.startswith('node_validation_')};obj.attach_nodal_cache(folder/'grid256.npy',metadata=meta,kind=d['cache_kind'])
  return obj
