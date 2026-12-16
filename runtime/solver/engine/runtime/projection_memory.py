"""Bounded Eulerian region transfer across a non-flow closing projection.

Uses actual surface correspondences, not the difference of reinitialized
distance values. Unresolved/opposed/far branches lose inherited confidence.
No historical contact IDs are stored or added to collision queries.
"""
import time
import numpy as np
from scipy.ndimage import map_coordinates
from sdf_native.state_geometry import GridState

def transfer(memory,new_phi,new_geometry,old_geometry,*,numeric_tolerance=1e-10):
 started=time.perf_counter();h=memory.h;band=memory.band;origin=memory.origin
 ids=np.flatnonzero(np.abs(new_phi.ravel())<=band);indices=np.column_stack(np.unravel_index(ids,new_phi.shape));x=origin+indices*h
 value,normal=new_geometry(x);length=np.linalg.norm(normal,axis=1)
 valid=np.isfinite(value)&np.isfinite(length)&(length>1e-12);normal[valid]/=length[valid,None]
 p=np.zeros_like(x);p[valid]=x[valid]-value[valid,None]*normal[valid]
 k=np.flatnonzero(valid)
 if len(k):valid[k]&=np.abs(new_geometry(p[k])[0])<=numeric_tolerance
 old=p.copy();iterations=max(2,int(np.ceil(band/h))*2)
 for iteration in range(iterations):
  k=np.flatnonzero(valid)
  if not len(k):break
  f,g=old_geometry(old[k]);norm2=np.sum(g*g,axis=1);good=np.isfinite(f)&np.isfinite(norm2)&(norm2>1e-24);valid[k[~good]]=False
  active=good&(np.abs(f)>numeric_tolerance)
  if not active.any():break
  delta=f[active,None]*g[active]/norm2[active,None];size=np.linalg.norm(delta,axis=1);delta*=np.minimum(1.,h/np.maximum(size,1e-30))[:,None]
  old[k[active]]-=delta
 k=np.flatnonzero(valid);old_normal=np.zeros_like(x);displacement=np.linalg.norm(old-p,axis=1)
 if len(k):
  f,g=old_geometry(old[k]);length=np.linalg.norm(g,axis=1);good=np.isfinite(f)&(np.abs(f)<=numeric_tolerance)&np.isfinite(length)&(length>1e-12)
  old_normal[k[good]]=g[good]/length[good,None]
  good&=(np.sum(old_normal[k]*normal[k],axis=1)>0)&(displacement[k]<=band)
  valid[k[~good]]=False
 k=np.flatnonzero(valid);world=old[k]+value[k,None]*old_normal[k];coordinates=((world-origin)/h).T
 previous=[memory.load,memory.bad,memory.known];result=[]
 for field in previous:
  arr=np.zeros_like(field);arr.ravel()[ids[k]]=map_coordinates(field,coordinates,order=1,prefilter=False,mode='constant',cval=0);result.append(arr)
 memory.load,memory.bad,memory.known=result
 memory.known=np.clip(memory.known,0,1);memory.bad=np.clip(memory.bad,0,memory.known);memory.load=np.clip(memory.load,0,memory.budget*memory.known)
 memory.check()
 info=dict(method='Eulerian same-normal surface-foot transfer across closing, not SDF-value advection',new_band_nodes=len(ids),valid_donors=int(valid.sum()),
           unresolved_donors=int((~valid).sum()),maximum_iterations=iterations,numerical_surface_residual_tolerance=numeric_tolerance,
           maximum_inherited_surface_displacement_mm=float(displacement[valid].max()*30) if valid.any() else 0.,seconds=time.perf_counter()-started,
           collision_points_added=0,historical_point_ids=0,topology_policy='Unresolved, opposed or farther-than-existing-memory-band branches have zero inherited confidence')
 memory.events.append(info);return info

def callback(oracle):
 def evaluate(points):
  value,q=oracle.phi(points,return_query=True);d=np.sqrt(q['squared_distance']);sign=np.where(q['signed_distance']<0,-1.,1.)
  normal=np.zeros_like(points);good=d>1e-15;normal[good]=sign[good,None]*(points[good]-q['closest_point'][good])/d[good,None]
  if oracle.floor_z is not None:
   floor=oracle.floor_z-points[:,2];active=floor>q['signed_distance']+oracle.re;normal[active]=[0,0,-1]
  return value,normal
 return evaluate

def closing_transfer(memory,old_oracle,new_oracle,old_phi,actual_raw_nodes,new_phi):
 delta=GridState(np.asarray(actual_raw_nodes-old_phi,np.float32),[-1]*3,[1]*3);base=callback(old_oracle)
 def raw(points):
  value,gradient=base(points);dv,dg=delta.sample_with_gradient(points);return value+dv,gradient+dg
 return transfer(memory,new_phi,callback(new_oracle),raw,numeric_tolerance=64*max(old_oracle.guard,new_oracle.guard))
