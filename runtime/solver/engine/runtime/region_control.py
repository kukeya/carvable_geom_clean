"""Bounded Eulerian demand fields, reconstructed from current observations only.

Three fixed arrays carry coverage-weighted load, bad-state and coverage.
There are no material-point IDs or appended historical collision contacts.
Observation interpolation uses the current zero-surface graph. Normal-opposed
voxel donors are rejected; unresolved voxel branches lose inherited confidence.
"""
from dataclasses import replace
import math,time
import numpy as np
from numba import njit,prange
from scipy.sparse.csgraph import dijkstra

@njit(cache=True,inline='always')
def gradient(phi,i,j,k,h):
 nx,ny,nz=phi.shape
 gx=(float(phi[min(i+1,nx-1),j,k])-float(phi[max(i-1,0),j,k]))/((min(i+1,nx-1)-max(i-1,0))*h)
 gy=(float(phi[i,min(j+1,ny-1),k])-float(phi[i,max(j-1,0),k]))/((min(j+1,ny-1)-max(j-1,0))*h)
 gz=(float(phi[i,j,min(k+1,nz-1)])-float(phi[i,j,max(k-1,0)]))/((min(k+1,nz-1)-max(k-1,0))*h)
 return gx,gy,gz

@njit(cache=True,parallel=True)
def sample_memory(phi,points,normals,load,bad,known,h,origin):
 values=np.zeros((len(points),3));rejected=np.zeros(len(points),np.int64)
 for row in prange(len(points)):
  coord=(points[row]-origin)/h;lo=np.floor(coord).astype(np.int64);f=coord-lo
  numerator=0.;bn=0.;den=0.
  for a in range(2):
   for b in range(2):
    for c in range(2):
     i,j,k=lo[0]+a,lo[1]+b,lo[2]+c
     if i<0 or j<0 or k<0 or i>=phi.shape[0] or j>=phi.shape[1] or k>=phi.shape[2]:continue
     gx,gy,gz=gradient(phi,i,j,k,h)
     if gx*normals[row,0]+gy*normals[row,1]+gz*normals[row,2]<=0:rejected[row]+=1;continue
     w=(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])
     numerator+=w*load[i,j,k];bn+=w*bad[i,j,k];den+=w*known[i,j,k]
  if den>1e-7:values[row,0]=numerator/den;values[row,1]=bn/den;values[row,2]=min(1.,den)
 return values,rejected

@njit(cache=True)
def rasterize(phi,points,normals,pressure,bad_value,confidence,h,origin):
 load=np.zeros_like(phi);bad=np.zeros_like(phi);known=np.zeros_like(phi);seeds=np.zeros(phi.shape,np.bool_);distance=np.full(phi.shape,np.inf)
 rejected=0
 for row in range(len(points)):
  coord=(points[row]-origin)/h;lo=np.floor(coord).astype(np.int64)
  for a in range(2):
   for b in range(2):
    for c in range(2):
     i,j,k=lo[0]+a,lo[1]+b,lo[2]+c
     if i<=0 or j<=0 or k<=0 or i>=phi.shape[0]-1 or j>=phi.shape[1]-1 or k>=phi.shape[2]-1:continue
     gx,gy,gz=gradient(phi,i,j,k,h)
     if gx*normals[row,0]+gy*normals[row,1]+gz*normals[row,2]<=0:rejected+=1;continue
     d=(i-coord[0])**2+(j-coord[1])**2+(k-coord[2])**2
     if d<distance[i,j,k]:
      distance[i,j,k]=d;seeds[i,j,k]=True
      known[i,j,k]=confidence[row];load[i,j,k]=pressure[row]*confidence[row];bad[i,j,k]=bad_value[row]*confidence[row]
     elif d==distance[i,j,k]:
      # Equal geometric owners use deterministic bounded maxima, never a sum.
      known[i,j,k]=max(known[i,j,k],confidence[row]);load[i,j,k]=max(load[i,j,k],pressure[row]*confidence[row]);bad[i,j,k]=max(bad[i,j,k],bad_value[row]*confidence[row])
 return load,bad,known,seeds,rejected

@njit(cache=True,parallel=True)
def _extend_once(phi,load,bad,known,seeds,h,band,dt):
 out=load.copy();bout=bad.copy();wout=known.copy()
 for i in prange(1,phi.shape[0]-1):
  for j in range(1,phi.shape[1]-1):
   for k in range(1,phi.shape[2]-1):
    if abs(phi[i,j,k])>band:
     out[i,j,k]=0;bou=0.;bout[i,j,k]=bou;wout[i,j,k]=0;continue
    if seeds[i,j,k]:continue
    gx,gy,gz=gradient(phi,i,j,k,h);norm=np.sqrt(gx*gx+gy*gy+gz*gz)
    if norm<=1e-12:out[i,j,k]=0;bout[i,j,k]=0;wout[i,j,k]=0;continue
    sign=1. if phi[i,j,k]>=0 else -1.
    for axis,g in enumerate((gx,gy,gz)):
     u=sign*g/norm
     ni,nj,nk=i,j,k
     jump=-1 if u>0 else 1
     if axis==0:ni+=jump
     elif axis==1:nj+=jump
     else:nk+=jump
     dx,dy,dz=gradient(phi,ni,nj,nk,h)
     if gx*dx+gy*dy+gz*dz<=0:continue
     w=dt*abs(u)/h
     out[i,j,k]-=w*(load[i,j,k]-load[ni,nj,nk]);bout[i,j,k]-=w*(bad[i,j,k]-bad[ni,nj,nk]);wout[i,j,k]-=w*(known[i,j,k]-known[ni,nj,nk])
 return out,bout,wout

@njit(cache=True,parallel=True)
def memory_rate(old,new,known,h,dt,band):
 rates=np.zeros(old.shape[0])
 for i in prange(1,old.shape[0]-1):
  m=0.
  for j in range(1,old.shape[1]-1):
   for k in range(1,old.shape[2]-1):
    if abs(old[i,j,k])>band:continue
    if known[i,j,k]<=0 and known[i-1,j,k]<=0 and known[i+1,j,k]<=0 and known[i,j-1,k]<=0 and known[i,j+1,k]<=0 and known[i,j,k-1]<=0 and known[i,j,k+1]<=0:continue
    gx,gy,gz=gradient(old,i,j,k,h);gg=gx*gx+gy*gy+gz*gz
    if gg>1e-12:
     coef=abs(float(new[i,j,k])-float(old[i,j,k]))/(dt*gg)
     m=max(m,coef*(abs(gx)+abs(gy)+abs(gz))/h)
  rates[i]=m
 return np.max(rates)

@njit(cache=True,parallel=True)
def _transport_once(old,new,load,bad,known,h,geometry_dt,dt,band):
 out=load.copy();bout=bad.copy();wout=known.copy()
 for i in prange(1,old.shape[0]-1):
  for j in range(1,old.shape[1]-1):
   for k in range(1,old.shape[2]-1):
    if abs(old[i,j,k])>band:out[i,j,k]=0;bout[i,j,k]=0;wout[i,j,k]=0;continue
    gx,gy,gz=gradient(old,i,j,k,h);gg=gx*gx+gy*gy+gz*gz
    if gg<=1e-12:out[i,j,k]=0;bout[i,j,k]=0;wout[i,j,k]=0;continue
    coef=-(float(new[i,j,k])-float(old[i,j,k]))/(geometry_dt*gg)
    for axis,g in enumerate((gx,gy,gz)):
     u=coef*g;ni,nj,nk=i,j,k;jump=-1 if u>0 else 1
     if axis==0:ni+=jump
     elif axis==1:nj+=jump
     else:nk+=jump
     dx,dy,dz=gradient(old,ni,nj,nk,h)
     if gx*dx+gy*dy+gz*dz<=0:continue
     w=dt*abs(u)/h
     out[i,j,k]-=w*(load[i,j,k]-load[ni,nj,nk]);bout[i,j,k]-=w*(bad[i,j,k]-bad[ni,nj,nk]);wout[i,j,k]-=w*(known[i,j,k]-known[ni,nj,nk])
 return out,bout,wout

class EulerianMemory:
 def __init__(self,shape,h,origin,budget,gain=.25,band_cells=4):
  self.load=np.zeros(shape,np.float32);self.bad=np.zeros(shape,np.float32);self.known=np.zeros(shape,np.float32)
  self.h=h;self.origin=np.asarray(origin,float);self.budget=budget;self.gain=gain;self.band=band_cells*h;self.events=[]
 def load_state(self,path):
  with np.load(path) as z:
   for name in ['load','bad','known']:setattr(self,name,z[name].copy())
  self.check()
 def check(self):
  for field in [self.load,self.bad,self.known]:
   if not np.isfinite(field).all():raise RuntimeError('nonfinite Eulerian memory')
  tol=32*np.finfo(np.float32).eps
  if self.known.min()<-tol or self.known.max()>1+tol or self.bad.min()<-tol or np.max(self.bad-self.known)>tol or self.load.min()<-tol*self.budget or np.max(self.load-self.budget*self.known)>tol*self.budget:raise RuntimeError('Eulerian memory bounds violated')
 def refresh(self,state,graph,observation,kernels,source_ids,observation_radius):
  started=time.perf_counter();nodes=graph.surface_node_ids(observation['points']);nodes[source_ids]=graph.source_node_ids;ok=nodes>=0
  if not ok[source_ids].all():raise RuntimeError('current bad source missing same-patch observation support')
  count=np.zeros(len(graph.points),int);np.add.at(count,nodes[ok],1)
  label=np.zeros(len(graph.points));np.maximum.at(label,nodes[ok],observation['unreachable_mask'][ok].astype(float))
  base=np.zeros(len(graph.points));amplitude=np.array([k.amplitude for k in kernels]);np.maximum.at(base,nodes[source_ids],amplitude)
  # The true source nodes are current geometry quadrature nodes, not old IDs.
  count[graph.source_node_ids]+=1;label[graph.source_node_ids]=1;base[graph.source_node_ids]=amplitude
  seeds=np.flatnonzero(count);adj=graph.adjacency.astype(float).copy();row=np.repeat(np.arange(len(graph.points)),np.diff(adj.indptr));adj.data=np.linalg.norm(graph.points[row]-graph.points[adj.indices],axis=1)
  distance,_,owner=dijkstra(adj,directed=False,indices=seeds,min_only=True,return_predecessors=True,limit=observation_radius)
  covered=np.isfinite(distance);b=np.zeros(len(graph.points));a0=np.zeros(len(graph.points));b[covered]=label[owner[covered]];a0[covered]=base[owner[covered]]
  b[graph.source_node_ids]=1;a0[graph.source_node_ids]=amplitude;covered[graph.source_node_ids]=True
  inherited,rejected=sample_memory(state.phi,graph.points,graph.normals,self.load,self.bad,self.known,self.h,self.origin)
  pressure=np.clip(inherited[:,0],0,self.budget);oldbad=np.clip(inherited[:,1],0,1);confidence=inherited[:,2].copy()
  pressure[covered&(b==0)]=0
  active=covered&(b>0);capacity=np.maximum(self.budget-a0,0.)
  pressure[active]=np.minimum(capacity[active],pressure[active]+self.gain*self.budget*oldbad[active])
  statebad=np.where(covered,b,oldbad);confidence[covered]=1
  self.load,self.bad,self.known,locked,raster_rejected=rasterize(state.phi,graph.points,graph.normals,pressure,statebad,confidence,self.h,self.origin)
  from gpu_region_memory import extend16, LAST
  self.load,self.bad,self.known=extend16(state.phi,self.load,self.bad,self.known,locked,self.h,self.band,.45*self.h/np.sqrt(3))
  self.check()
  info=dict(graph_nodes=len(graph.points),fresh_query_count=len(nodes),current_unlocated_queries=int((~ok).sum()),covered_nodes=int(covered.sum()),unknown_nodes=int((~covered).sum()),bad_region_nodes=int(active.sum()),cleared_region_nodes=int((covered&(b==0)).sum()),inherited_pressure_quantiles=np.quantile(inherited[:,0],[0,.5,.9,1]).tolist(),pressure_quantiles=np.quantile(pressure,[0,.5,.9,1]).tolist(),normal_incompatible_sample_corners=int(rejected.sum()),normal_incompatible_raster_candidates=int(raster_rejected),positive_pressure_nodes=int((pressure>0).sum()),observation_radius=observation_radius,query_archive_size=0,memory_fixed_shape=list(state.phi.shape),seconds=time.perf_counter()-started)
  info['gpu_memory_extension']=dict(LAST)
  return pressure,info
 def transport(self,old,new,dt):
  started=time.perf_counter();rate=float(memory_rate(old,new,self.known,self.h,dt,self.band));n=max(1,int(np.ceil(dt*rate/.45)))
  from transport_schedule import schedule
  schedule(n,rate,dt)
  for _ in range(n):self.load,self.bad,self.known=_transport_once(old,new,self.load,self.bad,self.known,self.h,dt,dt/n,self.band)
  self.events.append(dict(advection_substeps=n,maximum_courant=dt/n*rate,seconds=time.perf_counter()-started))
 def invalidate_sync(self,before,after):
  if np.array_equal(before,after):return 0
  from scipy.ndimage import binary_dilation
  near=np.zeros(before.shape,bool)
  for phi in [before,after]:
   for axis in range(3):
    a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
    crossing=(phi[tuple(a)]<0)!=(phi[tuple(b)]<0)
    near[tuple(a)]|=crossing;near[tuple(b)]|=crossing
  changed=(before!=after)&binary_dilation(near,structure=np.ones((3,3,3),bool))
  changed=binary_dilation(changed,structure=np.ones((3,3,3),bool))
  for name in ['load','bad','known']:getattr(self,name)[changed]=0
  return int(changed.sum())
 def retire(self,phi):
  mask=np.abs(phi)>self.band
  for name in ['load','bad','known']:getattr(self,name)[mask]=0
  self.check()
 def save(self,path):
  self.check();np.savez_compressed(path,load=self.load,bad=self.bad,known=self.known)
  return dict(shape=list(self.load.shape),bytes_in_memory=self.load.nbytes+self.bad.nbytes+self.known.nbytes,positive_voxels=int((self.load>0).sum()),coverage_voxels=int((self.known>1e-7).sum()),max_load=float(self.load.max()),transport=self.events,collision_history_count=0)

def compensate(kernels,graph,pressure,policy):
 old=np.array([k.amplitude for k in kernels]);p=pressure[graph.source_node_ids];r=np.array([k.radii for k in kernels]);d=np.array([k.requested for k in kernels]);factor=math.sqrt(math.e)*policy.g_max
 upper=factor*policy.ell*np.tanh(d/(factor*policy.ell));target=np.minimum(old+p,upper);changed=target>old;lo=r.min(1).copy();hi=np.full(len(r),policy.ell)
 for _ in range(50):
  mid=(lo+hi)/2;cap=factor*mid;small=cap*np.tanh(d/cap)<target;lo=np.where(small,mid,lo);hi=np.where(small,hi,mid)
 required=np.where(changed,(lo+hi)/2,r.min(1));rnew=np.maximum(r,required[:,None]);out=[]
 for i,k in enumerate(kernels):
  if not changed[i]:out.append(k);continue
  cap=factor*min(rnew[i]);amp=cap*math.tanh(d[i]/cap);chart=graph.source_patch(k.centre,k.normal,k.tangents,rnew[i],k.chart['source_node_id'])
  out.append(replace(k,radii=rnew[i],Q=k.tangents@np.diag(1/rnew[i]**2)@k.tangents.T,capacity=float(cap),amplitude=float(amp),chart=chart))
 amp=np.array([k.amplitude for k in out]);return out,dict(source_count=len(kernels),changed_sources=int(changed.sum()),source_pressure_quantiles=np.quantile(p,[0,.5,.9,1]).tolist(),amplitude_gain=np.quantile(amp/old,[0,.5,.9,1]).tolist(),saturated_sources=int(np.sum(old+p>=upper)),initial_memory_zero=bool(not np.any(p)))
