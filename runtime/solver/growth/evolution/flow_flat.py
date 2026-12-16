"""Per-CFL feedback limits the opposing discrete curvature term.

Current Gaussian nodes retain the discrete growth budget. Cumulative added
material may independently undergo area fairing without any quality gate. The
scalar memory follows actually applied field motion before redistance.
"""
import math,time
import numpy as np
from numba import njit,prange
from curvature_flow import _local
from gpu_distance import maintain_distance

@njit(cache=True,parallel=True)
def advance_once(phi,initial,raw,h,mu,ell,dt,feedback,eta,freeze_outside=True):
 result=phi.copy();counts=np.zeros((phi.shape[0],4));maxrhs=np.zeros(phi.shape[0]);minimum=np.zeros(phi.shape[0])
 for i in prange(1,phi.shape[0]-1):
  rowmin=0.
  for j in range(1,phi.shape[1]-1):
   for k in range(1,phi.shape[2]-1):
    vg=float(raw[i,j,k])
    if freeze_outside and vg<=0:continue
    gx,gy,gz,norm,nx,ny,nz,tangent=_local(phi,i,j,k,h);c=float(phi[i,j,k]);gnorm2=0.
    for axis in range(3):
     if axis==0:lo=float(phi[i-1,j,k]);hi=float(phi[i+1,j,k])
     elif axis==1:lo=float(phi[i,j-1,k]);hi=float(phi[i,j+1,k])
     else:lo=float(phi[i,j,k-1]);hi=float(phi[i,j,k+1])
     dm=(c-lo)/h;dp=(hi-c)/h
     gnorm2+=max(max(dm,0.)**2,min(dp,0.)**2)
    H=vg*np.sqrt(gnorm2);d=max(float(initial[i,j,k])-c,0.);M=-np.expm1(-(d/ell)**2);C=mu*M*tangent
    omega=1.
    if feedback and C>(1-eta)*H:
     omega=(1-eta)*H/C;counts[i,1]+=1
    rhs=-H+omega*C;result[i,j,k]=min(c+dt*rhs,float(initial[i,j,k]))
    counts[i,0]+=1;counts[i,2]+=H;counts[i,3]+=max(C,0.)
    rowmin=min(rowmin,H-omega*C-eta*H);maxrhs[i]=max(maxrhs[i],abs(rhs))
  minimum[i]=rowmin
 return result,dict_values(counts,maxrhs,minimum)

@njit(cache=True,parallel=True)
def advance_cumulative(phi,initial,raw,h,mu,ell,dt,feedback,eta):
 result=phi.copy();counts=np.zeros((phi.shape[0],6));maxrhs=np.zeros(phi.shape[0]);minimum=np.zeros(phi.shape[0]);ratios=np.full(phi.shape[0],np.inf)
 for i in prange(1,phi.shape[0]-1):
  rowmin=0.;ratiomin=np.inf
  for j in range(1,phi.shape[1]-1):
   for k in range(1,phi.shape[2]-1):
    vg=float(raw[i,j,k]);c=float(phi[i,j,k]);d=max(float(initial[i,j,k])-c,0.)
    if vg<=0 and d<=0:continue
    # Exact stationary-cell certificate: zero Gaussian speed and equal axial
    # neighbours give zero Godunov term and zero tangent Laplacian.
    if vg<=0 and phi[i-1,j,k]==c and phi[i+1,j,k]==c and phi[i,j-1,k]==c and phi[i,j+1,k]==c and phi[i,j,k-1]==c and phi[i,j,k+1]==c:
     result[i,j,k]=min(c+dt*0.,float(initial[i,j,k]));counts[i,0]+=1;counts[i,5]+=1;continue
    gx,gy,gz,norm,nx,ny,nz,tangent=_local(phi,i,j,k,h);gnorm2=0.
    for axis in range(3):
     if axis==0:lo=float(phi[i-1,j,k]);hi=float(phi[i+1,j,k])
     elif axis==1:lo=float(phi[i,j-1,k]);hi=float(phi[i,j+1,k])
     else:lo=float(phi[i,j,k-1]);hi=float(phi[i,j,k+1])
     dm=(c-lo)/h;dp=(hi-c)/h
     gnorm2+=max(max(dm,0.)**2,min(dp,0.)**2)
    H=vg*np.sqrt(gnorm2);M=-np.expm1(-(d/ell)**2);C=mu*M*tangent
    omega=1.
    if vg>0:
     counts[i,4]+=1
     if feedback and C>(1-eta)*H:
      omega=(1-eta)*H/C;counts[i,1]+=1
     rowmin=min(rowmin,H-omega*C-eta*H)
     if H>0:ratiomin=min(ratiomin,(H-omega*C)/H)
    else:counts[i,5]+=1
    rhs=-H+omega*C;result[i,j,k]=min(c+dt*rhs,float(initial[i,j,k]))
    counts[i,0]+=1;counts[i,2]+=H;counts[i,3]+=max(C,0.)
    maxrhs[i]=max(maxrhs[i],abs(rhs))
  minimum[i]=rowmin;ratios[i]=ratiomin
 base=dict_values(counts,maxrhs,minimum)
 ratio=ratios.min()
 # One means a vacuous budget when no node has a positive H.
 if not np.isfinite(ratio):ratio=1.
 return result,np.append(base,np.array([counts[:,4].sum(),counts[:,5].sum(),ratio]))

@njit(cache=True)
def dict_values(counts,maxrhs,minimum):
 return np.array([counts[:,0].sum(),counts[:,1].sum(),counts[:,2].sum(),counts[:,3].sum(),maxrhs.max(),minimum.min()])

def step(phi,initial,raw_speed,config,h,memory=None,guard=None,maintain=True):
 start=time.perf_counter();phi=np.asarray(phi);raw=np.asarray(raw_speed);f=config['fairing'];mu=f['mu'];ell=f['ell_m'];T=config['macro_time'];eta=config['eta'];feedback=True
 if phi.shape!=initial.shape or raw.shape!=phi.shape or np.any(raw<0):raise ValueError('same fields and nonnegative growth required')
 if np.any((initial<0)&(phi>0)):raise ValueError('input removed initially interior control nodes')
 den=3*float(raw.max())/h+6*mu/(h*h);dt_bound=config['cfl']/den if den else T;n=math.ceil(T/dt_bound) if den else 0;dt=T/n if n else 0.
 result=phi.copy();records=[]
 for k in range(n):
  old=result;result,stats=advance_cumulative(old,initial,raw,h,mu,ell,dt,feedback,eta)
  if feedback and stats[5]<-1e-12:raise RuntimeError('discrete progress budget violated')
  if guard is not None:result=guard.project(result,'field_step_%d'%k)
  if memory is not None:memory.transport(old,result,dt)
  records.append(dict(active_nodes=int(stats[0]),limited_nodes=int(stats[1]),sum_H=float(stats[2]),sum_opposing_C=float(stats[3]),maximum_rhs=float(stats[4]),minimum_progress_margin=float(stats[5]),growth_nodes=int(stats[6]),independent_fairing_nodes=int(stats[7]),minimum_growth_fraction=float(stats[8])))
 transported=result
 distance=dict(performed=False)
 if maintain:result,distance=maintain_distance(transported,initial,h)
 if guard is not None:result=guard.project(result,'distance_maintenance_plane')
 # Redistance changes field values but does not advect the memory.
 if memory is not None:memory.retire(result)
 info=dict(method=config['variant'],coefficient_mu=mu,fairing_ell=ell,eta=eta,freeze_outside_current_gaussian_support=False,cumulative_fairing_activity='raw_speed > 0 or max(phi_initial-phi,0) > 0; no quality gate or additional band',independent_fairing_nodes=max((r['independent_fairing_nodes'] for r in records),default=0),progress_budget_scope='positive growth term before material projection, redistance and mesh synchronization',minimum_growth_fraction=min((r['minimum_growth_fraction'] for r in records),default=1.),transport=dict(substeps=n,timestep=dt,timestep_bound=dt_bound,records=records),distance_maintenance=distance,original_material_inclusion=bool(np.all(result<=initial)),memory_advected_during_redistance=False,seconds=time.perf_counter()-start)
 arrays=dict(transported_phi=transported)
 return result,info,arrays
