"""Explicit, field-native weighted mean-curvature comparison.

The fixed ambient weight is w(x)=1-exp(-(max(phi0(x),0)/ell)**2).
For outward n=grad(phi)/|grad(phi)|, E=integral_Gamma w dA has
normal gradient w*kappa+grad(w).n. Thus V_f=-mu*(w*kappa+grad(w).n),
mu=weight*ell**2, and phi_t=-V_G |grad(phi)|+mu*div(w*n)|grad(phi)|.
No mesh geometry, nonlinear candidate search, velocity clipping, or
assumption |grad(phi)|=1 is used.

The diffusion part uses standard centered 3x3x3 finite differences. The
weight-gradient drift uses upwinding. A conservative frozen-coefficient
parabolic/hyperbolic step restriction is used; mixed centered derivatives
are not claimed to give a monotone scheme or unconditional stability.
"""
from pathlib import Path
import sys
import time
import numpy as np
from numba import njit


@njit(cache=True)
def _weight_field(initial, h, ell):
    w=np.empty_like(initial,dtype=np.float64)
    b=np.zeros(initial.shape+(3,),dtype=np.float64)
    nx,ny,nz=initial.shape
    for i in range(nx):
      for j in range(ny):
       for k in range(nz):
        d=max(float(initial[i,j,k]),0.)
        w[i,j,k]=-np.expm1(-(d/ell)**2)
        wp=2*d/(ell*ell)*np.exp(-(d/ell)**2)
        if i>0 and i<nx-1 and j>0 and j<ny-1 and k>0 and k<nz-1:
            b[i,j,k,0]=wp*(initial[i+1,j,k]-initial[i-1,j,k])/(2*h)
            b[i,j,k,1]=wp*(initial[i,j+1,k]-initial[i,j-1,k])/(2*h)
            b[i,j,k,2]=wp*(initial[i,j,k+1]-initial[i,j,k-1])/(2*h)
    return w,b


@njit(cache=True,inline='always')
def _local(phi,i,j,k,h):
    c=float(phi[i,j,k]);hh=h*h
    gx=(phi[i+1,j,k]-phi[i-1,j,k])/(2*h)
    gy=(phi[i,j+1,k]-phi[i,j-1,k])/(2*h)
    gz=(phi[i,j,k+1]-phi[i,j,k-1])/(2*h)
    xx=(phi[i+1,j,k]-2*c+phi[i-1,j,k])/hh
    yy=(phi[i,j+1,k]-2*c+phi[i,j-1,k])/hh
    zz=(phi[i,j,k+1]-2*c+phi[i,j,k-1])/hh
    xy=(phi[i+1,j+1,k]-phi[i+1,j-1,k]-phi[i-1,j+1,k]+phi[i-1,j-1,k])/(4*hh)
    xz=(phi[i+1,j,k+1]-phi[i+1,j,k-1]-phi[i-1,j,k+1]+phi[i-1,j,k-1])/(4*hh)
    yz=(phi[i,j+1,k+1]-phi[i,j+1,k-1]-phi[i,j-1,k+1]+phi[i,j-1,k-1])/(4*hh)
    norm=np.sqrt(gx*gx+gy*gy+gz*gz)
    nx=0.;ny=0.;nz=0.
    if norm>0.:nx=gx/norm;ny=gy/norm;nz=gz/norm
    # This is |grad(phi)|*kappa and stays homogeneous under positive phi scaling.
    tangent_laplacian=xx+yy+zz-(nx*nx*xx+ny*ny*yy+nz*nz*zz+2*(nx*ny*xy+nx*nz*xz+ny*nz*yz))
    return gx,gy,gz,norm,nx,ny,nz,tangent_laplacian


@njit(cache=True)
def _force_arrays(phi,w,dw,h,mu):
    v=np.zeros_like(phi);curvature=np.zeros_like(phi);norms=np.zeros_like(phi)
    for i in range(1,phi.shape[0]-1):
      for j in range(1,phi.shape[1]-1):
       for k in range(1,phi.shape[2]-1):
        gx,gy,gz,norm,nx,ny,nz,tangent=_local(phi,i,j,k,h)
        curvature[i,j,k]=tangent/norm if norm>0 else 0.
        norms[i,j,k]=norm
        v[i,j,k]=-mu*(w[i,j,k]*curvature[i,j,k]+dw[i,j,k,0]*nx+dw[i,j,k,1]*ny+dw[i,j,k,2]*nz)
    return v,curvature,norms


def force(phi,initial,h=2/255,weight=.1,ell=.015):
    """Instantaneous normal speed and SDF geometry, before any time integration."""
    started=time.perf_counter()
    phi=np.asarray(phi);initial=np.asarray(initial)
    if phi.ndim!=3 or phi.shape!=initial.shape:raise ValueError('same-shape 3-D fields required')
    if h<=0 or ell<=0 or weight<0:raise ValueError('positive lengths and nonnegative weight required')
    mu=float(weight*ell*ell)
    w,dw=_weight_field(initial,float(h),float(ell))
    v,k,g=_force_arrays(phi,w,dw,float(h),mu)
    return v,dict(method='complete first variation of integral_surface w(phi0) dA',
        coefficient_mu=mu,coefficient_rule='mu=weight*ell**2; area and bending coefficients have different dimensions',
        weight=weight,ell=ell,geometry='central 3x3x3 implicit-field derivatives; normalized gradient',
        normal_speed='-mu*(w*kappa+grad(w).n)',uses_mesh_geometry=False,
        assumes_unit_gradient=False,seconds=time.perf_counter()-started),dict(curvature=k,gradient_norm=g,regional_weight=w,weight_gradient=dw)


def _zero_boundary_layers(phi):
    """Geometric node distance: inspect signs, never interpret |phi| as distance."""
    lower=np.array(phi.shape);upper=np.full(3,-1)
    for axis in range(3):
        lo=[slice(None)]*3;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None)
        ids=np.argwhere((phi[tuple(lo)]<0)!=(phi[tuple(hi)]<0))
        if len(ids):
            lower=np.minimum(lower,ids.min(axis=0))
            edge_upper=ids.max(axis=0);edge_upper[axis]+=1
            upper=np.maximum(upper,edge_upper)
    if np.any(upper<0):return None
    return int(min(lower.min(),(np.array(phi.shape)-1-upper).min()))


@njit(cache=True)
def _advance_once(phi,initial,raw,w,dw,h,mu,dt):
    result=phi.copy(); maximum_rhs=0.
    for i in range(1,phi.shape[0]-1):
      for j in range(1,phi.shape[1]-1):
       for k in range(1,phi.shape[2]-1):
        gx,gy,gz,norm,nx,ny,nz,tangent=_local(phi,i,j,k,h)
        c=float(phi[i,j,k]);vv=float(raw[i,j,k])
        gaussian_norm_sq=0.; drift=0.
        for axis in range(3):
            if axis==0:lo=float(phi[i-1,j,k]);hi=float(phi[i+1,j,k])
            elif axis==1:lo=float(phi[i,j-1,k]);hi=float(phi[i,j+1,k])
            else:lo=float(phi[i,j,k-1]);hi=float(phi[i,j,k+1])
            dm=(c-lo)/h;dp=(hi-c)/h
            if vv>=0.:gaussian_norm_sq+=max(max(dm,0.)**2,min(dp,0.)**2)
            else:gaussian_norm_sq+=max(min(dm,0.)**2,max(dp,0.)**2)
            b=mu*dw[i,j,k,axis]
            # phi_t=b*phi_x is advection with characteristic velocity -b.
            drift+=b*(dp if b>=0. else dm)
        rhs=-vv*np.sqrt(gaussian_norm_sq)+mu*w[i,j,k]*tangent+drift
        result[i,j,k]=min(c+dt*rhs,float(initial[i,j,k]))
        maximum_rhs=max(maximum_rhs,abs(rhs))
    return result,maximum_rhs


def step(phi,initial,raw_speed,weight=.1,h=2/255,ell=.015,macro_time=1.,cfl=.45,maintain=True):
    """One macro step; cheap current geometry is recomputed at each CFL substep.

    CFL denominator bounds 3-D Godunov transport, the upwind weight drift,
    and the frozen tensor-diffusion stencil. For P=I-nn^T in 3-D,
    tr(P)=2 and sum_{i<j}|P_ij|<=1. The conservative coefficient 6/h^2
    covers their combined stencil scale with cfl=.45. This is a local
    frozen-coefficient stability restriction, not a proof of monotonicity
    for a variable-tensor mixed-derivative scheme.
    """
    started=time.perf_counter();phi=np.asarray(phi);initial=np.asarray(initial);raw=np.asarray(raw_speed)
    if phi.shape!=initial.shape or raw.shape!=phi.shape:raise ValueError('same-shape fields required')
    if not (np.isfinite(phi).all() and np.isfinite(initial).all() and np.isfinite(raw).all()):raise ValueError('finite input required')
    if not (h>0 and ell>0 and weight>=0 and macro_time>=0 and 0<cfl<=.45):raise ValueError('invalid integration settings')
    if np.any(phi>initial):raise ValueError('input violates original-material obstacle')
    mu=float(weight*ell*ell);prep=time.perf_counter()
    w,dw=_weight_field(initial,float(h),float(ell))
    vf,k,g=_force_arrays(phi,w,dw,float(h),mu)
    preparation_seconds=time.perf_counter()-prep
    advection=3*float(np.max(abs(raw)))/h
    drift=mu*float(np.max(np.sum(abs(dw),axis=3)))/h
    diffusion=6*mu*float(np.max(w))/(h*h)
    denominator=advection+drift+diffusion
    dt_max=cfl/denominator if denominator else macro_time
    substeps=int(np.ceil(macro_time/dt_max)) if denominator and macro_time else 0
    # Equal substeps integrate the requested macro time without a tiny final remainder.
    dt=macro_time/substeps if substeps else 0.
    transport_started=time.perf_counter();result=phi.copy();max_rhs=0.
    for _ in range(substeps):
        result,rhs=_advance_once(result,initial,raw,w,dw,float(h),mu,dt)
        max_rhs=max(max_rhs,rhs)
        if not np.isfinite(result).all():raise RuntimeError('nonfinite weighted curvature transport')
    transported=result;transport_seconds=time.perf_counter()-transport_started
    boundary_layers=_zero_boundary_layers(transported)
    distance={'performed':False}
    if maintain:
        direct=Path(__file__).resolve().parents[1]/'direct_weighted'
        if str(direct) not in sys.path:sys.path.insert(0,str(direct))
        from weighted_flow import maintain_distance
        result,distance=maintain_distance(transported,initial,h)
    info=dict(method='weighted mean-curvature plus original raw Gaussian; complete weighted-area variation',
        fairing_weight=weight,coefficient_mu=mu,ell=ell,
        coefficient_comparison='mu=lambda*ell^2 for area vs lambda*ell^4 for resolved bending; equal lambda is a scale-normalized initial comparison, not equal energy or equal speed',
        force_recomputed_per_substep=True,force_evaluations=substeps,inner_candidate_searches=0,
        initial_force_seconds=preparation_seconds,transport=dict(substeps=substeps,integrated_time=macro_time,
            timestep=dt,timestep_bound=dt_max,hyperbolic_rate=advection,weight_drift_rate=drift,
            parabolic_rate=diffusion,cfl=cfl,maximum_abs_rhs=max_rhs,seconds=transport_seconds,
            boundary='outer grid nodes fixed; no boundary-reaching force allocation',
            zero_surface_distance_to_grid_boundary_nodes=boundary_layers,
            fixed_boundary_outside_discrete_surface_dependency=bool(boundary_layers is not None and boundary_layers>substeps+1),
            stability_scope='conservative frozen-coefficient explicit CFL; no mixed-stencil monotonicity claim'),
        distance_maintenance=distance,seconds=time.perf_counter()-started,
        original_material_inclusion=bool(np.all(result<=initial)),uses_mesh_geometry=False,
        geometry='consistent centered implicit derivatives, 3x3x3 support',
        equation='phi_t=-VG*GodunovNorm+mu*w*(DeltaPhi-n.Hphi.n)+mu*gradw.upwind_gradPhi')
    arrays=dict(fairing_nodes=vf,fairing_extended=vf,combined_velocity=raw+vf,
        transported_phi=transported,initial_curvature=k,initial_gradient_norm=g,regional_weight=w)
    return result,info,arrays
