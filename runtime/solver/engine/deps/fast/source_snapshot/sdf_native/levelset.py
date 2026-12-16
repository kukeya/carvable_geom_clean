"""Monotone positive normal growth, with CFL splitting a fixed macro time.

The velocity is frozen for a trial. No Gaussian filtering, speed completion,
projection to the original material, or distance rebuild occurs in this module.
"""
from __future__ import annotations
import numpy as np


def _spacing(spacing):
    h=np.asarray(spacing,dtype=np.float64)
    if h.shape!=(3,) or not np.all(np.isfinite(h)) or np.any(h<=0):
        raise ValueError('three positive finite grid spacings are required')
    return h


def godunov_gradient(phi,spacing):
    """Positive-speed Godunov norm: one upwind maximum per physical axis."""
    p=np.asarray(phi);h=_spacing(spacing)
    if p.ndim!=3:raise ValueError('three-dimensional scalar field required')
    squared=np.zeros(p.shape,dtype=np.float64)
    for axis in range(3):
        back=np.take(p,np.maximum(np.arange(p.shape[axis])-1,0),axis=axis)
        forward=np.take(p,np.minimum(np.arange(p.shape[axis])+1,p.shape[axis]-1),axis=axis)
        dm=(p.astype(np.float64)-back)/h[axis]
        dp=(forward-p.astype(np.float64))/h[axis]
        squared+=np.maximum(np.maximum(dm,0)**2,np.minimum(dp,0)**2)
    return np.sqrt(squared)


def _active_gradient(phi,indices,h):
    centre=phi[tuple(indices.T)].astype(np.float64)
    squared=np.zeros(len(indices),dtype=np.float64)
    for axis in range(3):
        plus=indices.copy();minus=indices.copy()
        plus[:,axis]+=1;minus[:,axis]-=1
        dm=(centre-phi[tuple(minus.T)])/h[axis]
        dp=(phi[tuple(plus.T)]-centre)/h[axis]
        squared+=np.maximum(np.maximum(dm,0)**2,np.minimum(dp,0)**2)
    return np.sqrt(squared)


def advance_fixed_time(phi_or_state,velocity,spacing=None,total_time=1.0,cfl=.45,max_substeps=10000):
    """Return an independent candidate and actual time/field-write diagnostics."""
    if hasattr(phi_or_state,'phi'):
        original=np.asarray(phi_or_state.phi)
        if spacing is None:spacing=phi_or_state.spacing
    else:original=np.asarray(phi_or_state)
    h=_spacing(spacing);v=np.asarray(velocity,dtype=np.float64)
    if original.ndim!=3 or v.shape!=original.shape:raise ValueError('field and velocity shapes must match in 3D')
    if not np.issubdtype(original.dtype,np.floating):raise ValueError('floating scalar field required')
    if not np.all(np.isfinite(original)) or not np.all(np.isfinite(v)):raise ValueError('nonfinite field or speed')
    if np.any(v<0):raise ValueError('V3.2 expansion baseline requires nonnegative speed')
    if not np.isfinite(total_time) or total_time<=0:raise ValueError('positive macro time required')
    if not 0<cfl<=1:raise ValueError('CFL fraction must lie in (0,1]')
    indices=np.argwhere(v>0)
    result=original.copy()
    if len(indices) and np.any((indices==0)|(indices==np.array(original.shape)-1)):
        raise ValueError('active velocity reaches the domain boundary; enlarge or reject the trial domain')
    maximum=float(v.max());steps=[];elapsed=0.0
    if maximum>0:
        active_speed=v[tuple(indices.T)]
        dt_cfl=float(cfl/(maximum*np.sum(1/h)))
        while elapsed<total_time:
            if len(steps)>=max_substeps:raise RuntimeError('fixed macro time exceeds numerical substep budget')
            dt=min(dt_cfl,total_time-elapsed)
            norm=_active_gradient(result,indices,h)
            old=result[tuple(indices.T)].astype(np.float64)
            new=(old-dt*active_speed*norm).astype(original.dtype)
            if not np.all(np.isfinite(new)):raise RuntimeError('nonfinite Godunov trial')
            result[tuple(indices.T)]=new
            steps.append(float(dt));elapsed=min(float(total_time),elapsed+dt)
    else:elapsed=float(total_time)
    changed=np.argwhere(result!=original)
    if np.any(result>original):raise AssertionError('positive-growth Godunov unexpectedly removed material')
    diagnostics={'macro_time':float(total_time),'integrated_time':elapsed,'substeps':len(steps),'time_steps':steps,'cfl_fraction':float(cfl),'max_speed':maximum,'active_nodes':len(indices),'actual_changed_nodes':len(changed),'max_phi_decrease':float(np.max(original.astype(np.float64)-result)),'field_nonincreasing':True,'velocity_frozen':True,'post_field_blur':False,'redistance':False,'operator':'per-axis Godunov max; physical anisotropic spacing; fixed total time'}
    return result,diagnostics
