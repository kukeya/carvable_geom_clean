"""Direct weighted flow of the existing resolved-normal energy.

One shape-gradient evaluation per outer round; no nonlinear candidate search.
The surface lumped metric converts the existing energy derivative to a normal
speed. A normal extension and signed Godunov evolution transport the field.
Distance maintenance fixes every zero-cell corner, so it does not move the
represented trilinear interface.
"""
from pathlib import Path
import sys,time,itertools
import numpy as np
from field_quadrature import cut_cells,cell_nodes,surface_quadrature
from numba import njit

@njit(cache=True)
def _sweep_cycle(d,fixed,h):
    maximum=0.
    nx,ny,nz=d.shape
    for sx in (0,1):
      for sy in (0,1):
       for sz in (0,1):
        for ii in range(nx):
         i=ii if sx==0 else nx-1-ii
         for jj in range(ny):
          j=jj if sy==0 else ny-1-jj
          for kk in range(nz):
           k=kk if sz==0 else nz-1-kk
           if fixed[i,j,k]:continue
           a=min(d[max(0,i-1),j,k],d[min(nx-1,i+1),j,k])
           b=min(d[i,max(0,j-1),k],d[i,min(ny-1,j+1),k])
           c=min(d[i,j,max(0,k-1)],d[i,j,min(nz-1,k+1)])
           if a>b:a,b=b,a
           if b>c:b,c=c,b
           if a>b:a,b=b,a
           if not np.isfinite(a):continue
           value=a+h
           if value>b:
            value=.5*(a+b+np.sqrt(max(0.,2*h*h-(a-b)**2)))
            if value>c:
             total=a+b+c
             value=(total+np.sqrt(max(0.,total*total-3*(a*a+b*b+c*c-h*h))))/3.
           old=d[i,j,k]
           if value<old:
            d[i,j,k]=value
            change=old-value
            if change>maximum:maximum=change
    return maximum

def maintain_distance(phi,initial,h):
    started=time.perf_counter()
    original=np.asarray(phi)
    cells=cut_cells(original)
    fixed=np.zeros(original.shape,bool);fixed.ravel()[cell_nodes(cells,original.shape).ravel()]=True
    distance=np.full(original.shape,np.inf)
    distance[fixed]=abs(original[fixed])
    history=[];tol=np.finfo(original.dtype).eps*max(1.,float(np.linalg.norm(np.array(phi.shape)*h)))
    for cycle in range(64):
        change=_sweep_cycle(distance,fixed,float(h));history.append(float(change) if np.isfinite(change) else None)
        if np.isfinite(change) and change<=tol:break
    else:raise RuntimeError('fixed-zero-cell Eikonal sweep did not converge')
    if not np.isfinite(distance).all():raise RuntimeError('unreached distance nodes')
    result=np.where(original<0,-distance,distance).astype(original.dtype)
    result[fixed]=original[fixed]
    # Solid inclusion, not equality of all original interior scalar values.
    result=np.minimum(result,np.asarray(initial,dtype=original.dtype))
    if not np.array_equal(result[fixed],original[fixed]):raise RuntimeError('distance maintenance moved a zero-cell corner')
    if not np.array_equal(result<0,original<0):raise RuntimeError('distance maintenance changed material signs')
    if not np.array_equal(cut_cells(result),cells):raise RuntimeError('distance maintenance changed zero-cell set')
    return result,dict(operator='first-order Eikonal fast sweeping with all current zero-cell corners fixed',
        cycles=len(history),maximum_changes=history,stopping_tolerance=tol,
        stopping_rule="one stored-dtype epsilon times domain diagonal; numerical precision only",fixed_zero_cell_nodes=int(fixed.sum()),
        zero_cell_corner_change=0.,material_signs_identical=True,trilinear_zero_set_identical=True,
        original_material_inclusion=bool(np.all(result<=initial)),
        original_interior_values_may_change=True,
        scope='distance-like field away from fixed zero cells; residual near-interface discretization error retained',
        seconds=time.perf_counter()-started)
