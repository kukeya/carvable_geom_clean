"""Same sixteen extension steps, one upload/readback and one coefficient build."""
import cg_native as _cg
import os,hashlib,inspect,textwrap,time
from pathlib import Path
import numpy as np,cupy as cp
HERE=Path(__file__).resolve().parent;KERNELS=None;LAST={}
def kernels():
    global KERNELS
    if KERNELS is None:
        module=_cg.module('memory_extend')
        KERNELS={n:module.get_function(n)for n in ['active_nodes','coefficients','initialize_out','clear_outside','extend_memory']}
    return KERNELS
def extend16(phi,load,bad,known,seeds,h,band,dt):
    start=time.perf_counter();k=kernels();n=phi.shape[0]
    if phi.shape!=(n,n,n)or phi.dtype!=np.float32:raise ValueError('Float32 cubic field required')
    gp=cp.asarray(phi);gs=cp.asarray(seeds,np.uint8);src=[cp.asarray(v)for v in [load,bad,known]];dst=[cp.empty_like(v)for v in src];mask=cp.empty(n**3,cp.uint8);k['active_nodes'](((n**3+255)//256,),(256,),(gp,np.int32(n),np.float64(band),mask));ids=cp.flatnonzero(mask).astype(cp.int32);count=len(ids);weight=cp.empty((count,3),cp.float64);neighbor=cp.empty((count,3),cp.int32);mode=cp.empty(count,cp.uint8)
    if count:k['coefficients'](((count+127)//128,),(128,),(ids,np.int32(count),gp,gs,np.int32(n),np.float64(h),np.float64(dt),weight,neighbor,mode))
    k['initialize_out'](((n**3+255)//256,),(256,),(*src,np.int32(n),*dst))
    for iteration in range(16):
        if count:k['extend_memory'](((count+255)//256,),(256,),(ids,np.int32(count),weight,neighbor,mode,*src,*dst))
        if iteration==0:k['clear_outside'](((n**3+255)//256,),(256,),(*src,gp,np.int32(n),np.float64(band)))
        src,dst=dst,src
    result=tuple(cp.asnumpy(v)for v in src);LAST.clear();LAST.update(seconds=time.perf_counter()-start,active_nodes=count,dense_nodes=n**3,steps=16,coefficient_builds=1,host_roundtrips=1);return result
