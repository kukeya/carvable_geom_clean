"""Run long frozen upwind schedules on the active band of a cubic float32 grid."""
import math
import time
import numpy as np


def coefficients(old,new,h,dt,subdt,band):
    pos=np.argwhere(np.abs(old)<=band)
    shape=np.asarray(old.shape)
    pos=pos[((pos>0)&(pos<shape-1)).all(1)]
    offsets=np.eye(3,dtype=np.int32)
    def gradient(at):
        columns=[]
        for axis,o in enumerate(offsets):
            hi=np.minimum(shape-1,at+o);lo=np.maximum(0,at-o)
            dx=old[tuple(hi.T)]-old[tuple(lo.T)]
            columns.append(dx.astype(np.float64)/((hi[:,axis]-lo[:,axis])*h))
        return np.column_stack(columns)
    g=gradient(pos)
    gg=(g*g).sum(1)
    valid=gg>1e-12
    delta=(new[tuple(pos.T)]-old[tuple(pos.T)]).astype(np.float64)
    coef=np.divide(-delta,dt*gg,where=valid,out=np.zeros_like(gg))
    u=coef[:,None]*g
    weights=(subdt*abs(u))/h
    neighbors=np.full(g.shape,-1,np.int32)
    for j,o in enumerate(offsets):
        donor=pos+np.where(u[:,j:j+1]>0,-1,1)*o
        use=valid & ((gradient(donor)*g).sum(1)>0)
        neighbors[use,j]=np.ravel_multi_index(donor[use].T,old.shape)
    return (np.ravel_multi_index(pos.T,old.shape).astype(np.int32),weights,
            neighbors,np.where(valid,2,0).astype(np.uint8))


def execute(memory,old,new,dt,n,*,iterations=None):
    import cupy as cp
    from gpu_region_memory import kernels
    if old.shape!=(old.shape[0],)*3 or old.dtype!=np.float32 or new.dtype!=np.float32:
        raise ValueError('Long GPU schedule requires the frozen cubic float32 grid')
    ids,weights,neighbors,mode=map(cp.asarray,coefficients(old,new,memory.h,dt,dt/n,memory.band))
    k=kernels();size=np.int32(old.shape[0]);dense=((old.size+255)//256,);active=((len(ids)+255)//256,)
    original=cp.asarray(old)
    src=[cp.asarray(a) for a in (memory.load,memory.bad,memory.known)]
    dst=[cp.empty_like(a) for a in src]
    k['initialize_out'](dense,(256,),(*src,size,*dst))
    for i in range(n if iterations is None else iterations):
        if len(ids):
            k['extend_memory'](active,(256,),(ids,np.int32(len(ids)),weights,neighbors,mode,*src,*dst))
        if i==0:
            k['clear_outside'](dense,(256,),(*src,original,size,np.float64(memory.band)))
        src,dst=dst,src
    return tuple(cp.asnumpy(a) for a in src)


def install():
    import region_control as module
    prior=module.EulerianMemory.transport
    def transport(self,old,new,dt):
        start=time.perf_counter()
        try:
            return prior(self,old,new,dt)
        except RuntimeError as exc:
            if not str(exc).startswith('Memory transport exceeds execution budget:'):
                raise
        rate=float(module.memory_rate(old,new,self.known,self.h,dt,self.band))
        n=max(1,math.ceil(dt*rate/.45))
        self.load,self.bad,self.known=execute(self,old,new,dt,n)
        self.check()
        self.events.append(dict(advection_substeps=n,maximum_courant=dt*rate/n,seconds=time.perf_counter()-start,
                                method='gpu_active_band_frozen_upwind'))
        print('GPU_MEMORY_TRANSPORT',self.events[-1],flush=True)
    module.EulerianMemory.transport=transport
