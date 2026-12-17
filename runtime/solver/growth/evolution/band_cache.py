"""Exact D distances in the C influence band; censored intervals elsewhere.

The physical oracle continues to query true triangle distances. Censored
values must NEVER be treated as globally exact signed-distance samples.
"""
import cg_native as _cg
import time
import weakref
from pathlib import Path
import numpy as np,cupy as cp
from implicit_collision import ExactNodalEnvelope
HERE=Path(__file__).resolve().parent;ROOT=Path(__file__).resolve().parents[2];RUNTIME=ROOT/'engine/runtime'
class BandCache(ExactNodalEnvelope):
    def __init__(self,oracle,memory_band):
        # The oracle owns this cache. A strong back-reference would pin both
        # the BVH and the dense CUDA band until a cyclic GC pass.
        super().__init__(weakref.proxy(oracle))
        self.cap=oracle.re+float(memory_band)+np.sqrt(3)*self.h+64*oracle.guard;self.certificate={}
    def complete(self,**kwargs):
        if np.isfinite(self.values).all():return self.values
        names=['seed_face_grid','bounded_distance_grid','init_sign_grid','propagate_sign_grid'];kernels={n:_cg.kernel('band_cache', n)for n in names};tick=time.perf_counter()
        for k in kernels.values():k.compile()
        compile_seconds=time.perf_counter()-tick;start=time.perf_counter();scene=self.oracle.state._scene;h=self.h;axis=np.unique(np.r_[np.arange(0,256,8),255]).astype(np.int32);ns=len(axis);index=np.indices((ns,)*3).reshape(3,-1).T;sp=-1+axis[index]*h;near=np.argmin(np.abs(np.arange(256)[:,None]-axis[None,:]),axis=1).astype(np.int32);guard=8*max(self.oracle.guard,scene.machine_guard)
        ga=cp.asarray(axis);gn=cp.asarray(near);faces=cp.empty(ns**3,cp.int32);sd=cp.empty(ns**3,cp.float64);bad=cp.empty(ns**3,cp.uint8);tick=time.perf_counter();kernels['seed_face_grid'](((ns**3+127)//128,),(128,),(ga,np.int32(ns),np.float64(h),*scene.arrays,faces,sd,bad));dist=cp.asnumpy(sd);mask=cp.asnumpy(bad).astype(bool)
        if mask.any():dist[mask]=np.sqrt(np.maximum(scene.query_squared_distance(sp[mask]),0))
        inside=np.zeros(len(dist),bool);nz=dist>0
        if nz.any():inside[nz]=self.oracle.state._exact_sign(sp[nz],dist[nz])
        seed=cp.asarray(np.where(inside,-dist,dist));seed_seconds=time.perf_counter()-tick
        distance=cp.empty(256**3,cp.float64);bad=cp.empty(256**3,cp.uint8);censored=cp.empty(256**3,cp.uint8);tick=time.perf_counter();kernels['bounded_distance_grid'](((256**3+127)//128,),(128,),(np.float64(h),np.float64(self.cap),*scene.arrays,distance,bad,censored));cp.cuda.get_current_stream().synchronize();bounded_distance_seconds=time.perf_counter()-tick
        ids=cp.asnumpy(cp.flatnonzero(bad));tick=time.perf_counter()
        if len(ids):
            p=-1+np.c_[ids//65536,(ids//256)%256,ids%256]*h;d=np.sqrt(np.maximum(scene.query_squared_distance(p),0));distance[cp.asarray(ids)]=cp.asarray(np.minimum(d,self.cap));censored[cp.asarray(ids)]=cp.asarray((d>=self.cap).astype(np.uint8))
        fallback_seconds=time.perf_counter()-tick;labels=cp.empty(256**3,cp.int8);other=cp.empty_like(labels);kernels['init_sign_grid'](((256**3+255)//256,),(256,),(np.float64(h),np.float64(guard),ga,gn,np.int32(ns),seed,labels));counts=[int(cp.count_nonzero(labels==0).get())];tick=time.perf_counter()
        for _ in range(16):
            kernels['propagate_sign_grid'](((256**3+255)//256,),(256,),(np.float64(h),np.float64(guard),distance,labels,other));labels,other=other,labels;counts.append(int(cp.count_nonzero(labels==0).get()))
            if counts[-1]==counts[-2]:break
        pending=cp.asnumpy(cp.flatnonzero(labels==0))
        if len(pending):
            p=-1+np.c_[pending//65536,(pending//256)%256,pending%256]*h;d=cp.asnumpy(distance[cp.asarray(pending)]);sign=np.zeros(len(d),bool);nz=d>0
            if nz.any():sign[nz]=self.oracle.state._exact_sign(p[nz],known_distance=d[nz])
            labels[cp.asarray(pending)]=cp.asarray(np.where(sign,-1,1).astype(np.int8))
        sign_seconds=time.perf_counter()-tick;tick=time.perf_counter();self.device_values=(distance*labels).reshape((256,)*3);self.values[:]=cp.asnumpy(self.device_values);far=int(cp.count_nonzero(censored).get());readback_seconds=time.perf_counter()-tick;self.node_queries=256**3;self.seconds=time.perf_counter()-start
        self.certificate=dict(method='fVDB D plus bounded exact nearest queries, censored signed intervals beyond cap',values_are_globally_exact=False,exact_distance_band_cap=self.cap,cap_mm=self.cap/self.oracle.scale,censored_nodes=far,exact_nodes=256**3-far,compile_seconds=compile_seconds,seed_seconds=seed_seconds,bounded_distance_seconds=bounded_distance_seconds,distance_fallback_count=len(ids),distance_fallback_seconds=fallback_seconds,sign_seconds=sign_seconds,sign_unknown_by_step=counts,sign_reference_fallback_count=len(pending),readback_seconds=readback_seconds,total_seconds=self.seconds,scope='Experimental one round; no additional surface validation',enclosure='Censored nodes contribute one-sided distance intervals; true oracle values still come from D triangles')
        self.certificate['zero_distance_sign_shortcut']=True
        self.certificate['winding']=self.oracle.state._winding.info() if self.oracle.state._winding is not None else None
        return self.values
    def bounds(self,points):
        p=np.asarray(points,np.float64);lower=np.full(len(p),-np.inf);upper=np.full(len(p),np.inf);valid=np.all((p>=-1)&(p<=1),axis=1)
        if not valid.any():return lower,upper
        x=(p[valid]+1)/self.h;cell=np.minimum(np.floor(x).astype(int),254);t=x-cell;bits=np.array([[i,j,k]for i in [0,1]for j in [0,1]for k in [0,1]]);ij=cell[:,None,:]+bits[None,:,:];v=self.values[ij[:,:,0],ij[:,:,1],ij[:,:,2]];guard=8*self.node_error_bound;r=np.linalg.norm((bits[None,:,:]-t[:,None,:])*self.h,axis=2)
        lo=v-guard;hi=v+guard;lo[v<=-self.cap+guard]=-np.inf;hi[v>=self.cap-guard]=np.inf;lower[valid]=np.max(lo-r,axis=1);upper[valid]=np.min(hi+r,axis=1)
        return np.nextafter(lower,-np.inf),np.nextafter(upper,np.inf)
