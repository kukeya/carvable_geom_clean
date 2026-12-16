"""Isolated exact-distance grid cache acceleration.

The coarse lattice supplies an actual mesh triangle, hence a valid distance
upper bound. Full BVH traversal still proves the nearest triangle. Signs are
propagated only along edges for which d(a)+d(b)>|a-b|+guard, which excludes
opposite signs by the signed-distance Lipschitz inequality. Remaining signs
use the production CPU winding implementation.
"""
import cg_native as _cg
from pathlib import Path
import sys,time
import numpy as np
import cupy as cp

BASE=Path(__file__).resolve().parent
if str(BASE) not in sys.path:sys.path.append(str(BASE))
from sign_seed_cache import SeedCertifiedNodalEnvelope


class GridCacheAccel(SeedCertifiedNodalEnvelope):
    def __init__(self,oracle,seed_stride=8,propagation_steps=16,seed_nearest=True,conservative_float_bounds=False):
        super().__init__(oracle,seed_stride=seed_stride)
        self.propagation_steps=int(propagation_steps);self.seed_nearest=bool(seed_nearest)
        self.conservative_float_bounds=bool(conservative_float_bounds)
        self.kernels={n:_cg.kernel('seed_cache_float' if self.conservative_float_bounds else 'seed_cache', n) for n in ['seed_face_grid','distance_grid_seeded','init_sign_grid','propagate_sign_grid']}
        t=time.perf_counter()
        for k in self.kernels.values():k.compile()
        self.compile_seconds=time.perf_counter()-t

    def complete(self,*,chunk=262144,progress=None):
        if np.isfinite(self.values).all():return self.values
        start=time.perf_counter();state=self.oracle.state;scene=state._scene;h=self.h
        axis=np.unique(np.r_[np.arange(0,256,self.seed_stride),255]).astype(np.int32)
        side=len(axis);index=np.indices((side,)*3).reshape(3,-1).T
        si=axis[index];sp=-1+si*h
        nearest=np.argmin(np.abs(np.arange(256)[:,None]-axis[None,:]),axis=1).astype(np.int32)
        guard=8*max(self.oracle.guard,scene.machine_guard)
        with cp.cuda.Device(scene.device):
            ga=cp.asarray(axis);gn=cp.asarray(nearest)
            gf=cp.empty(side**3,cp.int32);gsd=cp.empty(side**3,cp.float64);gb=cp.empty(side**3,cp.uint8)
            t=time.perf_counter()
            self.kernels['seed_face_grid'](((len(gf)+127)//128,),(128,),(ga,np.int32(side),np.float64(h),*scene.arrays,gf,gsd,gb))
            seed_d=cp.asnumpy(gsd);bad=cp.asnumpy(gb).astype(bool)
            if bad.any():seed_d[bad]=np.sqrt(np.maximum(scene.query_squared_distance(sp[bad]),0))
            seed_inside=state._exact_sign(sp,seed_d)
            seed_signed=np.where(seed_inside,-seed_d,seed_d)
            seed_seconds=time.perf_counter()-t
            dist=cp.empty(256**3,cp.float64);bad=cp.empty(256**3,cp.uint8)
            t=time.perf_counter()
            query_arrays=list(scene.arrays)
            if self.conservative_float_bounds:
                for i,sign in [(6,-1),(7,1)]:
                    host=cp.asnumpy(scene.arrays[i]);rounded=np.nextafter(host.astype(np.float32),np.float32(sign*np.inf))
                    query_arrays[i]=cp.asarray(rounded)
            self.kernels['distance_grid_seeded'](((256**3+127)//128,),(128,),(np.float64(h),ga,gn,np.int32(side),gf,np.int32(self.seed_nearest),*query_arrays,dist,bad))
            cp.cuda.get_current_stream().synchronize();distance_kernel_seconds=time.perf_counter()-t
            t=time.perf_counter();badids=cp.asnumpy(cp.flatnonzero(bad))
            if len(badids):
                ind=np.c_[badids//65536,(badids//256)%256,badids%256]
                exact=np.sqrt(np.maximum(scene.query_squared_distance(-1+ind*h),0))
                dist[cp.asarray(badids)]=cp.asarray(exact)
            distance_fallback_seconds=time.perf_counter()-t
            t=time.perf_counter();labels=cp.empty(256**3,cp.int8);other=cp.empty_like(labels)
            self.kernels['init_sign_grid'](((256**3+255)//256,),(256,),(np.float64(h),np.float64(guard),ga,gn,np.int32(side),cp.asarray(seed_signed),labels))
            initial_unknown=int(cp.count_nonzero(labels==0).get())
            counts=[initial_unknown]
            for it in range(self.propagation_steps):
                self.kernels['propagate_sign_grid'](((256**3+255)//256,),(256,),(np.float64(h),np.float64(guard),dist,labels,other))
                labels,other=other,labels
                # Synchronize only a compact count; stop after a fixed point.
                unknown=int(cp.count_nonzero(labels==0).get());counts.append(unknown)
                if unknown==counts[-2]:break
            pending=cp.asnumpy(cp.flatnonzero(labels==0))
            pending_d=cp.asnumpy(dist[cp.asarray(pending)])
            propagation_seconds=time.perf_counter()-t
            t=time.perf_counter()
            if len(pending):
                ind=np.c_[pending//65536,(pending//256)%256,pending%256]
                inside=state._exact_sign(-1+ind*h,pending_d)
                labels[cp.asarray(pending)]=cp.asarray(np.where(inside,-1,1).astype(np.int8))
            cpu_seconds=time.perf_counter()-t
            t=time.perf_counter();self.values[:]=cp.asnumpy(dist*labels).reshape(256,256,256);readback_seconds=time.perf_counter()-t
        self.seconds=time.perf_counter()-start;self.node_queries=256**3
        self.certificate=dict(method='actual triangle upper-bound seed and full float64 BVH, certified adjacent-node sign propagation',
            seed_stride=self.seed_stride,seed_nearest=self.seed_nearest,seed_count=side**3,seed_seconds=seed_seconds,
            distance_kernel_seconds=distance_kernel_seconds,distance_fallback_seconds=distance_fallback_seconds,distance_fallback_count=len(badids),
            sign_propagation_seconds=propagation_seconds,sign_unknown_by_step=counts,
            cpu_fallback_sign_seconds=cpu_seconds,cpu_fallback_sign_count=len(pending),readback_seconds=readback_seconds,
            total_seconds=self.seconds,compile_seconds=self.compile_seconds,guard=guard,
            sign_proof='Opposite signs require d(a)+d(b)<=|a-b|. An edge with larger guarded sum transfers a CPU winding sign.',
            geometry_changed=False,grid_resolution=256,distance_dtype='float64')
        self.certificate['conservative_float_bounds']=self.conservative_float_bounds
        if self.conservative_float_bounds:self.certificate['box_bound_proof']='Float boxes and point intervals round outward; subtractions, squares and sums round downward. The pruning bound never exceeds exact box distance.'
        if progress:progress(dict(completed_nodes=256**3,total_nodes=256**3,seconds=self.seconds,certificate=self.certificate))
        return self.values
