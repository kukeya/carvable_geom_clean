"""Immutable float64 CUDA nearest-triangle BVH and feature-pseudonormal sign.

The host BVH is rebuilt once for a changed mesh; all contact and interval batches
share its device arrays. Signed queries follow libigl's feature pseudonormal
selection. A CPU libigl fallback handles numerical sign-band boundaries and
undefined feature normals. This module does not alter tool/sample geometry.
"""
import cg_native as _cg
from pathlib import Path
import time
import numpy as np
import cupy as cp
import igl
from numba import njit


def _normal_arrays(v,f):
    triangles=v[f];cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);area=np.linalg.norm(cross,axis=1)
    fn=np.divide(cross,area[:,None],out=np.zeros_like(cross),where=area[:,None]>0)
    vn=igl.per_vertex_normals(v,f,igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE,fn)
    vn=np.nan_to_num(vn)
    _,unique,emap,*_=igl.unique_edge_map(f)
    inv=emap.reshape(3,len(f)).T.reshape(-1)
    en=np.zeros((len(unique),3));np.add.at(en,inv,np.repeat(fn,3,axis=0));length=np.linalg.norm(en,axis=1)
    en=np.divide(en,length[:,None],out=np.zeros_like(en),where=length[:,None]>0)
    return np.ascontiguousarray(triangles),fn,np.ascontiguousarray(vn[f]),np.ascontiguousarray(en[inv].reshape(-1,3,3)),area


@njit(cache=True)
def _bvh_arrays(tmin,tmax,centres,leaf_size):
    n=len(tmin);ids=np.arange(n,dtype=np.int32);size=2*n
    lows=np.empty((size,3));highs=np.empty((size,3));left=np.full(size,-1,np.int32);right=np.full(size,-1,np.int32);starts=np.zeros(size,np.int32);counts=np.zeros(size,np.int32)
    stack=np.empty((64,4),np.int64);stack[0]=[0,n,0,0];top=1;used=1;maxdepth=0
    while top:
        top-=1;begin,end,node,depth=stack[top];maxdepth=max(maxdepth,depth)
        lo=np.full(3,np.inf);hi=np.full(3,-np.inf);clo=np.full(3,np.inf);chi=np.full(3,-np.inf)
        for row in range(begin,end):
            t=ids[row]
            for k in range(3):
                lo[k]=min(lo[k],tmin[t,k]);hi[k]=max(hi[k],tmax[t,k]);clo[k]=min(clo[k],centres[t,k]);chi[k]=max(chi[k],centres[t,k])
        for k in range(3):lows[node,k]=np.nextafter(lo[k],-np.inf);highs[node,k]=np.nextafter(hi[k],np.inf)
        starts[node]=begin;counts[node]=end-begin
        if end-begin>leaf_size:
            axis=0
            for k in range(1,3):
                if chi[k]-clo[k]>chi[axis]-clo[axis]:axis=k
            mid=(begin+end)//2;low=begin;high=end-1
            while low<high:
                pivot=centres[ids[(low+high)//2],axis];i=low;j=high
                while i<=j:
                    while centres[ids[i],axis]<pivot:i+=1
                    while centres[ids[j],axis]>pivot:j-=1
                    if i<=j:
                        temp=ids[i];ids[i]=ids[j];ids[j]=temp;i+=1;j-=1
                if mid<=j:high=j
                elif mid>=i:low=i
                else:break
            counts[node]=0;left[node]=used;right[node]=used+1
            stack[top]=[mid,end,used+1,depth+1];top+=1;stack[top]=[begin,mid,used,depth+1];top+=1;used+=2
    return ids,lows[:used],highs[:used],left[:used],right[:used],starts[:used],counts[:used],maxdepth


def collision_boxes(lo, hi):
    """Packed pairs of float3. Enclose both original endpoints after rounding."""
    boxes = np.empty((len(lo), 2, 3), dtype=np.float32)
    boxes[:, 0] = (lo + hi) * .5
    extent = np.maximum(hi - boxes[:, 0], boxes[:, 0] - lo)
    boxes[:, 1] = np.nextafter(extent.astype(np.float32), np.float32(np.inf))
    return boxes


def _bvh(tris,leaf_size):
    tmin=tris.min(axis=1);tmax=tris.max(axis=1);centres=(tmin+tmax)/2
    values=_bvh_arrays(tmin,tmax,centres,leaf_size)
    return values[0],dict(zip(['lows','highs','left','right','start','count'],values[1:7])),int(values[-1])


class GPUScene:
    def __init__(self,vertices,faces,device=0,leaf_size=8,reference_fallback=True):
        started=time.perf_counter()
        if not 1<=int(leaf_size)<=64:raise ValueError('leaf size1..64 required')
        self.V=np.ascontiguousarray(vertices,np.float64);self.F=np.ascontiguousarray(faces,np.int64)
        if self.V.ndim!=2 or self.V.shape[1]!=3 or self.F.ndim!=2 or self.F.shape[1]!=3 or not len(self.F):raise ValueError('nonempty triangle arrays required')
        if not np.isfinite(self.V).all() or np.min(self.F)<0 or np.max(self.F)>=len(self.V):raise ValueError('invalid immutable mesh')
        self.device=int(device);self.reference_fallback=reference_fallback;self._reference=None;self._winding_reference=None;self._reference_tree=None
        extent=max(1.,float(np.linalg.norm(np.ptp(self.V,axis=0))));self.roundoff=8*np.finfo('float32').eps*extent;self.machine_guard=1024*np.finfo('float64').eps*extent
        t=time.perf_counter();tri,fn,vn,en,area=_normal_arrays(self.V,self.F)
        if not np.any(area>0):raise ValueError('at least one nondegenerate triangle required')
        self.normal_build_seconds=time.perf_counter()-t
        t=time.perf_counter();order,tree,self.max_depth=_bvh(tri,int(leaf_size));self.bvh_build_seconds=time.perf_counter()-t
        if self.max_depth>=60:raise ValueError('GPU BVH stack depth exceeded')
        t=time.perf_counter()
        with cp.cuda.Device(self.device):
            self.arrays=[cp.asarray(np.ascontiguousarray(x)) for x in [tri[order],fn[order],vn[order],en[order],area[order],order,*tree.values()]]
            cp.cuda.get_current_stream().synchronize()
            self.kernel=_cg.kernel('gpu_geometry', 'nearest_signed')
            self.distance_kernel=_cg.kernel('gpu_geometry', 'nearest_distance_only')
            self.signed_kernel=_cg.kernel('gpu_geometry', 'nearest_signed_only')
        self.upload_seconds=time.perf_counter()-t
        t=time.perf_counter()
        with cp.cuda.Device(self.device):
            self.kernel.compile();self.distance_kernel.compile();self.signed_kernel.compile()
        self.compile_seconds=time.perf_counter()-t;self.build_seconds=time.perf_counter()-started
        self.query_seconds=0.;self.kernel_seconds=0.;self.calls=0;self.query_count=0;self.fallback_count=0;self.fallback_seconds=0.;self.last_query_seconds=0.
        self.sign_backend='cuda_float64_feature_pseudonormal_with_cpu_boundary_fallback'
        self.distance_only_calls=0;self.signed_only_calls=0;self.host_result_bytes=0

    def _cpu_reference(self,points):
        if self._reference is None:
            import sys
            fast=Path(__file__).resolve().parents[1]/'deps/fast'
            if str(fast) not in sys.path:sys.path.insert(0,str(fast))
            from regional_repair_20261024.fast_tolerance.pseudonormal.cached_pseudo import CachedPseudoDistance
            self._reference=CachedPseudoDistance(self.V,self.F)
        return self._reference(points)

    def query(self,points):
        started=time.perf_counter();p=np.ascontiguousarray(points,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 query points required')
        n=len(p)
        if not n:return dict(squared_distance=np.empty(0),signed_distance=np.empty(0),face=np.empty(0,np.int32),closest_point=np.empty((0,3)),fallback=np.empty(0,bool))
        with cp.cuda.Device(self.device):
            gp=cp.asarray(p);gd=cp.empty(n,cp.float64);gs=cp.empty(n,cp.float64);gf=cp.empty(n,cp.int32);gc=cp.empty((n,3),cp.float64);gb=cp.empty(n,cp.uint8)
            a,b=cp.cuda.Event(),cp.cuda.Event();a.record();self.kernel(((n+127)//128,),(128,),(gp,np.int32(n),*self.arrays,gd,gs,gf,gc,gb));b.record();b.synchronize();self.kernel_seconds+=cp.cuda.get_elapsed_time(a,b)/1000
            d2,sd,face,closest,bad=[cp.asnumpy(x) for x in [gd,gs,gf,gc,gb]]
        fallback=bad.astype(bool)|((np.abs(np.abs(sd)-self.roundoff)<=self.machine_guard))
        if np.any(fallback):
            if not self.reference_fallback:raise RuntimeError('GPU feature sign requires CPU fallback')
            t=time.perf_counter()
            guarded=fallback&~bad.astype(bool)
            if np.any(guarded):sd[guarded]=self._cpu_reference(p[guarded])
            invalid=bad.astype(bool)|(face<0)|~np.isfinite(d2)
            if np.any(invalid):
                if self._reference_tree is None:self._reference_tree=igl.AABB();self._reference_tree.init(self.V,self.F)
                d2[invalid],face[invalid],closest[invalid]=self._reference_tree.squared_distance(self.V,self.F,p[invalid])
                if self._winding_reference is None:
                    import sys
                    fast=Path(__file__).resolve().parents[1]/'deps/fast'
                    if str(fast) not in sys.path:sys.path.insert(0,str(fast))
                    from regional_repair_20261024.fast_tolerance.cached_signed import CachedSignedDistance
                    self._winding_reference=CachedSignedDistance(self.V,self.F)
                sd[invalid]=self._winding_reference(p[invalid])
            self.fallback_seconds+=time.perf_counter()-t;self.fallback_count+=int(fallback.sum())
        if not np.isfinite(d2).all() or not np.isfinite(sd).all() or not np.isfinite(closest).all() or np.any(face<0):raise RuntimeError('undefined GPU/CPU closest geometry cannot certify clearance')
        self.last_query_seconds=time.perf_counter()-started;self.query_seconds+=self.last_query_seconds;self.calls+=1;self.query_count+=n
        self.host_result_bytes+=n*(8+8+4+24+1)
        return dict(squared_distance=d2,signed_distance=sd,face=face,closest_point=closest,fallback=fallback)

    def _value_query(self,points,*,signed,geometric_magnitude=False):
        """One float64 result per point, using the complete query's fallback.

        The kernel keeps nearest-feature validity checks so that an undefined
        feature pseudonormal triggers exactly the same CPU-distance fallback as
        query(). It avoids allocating or transferring unrequested geometry.
        """
        started=time.perf_counter();p=np.ascontiguousarray(points,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 query points required')
        n=len(p)
        if not n:return np.empty(0,np.float64)
        with cp.cuda.Device(self.device):
            gp=cp.asarray(p);gv=cp.empty(n,cp.float64);gb=cp.empty(n,cp.uint8)
            a,b=cp.cuda.Event(),cp.cuda.Event();a.record()
            kernel=self.signed_kernel if signed else self.distance_kernel
            kernel(((n+127)//128,),(128,),(gp,np.int32(n),*self.arrays,gv,gb))
            b.record();b.synchronize();self.kernel_seconds+=cp.cuda.get_elapsed_time(a,b)/1000
            value,bad=cp.asnumpy(gv),cp.asnumpy(gb).astype(bool)
        magnitude=np.abs(value) if signed and geometric_magnitude else None
        fallback=bad.copy()
        if signed:fallback|=np.abs(np.abs(value)-self.roundoff)<=self.machine_guard
        if np.any(fallback):
            if not self.reference_fallback:raise RuntimeError('GPU feature sign requires CPU fallback')
            t=time.perf_counter()
            if signed:
                guarded=fallback&~bad
                if np.any(guarded):value[guarded]=self._cpu_reference(p[guarded])
                if np.any(bad):
                    # Exactly the same signed fallback used by query().
                    if self._winding_reference is None:
                        import sys
                        fast=Path(__file__).resolve().parents[1]/'deps/fast'
                        if str(fast) not in sys.path:sys.path.insert(0,str(fast))
                        from regional_repair_20261024.fast_tolerance.cached_signed import CachedSignedDistance
                        self._winding_reference=CachedSignedDistance(self.V,self.F)
                    value[bad]=self._winding_reference(p[bad])
                    if geometric_magnitude:
                        if self._reference_tree is None:self._reference_tree=igl.AABB();self._reference_tree.init(self.V,self.F)
                        magnitude[bad]=np.sqrt(np.maximum(self._reference_tree.squared_distance(self.V,self.F,p[bad])[0],0))
            else:
                if self._reference_tree is None:self._reference_tree=igl.AABB();self._reference_tree.init(self.V,self.F)
                value[bad]=self._reference_tree.squared_distance(self.V,self.F,p[bad])[0]
            self.fallback_seconds+=time.perf_counter()-t;self.fallback_count+=int(fallback.sum())
        if geometric_magnitude:value=np.where(value<0,-magnitude,magnitude)
        if not np.isfinite(value).all():raise RuntimeError('undefined GPU/CPU distance cannot certify clearance')
        self.last_query_seconds=time.perf_counter()-started;self.query_seconds+=self.last_query_seconds;self.calls+=1;self.query_count+=n
        self.host_result_bytes+=n*9
        if signed:self.signed_only_calls+=1
        else:self.distance_only_calls+=1
        return value

    def query_squared_distance(self,points):
        """Return float64 (N,) squared distances without geometry readback."""
        return self._value_query(points,signed=False)

    def query_signed_distance(self,points,*,geometric_magnitude=False):
        """Return float64 (N,) signed distances with unchanged sign fallback.

        geometric_magnitude reproduces a consumer that uses the original
        signed query only for its sign and sqrt(squared_distance) for magnitude.
        """
        return self._value_query(points,signed=True,geometric_magnitude=geometric_magnitude)

    def signed_distance(self,points):return self.query_signed_distance(points)
    def squared_distance(self,points):
        r=self.query(points);return r['squared_distance'],r['face'],r['closest_point']
    def info(self):return dict(backend=self.sign_backend,vertices=len(self.V),faces=len(self.F),bvh_depth=self.max_depth,build_seconds=self.build_seconds,normal_build_seconds=self.normal_build_seconds,bvh_build_seconds=self.bvh_build_seconds,upload_seconds=self.upload_seconds,compile_seconds=self.compile_seconds,query_seconds=self.query_seconds,kernel_seconds=self.kernel_seconds,calls=self.calls,query_count=self.query_count,fallback_count=self.fallback_count,fallback_seconds=self.fallback_seconds,device=self.device,roundoff=self.roundoff,distance_only_calls=self.distance_only_calls,signed_only_calls=self.signed_only_calls,host_result_bytes=self.host_result_bytes)
