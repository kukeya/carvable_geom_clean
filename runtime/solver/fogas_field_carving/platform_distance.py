"""Immutable FP64 nearest-triangle BVH; numerical feature ambiguity uses winding. Ancient union geometry is input only."""
import cg_native as _cg
from pathlib import Path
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


@njit(cache=False)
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


def _bvh(tris,leaf_size):
    tmin=tris.min(axis=1);tmax=tris.max(axis=1);centres=(tmin+tmax)/2
    values=_bvh_arrays(tmin,tmax,centres,leaf_size)
    return values[0],dict(zip(['lows','highs','left','right','start','count'],values[1:7])),int(values[-1])


class PlatformDistance:
    def __init__(self, v, f, z_m):
        self.v = np.ascontiguousarray(v, np.float64)
        self.f = np.ascontiguousarray(f, np.int64)
        self.z_m = float(z_m)
        self.radius = _cg.defaults()["radius_mm"]
        tri,fn,vn,en,areas=_normal_arrays(self.v,self.f)
        order,tree,depth=_bvh(tri,8)
        if depth>=60:raise ValueError("nearest-point BVH stack exceeded")
        self.arrays = [cp.asarray(np.ascontiguousarray(x)) for x in
                       (tri[order],fn[order],vn[order],en[order],areas[order],order,*tree.values())]
        self.module=_cg.module('platform_distance')
        self.device=cp.cuda.Device().id
        self.fallback_count=0

    def query(self,points,closest=False):
        p=np.ascontiguousarray(points,np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
            raise ValueError("finite Nx3 points required")
        if not len(p):return (np.empty(0),p.copy()) if closest else np.empty(0)
        with cp.cuda.Device(self.device):
            count=len(p)
            sign=cp.empty(count,cp.float64);bad=cp.empty(count,cp.uint8)
            if closest:
                near=cp.empty((count,3),cp.float64)
                name='d_space_nearest_signed'
                outputs=(cp.empty(count,cp.float64),sign,cp.empty(count,cp.int32),near,bad)
            else:
                name='d_space_nearest_signed_only'
                outputs=(sign,bad)
            self.module.get_function(name)(((count+127)//128,),(128,),(
                cp.asarray(p),np.int32(count),*self.arrays,*outputs))
            sd=sign.get(); invalid=bad.get().astype(bool)|~np.isfinite(sd)
            if closest: foot=near.get()
        if invalid.any():
            self.fallback_count+=int(invalid.sum())
            ref,_,nearest,_=igl.signed_distance(p[invalid],self.v,self.f,
                                                 igl.SIGNED_DISTANCE_TYPE_WINDING_NUMBER)
            sd[invalid]=np.copysign(np.linalg.norm(p[invalid]-nearest,axis=1),ref)
            if closest:foot[invalid]=nearest
        return (sd,foot) if closest else sd
    
    def field(self,p):
        p=np.asarray(p)
        return np.maximum(self.query(p)+self.radius,self.z_m-p[:,2])
