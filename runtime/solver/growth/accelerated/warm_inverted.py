import cg_native as _cg
import numpy as np
from time import perf_counter
from collections import defaultdict
DETAIL=defaultdict(float)
from pathlib import Path
from numba import njit
from scipy.spatial import cKDTree
import prototype as base
from prototype import i32,offsets
@njit(cache=True)
def invert(start,patch,n):
    count=np.zeros(n+1,np.int32)
    for p in patch:count[p+1]+=1
    for i in range(n):count[i+1]+=count[i]
    ptr=count[:-1].copy();src=np.empty(len(patch),np.int32)
    for s in range(len(start)-1):
        for j in range(start[s],start[s+1]):
            p=patch[j];src[ptr[p]]=s;ptr[p]+=1
    return count,src
class Inverted(base.BatchEnvelope):
    def __init__(self,state,graph,kernels,stock):
        import cupy as cp
        from sdf_native import kernels as mod
        t=perf_counter()
        super().__init__(state,graph,kernels,stock)
        of,owners=invert(self.packed[0].get(),self.packed[1].get(),int(self.keys[-1])+1)
        self.first,self.owners=cp.asarray(of),cp.asarray(owners)
        self.geom=cp.asarray(np.ascontiguousarray(np.column_stack((self.centres,np.stack([k.tangents for k in kernels]).reshape(-1,6),
                       np.stack([k.radii for k in kernels]),self.radius,self.amplitude))))
        path=Path(__file__).resolve().parent
        self.short=_cg.module('precise').get_function('shortlist')
        self.bins=16384
        self.table=cp.asarray(mod.radial_profile(np.linspace(0,3,self.bins+1)))
        self.cover=cp.zeros(len(kernels),np.int32)
        DETAIL['static_index_s']+=perf_counter()-t
    def __call__(self,points,kernels,state=None):
        from sdf_native import kernels as mod
        import cupy as cp
        if state is not self.state or kernels is not self.kernels:raise ValueError('snapshot')
        points=np.asarray(points,float).reshape(-1,3)
        if len(points)*len(kernels)<=100000 or not np.isfinite(points).all() or not mod._zero_layer_mask(points,state).all():
            return self.stock(points,kernels,state=state)
        t=perf_counter()
        patch=self.graph.locate_patches(points);slot=np.searchsorted(self.keys,patch)
        valid=(slot<len(self.keys))&(self.keys[np.minimum(slot,len(self.keys)-1)]==patch)
        sizes=np.zeros(len(slot),np.int32);sizes[valid]=self.offset[slot[valid]+1]-self.offset[slot[valid]]
        starts=offsets(sizes);qs=cp.asarray(starts);pts=cp.asarray(np.ascontiguousarray(points))
        ids=cp.empty(int(starts[-1]),np.int32);ds=cp.empty(int(starts[-1]),np.float64)
        base.launch(self.incident,len(points),(pts,self.vertices,qs,cp.asarray(i32(slot)),self.graph_offset,self.graph_nodes,ids,ds))
        DETAIL['query_setup_s']+=perf_counter()-t;t=perf_counter()
        dp=cp.asarray(i32(patch));cap=max(16,2*len(points))
        while True:
            count=cp.zeros(1,np.int32)
            oq=cp.empty(cap,np.int32);os=cp.empty_like(oq);amb=cp.empty_like(oq);dist=cp.empty(cap,np.float64)
            self.short(((len(points)+3)//4,),(128,),(np.int32(len(points)),pts,dp,self.first,self.owners,np.int32(len(self.first)-1),
                       qs,ids,ds,*self.packed[2:],self.geom,self.pl,self.table,np.int32(self.bins),self.cover,count,np.int32(cap),oq,os,dist,amb))
            n=int(count.get()[0])
            if n<=cap:break
            cap=n
        DETAIL['device_shortlist_and_wait_s']+=perf_counter()-t;t=perf_counter()
        qi=oq[:n].get();si=os[:n].get();qval=dist[:n].get();uncertain=amb[:n].get().astype(bool)
        # BLAS may choose different contraction orders for different batch sizes.
        # Reproduce the original neighbor ordering and array shape only for sources
        # whose finalists' tangential term or spherical range can decide the result.
        select=np.flatnonzero(uncertain)
        if len(select):
            order=select[np.argsort(si[select],kind='stable')]
            splits=np.r_[0,np.flatnonzero(np.diff(si[order]))+1,len(order)]
            group=si[order[splits[:-1]]];tree=cKDTree(points)
            DETAIL['shortlist_read_group_s']+=perf_counter()-t;t=perf_counter()
            found=tree.query_ball_point(self.centres[group],3*self.radius[group],return_sorted=False,workers=4)
            DETAIL['recheck_KD_s']+=perf_counter()-t;t=perf_counter()
            scratch=np.zeros((max(map(len,found)),3),np.float64)
            mapping=np.full(len(points),-1,np.int32)
            for j,s in enumerate(group):
                ix=order[splits[j]:splits[j+1]]
                full=np.asarray(found[j],int);mapping[full]=np.arange(len(full))
                loc=mapping[qi[ix]];keep=loc>=0;qval[ix[~keep]]=np.inf
                if np.any(keep):
                    k=kernels[s];d=scratch[:len(full)]
                    d[loc[keep]]=points[qi[ix[keep]]]-k.centre
                    uv=(d@k.tangents)[loc[keep]]
                    tangent=np.sqrt(np.sum((uv/k.radii)**2,axis=1))
                    qval[ix[keep]]=np.maximum(qval[ix[keep]],tangent)
                mapping[full]=-1
        DETAIL['recheck_blas_and_index_s']+=perf_counter()-t;t=perf_counter()
        within=qval<3.;values=np.zeros(len(points))
        np.maximum.at(values,qi[within],self.amplitude[si[within]]*mod.radial_profile(qval[within]))
        if self.safe_domain:self.witnesses.update(id(kernels[s]) for s in np.flatnonzero(self.cover.get()))
        base.COUNTS['pair_launches']+=1;base.COUNTS['candidate_pairs']+=n
        base.COUNTS['ambiguous_finalists']=base.COUNTS.get('ambiguous_finalists',0)+len(select)
        base.COUNTS['fallback_source_calls']=base.COUNTS.get('fallback_source_calls',0)+(len(group) if len(select) else 0)
        DETAIL['reduce_s']+=perf_counter()-t
        return values
