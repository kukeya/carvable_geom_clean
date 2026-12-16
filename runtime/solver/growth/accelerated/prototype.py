"""Isolated GPU operator experiment. The reference owns projection and chart semantics."""
import cg_native as _cg
import inspect
import math
from pathlib import Path
import textwrap
from contextlib import contextmanager
import numpy as np
from scipy.spatial import cKDTree
import candidate as reference

HERE=Path(__file__).resolve().parent
COUNTS={'source_searches':0,'walk_launches':0,'capacity_retries':0,'pair_launches':0,'candidate_pairs':0,'small_reference_calls':0}

def launch(kernel,n,args):
    if n:kernel(((n+127)//128,),(128,),(np.int32(n),*args))

def code():
    import cupy as cp
    return _cg.module('batch')

def i32(a):
    a=np.asarray(a)
    if a.size and (a.min() < -2147483648 or a.max()>2147483647):
        raise OverflowError('CSR exceeds int32 range')
    return np.ascontiguousarray(a,dtype=np.int32)

def offsets(lengths):
    return i32(np.r_[0,np.cumsum(lengths,dtype=np.int64)])

def batched_walk(graph,seeds,limits):
    import cupy as cp
    adj=graph.adjacency
    kernel=code().get_function('walks')
    edge=reference.edge_cost(graph.points,adj.indptr,adj.indices)
    offs,ids,weights=map(cp.asarray,(i32(adj.indptr),i32(adj.indices),edge))
    COUNTS['source_searches']+=len(seeds)
    out=[None]*len(seeds)
    pending=np.arange(len(seeds));cap=128
    while len(pending):
        more=[]
        # Includes the hash table, indexed heap, positions, nodes and FP64 distances.
        chunk=max(1,min(4096,64*1024**2//(cap*28)))
        for start in range(0,len(pending),chunk):
            work=pending[start:start+chunk];n=len(work)
            maps=cp.full((2*cap,n),-1,np.int32)
            order=cp.empty((cap,n),np.int32);dist=cp.empty((cap,n),np.float64)
            heap=cp.empty_like(order);position=cp.empty_like(order);size=cp.empty(n,np.int32)
            COUNTS['walk_launches']+=1
            launch(kernel,n,(np.int32(cap),offs,ids,weights,cp.asarray(i32(seeds[work])),
                              cp.asarray(limits[work]),maps,order,dist,heap,position,size))
            sizes=size.get();complete=sizes>=0
            if np.any(complete):
                stop=int(sizes[complete].max())
                nodes=order[:stop].get().T;values=dist[:stop].get().T
                for j in np.flatnonzero(complete):
                    out[work[j]]=(nodes[j,:sizes[j]].astype(np.int64),values[j,:sizes[j]].copy())
            more.extend(work[~complete]);COUNTS['capacity_retries']+=int((~complete).sum())
        if more and cap>=len(graph.points):
            raise RuntimeError('walk reached impossible distinct-node count')
        pending=np.asarray(more,dtype=np.int64);cap*=2
    return out

@contextmanager
def gpu_charts(graph):
    """Defer chart materialization until all requested radii are known."""
    original=graph.source_patch;requests=[]
    def enqueue(centre,normal,tangents,radii,source_node=None):
        if source_node is None:raise ValueError('missing source node')
        chart={'source_node_id':int(source_node)}
        requests.append(((centre,normal,tangents,radii,source_node),chart));return chart
    graph.source_patch=enqueue
    try:yield
    finally:graph.source_patch=original
    if not requests:return
    from sdf_native import surface_graph as mod
    anchors=graph.locate_patches(np.asarray([r[0][0] for r in requests]))
    seeds=np.asarray([r[0][-1] for r in requests],np.int64)
    limits=3*np.asarray([np.max(r[0][3]) for r in requests])+float(np.linalg.norm(graph.state.spacing))
    answers=batched_walk(graph,seeds,limits)
    from compact import fill
    fill(graph,requests,anchors,answers)

class BatchEnvelope:
    def __init__(self,state,graph,kernels,stock):
        import fast_envelope
        import cupy as cp
        from sdf_native.kernels import _check_snapshot
        for kernel in kernels:_check_snapshot(kernel,state)
        self.state=state;self.graph=graph;self.kernels=kernels;self.stock=stock
        self.witnesses=set()
        self.keys,self.offset,self.nodes=fast_envelope.prepare(graph)
        self.vertices=cp.asarray(np.ascontiguousarray(graph.points,np.float64))
        self.graph_offset=cp.asarray(i32(self.offset));self.graph_nodes=cp.asarray(i32(self.nodes))
        self.centres=np.array([k.centre for k in kernels])
        self.radius=np.array([np.max(k.radii) for k in kernels])
        self.amplitude=np.array([k.amplitude for k in kernels]);self.planar=np.array([k.chart['sampled_planar_shortcut'] for k in kernels],np.int32)
        patches=[i32(k.chart['patch_ids']) for k in kernels]
        ids=[i32(k.chart['root_node_ids']) for k in kernels];order=[np.argsort(a) for a in ids]
        self.packed=list(map(cp.asarray,(offsets(list(map(len,patches))),np.concatenate(patches),
                      offsets(list(map(len,ids))),np.concatenate([a[i] for a,i in zip(ids,order)]),
                      np.concatenate([np.asarray(k.chart['root_node_distances'])[i] for k,i in zip(kernels,order)]))))
        self.rad=cp.asarray(self.radius);self.pl=cp.asarray(self.planar)
        module=code();self.incident=module.get_function('incident');self.pair=module.get_function('pair_metric');self.maximum=module.get_function('envelope_max')
        self.safe_domain=np.max(np.abs(np.r_[state.min_bound,state.max_bound]))<=1.
        self.checks=0
    def __call__(self,points,kernels,state=None):
        import cupy as cp
        from sdf_native import kernels as mod
        if state is not self.state or kernels is not self.kernels:raise ValueError('stale batch')
        points=np.asarray(points,float).reshape(-1,3)
        if len(points)*len(kernels)<=100000 or not np.isfinite(points).all() or not mod._zero_layer_mask(points,state).all():
            COUNTS['small_reference_calls']+=1
            return self.stock(points,kernels,state=state)
        patches=self.graph.locate_patches(points)
        slots=np.searchsorted(self.keys,patches)
        valid=(slots<len(self.keys)) & (self.keys[np.minimum(slots,len(self.keys)-1)]==patches)
        lengths=np.zeros(len(slots),np.int32)
        lengths[valid]=self.offset[slots[valid]+1]-self.offset[slots[valid]]
        starts=offsets(lengths)
        qpack=[cp.asarray(starts),cp.empty(int(starts[-1]),np.int32),cp.empty(int(starts[-1]),np.float64)]
        launch(self.incident,len(points),(cp.asarray(np.ascontiguousarray(points)),self.vertices,
               qpack[0],cp.asarray(i32(slots)),self.graph_offset,self.graph_nodes,*qpack[1:]))
        patch=cp.asarray(i32(patches));tree=cKDTree(points);output=cp.zeros(len(points),np.float64)
        for start in range(0,len(kernels),128):
            end=min(len(kernels),start+128)
            found=tree.query_ball_point(self.centres[start:end],3*self.radius[start:end],return_sorted=False)
            counts=np.fromiter(map(len,found),dtype=int,count=len(found))
            if counts.sum()==0:continue
            qi=i32(np.concatenate([np.asarray(v,dtype=np.int32) for v in found]))
            si=np.repeat(np.arange(start,end,dtype=np.int32),counts)
            tangent=np.empty(len(qi));planar=np.zeros(len(qi));sel=np.cumsum(np.r_[0,counts])
            # Match the frozen NumPy/BLAS contraction and exp rounding on this host.
            for j in np.flatnonzero(counts):
                s=j+start;k=kernels[s]
                sl=slice(sel[j],sel[j+1]);d=points[qi[sl]]-k.centre
                tangent[sl]=np.sqrt(np.sum(((d@k.tangents)/k.radii)**2,axis=1))
                if self.planar[s]:planar[sl]=np.linalg.norm(d,axis=1)
            dq=cp.asarray(qi);ds=cp.asarray(si);result=cp.empty(len(qi),np.float64)
            COUNTS['pair_launches']+=1;COUNTS['candidate_pairs']+=len(qi)
            launch(self.pair,len(qi),(ds,dq,patch,*self.packed,*qpack,cp.asarray(tangent),cp.asarray(planar),self.rad,self.pl,result))
            metric=result.get();use=metric<3.
            for j in np.flatnonzero(counts):
                if self.checks>=64:break
                sl=slice(sel[j],sel[j+1]);ids=qi[sl];q=metric[sl]
                orig=mod.kernel_q(points[ids],kernels[start+j],state,patches=patches[ids])
                if not np.array_equal(q<3.,orig<3.) or not np.array_equal(q[q<3.],orig[orig<3.]):
                    raise ArithmeticError('GPU pair metric changed a near-field value')
                self.checks+=1
            if use.any():
                values=self.amplitude[si[use]]*mod.radial_profile(metric[use])
                launch(self.maximum,len(values),(cp.asarray(qi[use]),cp.asarray(values),output))
            if self.safe_domain:
                self.witnesses.update(id(kernels[s]) for s in np.unique(si[(metric<2.999999)&(self.amplitude[si]>0)]))
        return output.get()

@contextmanager
def gpu_extension(state,graph,sources):
    if not sources:
        from sdf_native.velocity import extend_velocity
        yield extend_velocity
        return
    previous=reference.Envelope;reference.Envelope=BatchEnvelope
    try:
        with reference.fast_extension(state,graph,sources) as op:yield op
    finally:reference.Envelope=previous
