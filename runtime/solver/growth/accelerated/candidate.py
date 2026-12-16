"""Scoped alternatives for the two stages; the frozen source tree is never edited."""
import heapq
import math
from contextlib import contextmanager
from time import perf_counter
import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit(cache=True,fastmath=False)
def edge_cost(vertices,offset,neighbor):
    cost=np.empty(len(neighbor))
    for i in range(len(vertices)):
        for j in range(offset[i],offset[i+1]):
            v=vertices[neighbor[j]]-vertices[i]
            cost[j]=np.sqrt(np.dot(v,v))
    return cost


@njit(cache=True,fastmath=False)
def walk(offset,neighbor,cost,seed,limit,dist):
    touched=[np.int64(seed)]
    queue=[(0.,np.int64(seed))]
    dist[seed]=0.
    while queue:
        val,src=heapq.heappop(queue)
        if val!=dist[src]:
            continue
        for j in range(offset[src],offset[src+1]):
            dest=np.int64(neighbor[j])
            new=val+cost[j]
            if new<=limit and new<dist[dest]:
                if dist[dest]==np.inf:
                    touched.append(dest)
                dist[dest]=new
                heapq.heappush(queue,(new,dest))
    ids=np.asarray(touched)
    values=dist[ids]
    for i in ids:
        dist[i]=np.inf
    return ids,values


@njit(cache=True)
def gathered(patch_ids,offsets,lengths):
    out=np.empty(np.sum(lengths),patch_ids.dtype)
    j=0
    for i in range(len(offsets)):
        for k in range(offsets[i],offsets[i]+lengths[i]):
            out[j]=patch_ids[k];j+=1
    return out


@contextmanager
def fast_charts(graph, sources):
    from sdf_native import surface_graph as mod
    method=graph.source_patch
    g=graph.adjacency
    weights=edge_cost(graph.points,g.indptr,g.indices)
    scratch=np.full(len(graph.points),np.inf)
    def cached(vertices,offs,neighbors,i,limit):
        return walk(offs,neighbors,weights,i,limit,scratch)
    from functools import partial
    anchors={id(k.centre):int(k.chart['source_patch_id']) for k in sources}
    graph.source_patch=partial(mod.SurfaceGraph.source_patch,graph,walk=cached,gather=gathered,anchors=anchors)
    try:
        yield
    finally:
        graph.source_patch=method


@njit(cache=True)
def seed_union(seed,seen,cells,stamp):
    count=0
    for row in cells:
        for x in range(row[0],row[0]+2):
            for y in range(row[1],row[1]+2):
                for z in range(row[2],row[2]+2):
                    if seen[x,y,z]!=stamp:
                        seen[x,y,z]=stamp
                        count+=1
                    seed[x,y,z]=True
    return count


def common_band(state,kernels,alpha=1.,total_time=1.,*,return_owners=False):
    from scipy.ndimage import binary_dilation
    from sdf_native.velocity import conservative_surface_band
    if not kernels or not np.isfinite(alpha) or not np.isfinite(total_time) or alpha<=0 or total_time<=0:
        return conservative_surface_band(state,kernels,alpha,total_time,return_owners=return_owners)
    size=state.shape
    selected=np.zeros(size,np.bool_)
    stamps=np.zeros(size,np.int32)
    amount=float(alpha)*max(float(k.amplitude) for k in kernels)
    halo=int(math.ceil(amount/min(state.spacing)))+1
    count=0
    for i,k in enumerate(kernels):
        if k.state_identity!=id(state) or k.state_revision!=state.revision or not k.chart.get('valid') or not len(k.chart['zero_cells']):
            return conservative_surface_band(state,kernels,alpha,total_time,return_owners=return_owners)
        count+=seed_union(selected,stamps,np.asarray(k.chart['zero_cells'],np.int64),i+1)
    selected=binary_dilation(selected,structure=np.ones((3,3,3),bool),iterations=halo)
    info=dict(band_nodes=int(selected.sum()),seed_nodes_sum=count,pde_halo_grid_nodes=halo,displacement_budget=amount,
              band_construction="current raw zero-patch cells plus displacement and PDE stencil halo",
              kernel_radii_changed=False,kernel_amplitudes_changed=False,
              surface_support_cell_coverage="zero-edge local connected patches; analytic q determines the final response")
    return (selected,info,[{'kernel':k} for k in kernels]) if return_owners else (selected,info)


@njit(cache=True,fastmath=False)
def point_costs(points,patches,keys,offsets,nodes,vertices):
    starts=np.zeros(len(points)+1,np.int64)
    slots=np.searchsorted(keys,patches)
    for i,k in enumerate(slots):
        starts[i+1]=starts[i]
        if k<len(keys) and keys[k]==patches[i]:
            starts[i+1]+=offsets[k+1]-offsets[k]
    out=np.empty(starts[-1],np.float64)
    for i,k in enumerate(slots):
        if starts[i]==starts[i+1]:
            continue
        for j in range(offsets[k],offsets[k+1]):
            n=nodes[j]
            dx=points[i,0]-vertices[n,0];dy=points[i,1]-vertices[n,1];dz=points[i,2]-vertices[n,2]
            out[starts[i]+j-offsets[k]]=np.sqrt(dx*dx+dy*dy+dz*dz)
    return starts,slots,out


@njit(cache=True,fastmath=False)
def look(ids,starts,slots,cost,offsets,nodes,allowed,patches,root):
    out=np.full(len(ids),np.inf)
    for j,i in enumerate(ids):
        if patches[i]<0 or not allowed[patches[i]]:
            continue
        s=slots[i]
        for k in range(starts[i],starts[i+1]):
            n=nodes[offsets[s]+k-starts[i]]
            out[j]=min(out[j],cost[k]+root[n])
    return out


class Envelope:
    def __init__(self,state,graph,kernels,stock):
        import fast_envelope
        self.graph=graph
        self.keys,self.offsets,self.nodes=fast_envelope.prepare(graph)
        self.allowed=np.zeros(max(self.keys)+1,bool)
        self.root=np.full(len(graph.points),np.inf)
        self.members={}
        for k in kernels:
            pid=np.asarray(k.chart['patch_ids'],np.int64)
            rid=np.asarray(k.chart['root_node_ids'],np.int64)
            rd=np.asarray(k.chart['root_node_distances'],float)
            # The frozen local Dijkstra returns unique IDs in insertion order.
            self.members[id(k)]=(pid,rid,rd)
        self.stock=stock
        self.witnesses=set()
        self.checks=0
        self.state=state
        self.safe_domain=np.max(np.abs(np.r_[state.min_bound,state.max_bound]))<=1.
    def __call__(self,points,kernels,state=None):
        from sdf_native import kernels as mod
        assert state is self.state
        points=np.asarray(points,float).reshape(-1,3)
        if len(points)*len(kernels)<=100000 or not np.isfinite(points).all() or not mod._zero_layer_mask(points,state).all():
            return self.stock(points,kernels,state=state)
        graph=self.graph
        patches=graph.locate_patches(points)
        starts,slots,cost=point_costs(points,patches,self.keys,self.offsets,self.nodes,graph.points)
        value=np.zeros(len(points))
        tree=cKDTree(points)
        for j in range(0,len(kernels),128):
            block=kernels[j:j+128]
            centres=np.array([k.centre for k in block])
            radii=np.asarray([np.max(k.radii) for k in block])
            found=tree.query_ball_point(centres,3*radii,return_sorted=False)
            for k,rr,indices in zip(block,radii,found):
                mod._check_snapshot(k,state)
                if not indices: continue
                ids=np.asarray(indices,int)
                delta=points[ids]-k.centre
                tangent=np.sqrt(np.sum(((delta@k.tangents)/k.radii)**2,axis=1))
                pk,rids,rd=self.members[id(k)]
                self.allowed[pk]=True
                if k.chart['sampled_planar_shortcut']:
                    within=(tangent<3.)&(patches[ids]>=0)&self.allowed[np.maximum(0,patches[ids])]
                    sub=ids[within]
                    ds=np.linalg.norm(points[sub]-k.centre,axis=1)
                    q=np.maximum(tangent[within],ds/rr)
                else:
                    self.root[rids]=rd
                    ds=look(ids,starts,slots,cost,self.offsets,self.nodes,self.allowed,patches,self.root)
                    self.root[rids]=np.inf
                    sub=ids
                    q=np.maximum(tangent,ds/rr)
                self.allowed[pk]=False
                use=q<3.
                if self.checks<64:
                    original=mod.kernel_q(points[ids],k,state,patches=patches[ids])
                    assert np.array_equal(ids[original<3.],sub[use]) and np.array_equal(original[original<3.],q[use])
                    self.checks+=1
                if use.any():
                    sub=sub[use];q=q[use]
                    value[sub]=np.maximum(value[sub],k.amplitude*mod.radial_profile(q))
                    # Reuse a strict positive interior witness for the final existential
                    # coverage check. Boundary cases and kernels without one take the original path.
                    if self.safe_domain and k.amplitude>0 and np.min(q)<2.999999:
                        self.witnesses.add(id(k))
        return value


@contextmanager
def fast_extension(state,graph,sources):
    from sdf_native import kernels, velocity
    stock=kernels.evaluate_envelope
    e=Envelope(state,graph,sources,stock)
    # Dilation distributes over union. Source coverage is existential; reuse
    # only a positive interior witness already evaluated on the same roots.
    from functools import partial
    kernels.evaluate_envelope=e
    try:
        yield partial(velocity.extend_velocity,band_fn=common_band,witnesses=e.witnesses)
    finally:
        kernels.evaluate_envelope=stock
