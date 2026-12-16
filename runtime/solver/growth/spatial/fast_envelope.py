"""Same kernel envelope, with shared patch lookup and compiled local distances.

No source pruning, changed radius, approximate distance, or relaxed branch gate.
"""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

@njit(cache=True)
def local_distances(points,patches,keys,offsets,nodes,vertices,root_ids,root_distances):
    result=np.full(len(points),np.inf)
    for i in range(len(points)):
        k=np.searchsorted(keys,patches[i])
        if k>=len(keys) or keys[k]!=patches[i]:continue
        for j in range(offsets[k],offsets[k+1]):
            node=nodes[j];offset=np.searchsorted(root_ids,node)
            if offset>=len(root_ids) or root_ids[offset]!=node:continue
            dx=points[i,0]-vertices[node,0];dy=points[i,1]-vertices[node,1];dz=points[i,2]-vertices[node,2]
            distance=np.sqrt(dx*dx+dy*dy+dz*dz)+root_distances[offset]
            result[i]=min(result[i],distance)
    return result


def prepare(graph):
    cached=getattr(graph,'_local_scale_csr',None)
    if cached is not None:return cached
    graph._make_patch_nodes();keys=np.array(sorted(graph.patch_nodes),np.int64)
    lengths=np.array([len(graph.patch_nodes[k]) for k in keys],np.int64)
    offsets=np.r_[0,np.cumsum(lengths)];nodes=np.concatenate([graph.patch_nodes[k] for k in keys]).astype(np.int64)
    graph._local_scale_csr=(keys,offsets,nodes);return graph._local_scale_csr


def install():
    import sdf_native.kernels as module
    original_q=module.kernel_q;original_envelope=module.evaluate_envelope
    parity=dict(calls=0,max_finite_error=0.,membership_mismatches=0,exact=True)
    def kernel_q(points,kernel,state,*,patches=None):
        module._check_snapshot(kernel,state);points=np.asarray(points,float).reshape(-1,3)
        graph=module.get_surface_graph(state)
        if patches is None:patches=graph.locate_patches(points)
        allowed=np.asarray(kernel.chart['patch_ids'],np.int64)
        uv=(points-kernel.centre)@kernel.tangents
        tangent=np.sqrt(np.sum((uv/kernel.radii)**2,axis=1))
        belongs=(tangent<3.)&np.isin(patches,allowed);q=np.full(len(points),np.inf)
        selected=np.flatnonzero(belongs)
        if len(selected):
            if kernel.chart['sampled_planar_shortcut']:
                distances=np.linalg.norm(points[selected]-kernel.centre,axis=1)
            else:
                order=getattr(kernel,'_graph_node_order',None)
                if order is None:
                    ids=np.asarray(kernel.chart['root_node_ids'],np.int64);d=np.asarray(kernel.chart['root_node_distances'],float)
                    sort=np.argsort(ids);order=(ids[sort],d[sort]);kernel._graph_node_order=order
                keys,offsets,nodes=prepare(graph)
                distances=local_distances(points[selected],patches[selected],keys,offsets,nodes,graph.points,*order)
            q[selected]=np.maximum(tangent[selected],distances/float(np.max(kernel.radii)))
        if parity['calls']<64:
            reference=original_q(points,kernel,state,patches=patches)
            mismatch=int(np.count_nonzero((q<3)!=(reference<3)))
            finite=np.isfinite(q)&np.isfinite(reference)
            error=float(np.max(np.abs(q[finite]-reference[finite]))) if finite.any() else 0.
            parity['calls']+=1;parity['membership_mismatches']+=mismatch
            parity['max_finite_error']=max(parity['max_finite_error'],error)
            parity['exact'] &= np.array_equal(q,reference)
            if mismatch or not np.array_equal(q,reference):raise RuntimeError('Fast local distances differ from original formula')
        return q
    def envelope(points,kernels,state=None):
        points=np.asarray(points,float).reshape(-1,3)
        if state is None:raise ValueError('Current raw field is required')
        if np.any(~np.isfinite(points)):raise module.NeedsGeometryError('Nonfinite envelope query')
        for kernel in kernels:module._check_snapshot(kernel,state)
        if len(points) and np.any(~module._zero_layer_mask(points,state)):
            raise module.NeedsGeometryError('Query not on current zero layer')
        result=np.zeros(len(points));graph=module.get_surface_graph(state);patches=graph.locate_patches(points)
        tree=cKDTree(points) if len(points)*len(kernels)>100000 else None
        for kernel in kernels:
            ids=np.arange(len(points)) if tree is None else np.asarray(tree.query_ball_point(kernel.centre,3*float(np.max(kernel.radii))),int)
            if not len(ids):continue
            q=kernel_q(points[ids],kernel,state,patches=patches[ids]);selected=q<3
            if selected.any():
                ids=ids[selected];result[ids]=np.maximum(result[ids],kernel.amplitude*module.radial_profile(q[selected]))
        return result
    module.kernel_q=kernel_q;module.evaluate_envelope=envelope
    return parity
