"""Build canonical chart arrays directly. Preserve the original BLAS batch shapes."""
import numpy as np
from numba import njit
@njit(cache=True)
def patch_arrays(ids,begin,values,stamp,tag,anchor,cells):
    upper=1
    for node in ids:upper+=begin[node+1]-begin[node]
    tmp=np.empty(upper,np.int64);tmp[0]=anchor;n=1;stamp[anchor]=tag
    for node in ids:
        for j in range(begin[node],begin[node+1]):
            p=values[j]
            if stamp[p]!=tag:
                tmp[n]=p;n+=1;stamp[p]=tag
    patches=np.sort(tmp[:n]);unique_cells=0;last=-1
    for p in patches:
        if p//12!=last:unique_cells+=1;last=p//12
    coords=np.empty((unique_cells,3),np.int64);n=0;last=-1
    for p in patches:
        if p//12!=last:
            last=p//12
            for j in range(3):coords[n,j]=cells[last,j]
            n+=1
    return patches,coords
@njit(cache=True)
def selected_samples(centre,samples,delta,uv,radii,dist,planar):
    use=np.empty(len(samples),np.bool_);n=1
    rr=max(radii[0],radii[1])
    for i in range(len(samples)):
        a=uv[i,0]/radii[0];b=uv[i,1]/radii[1]
        intrinsic=dist[i]
        if planar:
            x,y,z=delta[i]
            intrinsic=np.sqrt(x*x+y*y+z*z)
        use[i]=max(np.sqrt(a*a+b*b),intrinsic/rr)<3.
        if use[i]:n+=1
    chosen=np.empty((n,3),np.float64);chosen[0]=centre;k=1
    for i in range(len(use)):
        if use[i]:chosen[k]=samples[i];k+=1
    return chosen
def fill(graph,requests,anchors,answers):
    stamp=np.zeros(len(graph.cells)*12,np.int32)
    pad=float(np.linalg.norm(graph.state.spacing))
    for tag,((args,chart),(ids,ds),anchor) in enumerate(zip(requests,answers,anchors),1):
        if anchor<0:raise RuntimeError('invalid chart anchor')
        centre,normal,tangents,radii,node=args
        patches,cells=patch_arrays(ids,graph.node_patch_offsets,graph.node_patch_ids,stamp,tag,anchor,graph.cells)
        samples=graph.points[ids];delta=samples-centre
        h=delta@normal;align=graph.normals[ids]@normal
        lo=float(h.min());hi=float(h.max());height=max(abs(lo),abs(hi))
        planar=bool(height<=128*np.finfo(float).eps*max(1.,float(np.max(np.abs(samples)))))
        chart.update(valid=True,type='raw_zero_edge_graph',zero_cells=cells,patch_ids=patches,root_node_ids=ids,
              root_node_distances=ds,source_patch_id=int(anchor),surface_samples=selected_samples(centre,samples,delta,delta@tangents,radii,ds,planar),
              normal_height=height,z_lower=lo,z_upper=hi,continuous_certificate=False,local_component_sampling=True,
              source_facing_sign_gate=False,normal_diagnostic_min=float(align.min()),normal_diagnostic_nonpositive_nodes=int(np.count_nonzero(align<=0)),
              grid_cell_padding_length=pad,physical_graph_support_radius=3.*float(np.max(radii)),sampled_planar_shortcut=planar,
              metric='max(tangent_q, sampled_intrinsic_distance/r_max)',support_scale=1.,
              authority='current_raw_grid_edge_zeros_and_bilinear_face_topology')
