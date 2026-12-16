"""Vertical fill under connected downward-facing, grounded contact patches."""
import numpy as np
import trimesh
import igl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from plane_geometry import TOP,H,PLANE_TOL

def select_patch(mesh,obs,remaining):
    tri=mesh.triangles
    eligible=(mesh.face_normals[:,2]<0)&(tri[:,:,2].max(1)>TOP+PLANE_TOL)&(tri[:,:,2].max(1)<=TOP+H)
    edges=mesh.face_adjacency
    edges=edges[eligible[edges].all(1)]
    graph=coo_matrix((np.ones(len(edges)),edges.T),shape=(len(tri),len(tri)))
    _,labels=connected_components(graph,directed=False)
    hits=remaining&~obs['base_shadow_mask']&(obs['normals'][:,2]<0)
    def faces(points):
        return igl.point_mesh_squared_distance(np.ascontiguousarray(points),mesh.vertices,mesh.faces)[1]
    face=faces(obs['points'][hits])
    grounded=np.unique(labels[eligible&(tri[:,:,2].min(1)<=TOP+PLANE_TOL)])
    chosen=np.intersect1d(grounded,np.unique(labels[face[eligible[face]]]))
    patch=eligible&np.isin(labels,chosen)
    associated=patch[faces(obs['growth_source_points'])]
    return patch,associated

def fill_field(raw,mesh,patch,floor):
    faces=mesh.faces[patch][:,::-1]
    if not len(faces):raise ValueError('Empty grounded patch')
    ids,inv=np.unique(faces,return_inverse=True)
    roof=mesh.vertices[ids];top=inv.reshape(-1,3);n=len(roof)
    base=roof.copy();base[:,2]=floor
    pairs=top[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _,first,count=np.unique(np.sort(pairs,axis=1),axis=0,return_index=True,return_counts=True)
    a,b=pairs[first[count==1]].T
    sides=np.vstack([np.c_[b,a,a+n],np.c_[b,a+n,b+n]])
    prism=trimesh.Trimesh(np.vstack([roof,base]),np.vstack([top,top[:,::-1]+n,sides]),process=False)
    assert prism.is_watertight and prism.is_winding_consistent and prism.volume>0
    # Evaluate the metric field of the triangular prism, including a stencil halo.
    lo=np.maximum(0,np.floor((prism.bounds[0]+1)/H).astype(int)-3)
    hi=np.minimum(256,np.ceil((prism.bounds[1]+1)/H).astype(int)+4)
    slices=tuple(slice(i,j) for i,j in zip(lo,hi));idx=np.indices(hi-lo).reshape(3,-1).T+lo
    sdf=igl.signed_distance(-1+idx*H,prism.vertices,prism.faces)[0].reshape(tuple(hi-lo))
    result=raw.copy();result[slices]=np.minimum(raw[slices],sdf)
    return result
