"""Remove only exact coincident-vertex/zero-edge degeneracy after extraction.

No near-point weld, displacement, remeshing, tolerance, or region special case.
The normal embedded/closed/orientation gate still validates the result.
"""
import numpy as np
import trimesh


def clean(mesh):
    vertices=np.asarray(mesh.vertices,np.float64);faces=np.asarray(mesh.faces,np.int64)
    unique,inverse=np.unique(vertices,axis=0,return_inverse=True)
    merged=len(vertices)-len(unique)
    mapped=inverse[faces]
    repeated=(mapped[:,0]==mapped[:,1])|(mapped[:,1]==mapped[:,2])|(mapped[:,0]==mapped[:,2])
    removed=int(repeated.sum())
    info=dict(exact_duplicate_vertices=merged,zero_edge_faces_removed=removed,
        coordinate_displacement=0.,near_point_welding=False,region_specific=False,
        policy='exact coordinate equality only; downstream geometry gates unchanged')
    if not merged and not removed:return mesh,info
    if not np.array_equal(unique[inverse],vertices):raise RuntimeError('cleanup moved coordinates')
    result=trimesh.Trimesh(unique,mapped[~repeated],process=False)
    return result,info
