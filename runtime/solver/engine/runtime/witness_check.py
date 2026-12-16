"""Independent SVD barycentric membership, avoiding absolute small-face cutoffs."""
import numpy as np


def reconstruct_on_triangle(triangles,points):
    tri=np.asarray(triangles,np.float64);p=np.asarray(points,np.float64)
    edges=np.stack([tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]],axis=2)
    u,s,vh=np.linalg.svd(edges,full_matrices=False)
    if np.any(s[:,1]<=0):raise ValueError('nondegenerate audited faces required')
    projection=np.einsum('nki,nk->ni',u,p-tri[:,0])/s
    coordinates=np.einsum('nij,ni->nj',vh,projection)
    weights=np.column_stack([1-coordinates.sum(1),coordinates])
    if weights.min(initial=0)<-1e-7:raise AssertionError('witness outside triangle barycentric domain')
    # Reconstruction is a convex combination of original vertices. Clamp only
    # roundoff in membership, then check strict tool intrusion at THIS point.
    weights=np.maximum(weights,0);weights/=weights.sum(1)[:,None]
    return np.einsum('ni,nij->nj',weights,tri)
