"""Isolated precision-preserving extraction; not installed in frozen workers."""
import numpy as np
import trimesh
from skimage.measure import marching_cubes

def extract_C(values):
    values=np.asarray(values,np.float32)
    if values.shape!=(256,256,256) or not np.isfinite(values).all():
        raise ValueError('finite uniform256 C node values required')
    vertices,faces,_,_=marching_cubes(values,0.,spacing=(2/255,)*3,
        method='lorensen',gradient_direction='ascent',allow_degenerate=False)
    # Rounding world coordinates back to float32 can collapse a valid edge.
    mesh=trimesh.Trimesh(np.asarray(vertices,np.float64)-1.,faces,process=False)
    if mesh.volume<0:mesh.invert()
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:
        raise RuntimeError('C256 collision proxy must be closed and oriented')
    return mesh
