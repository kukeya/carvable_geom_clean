"""Canonical ordering used by the frozen closing operator."""
import numpy as np
import trimesh

def canonical_mesh(vertices,faces):
    vertices=np.asarray(vertices,np.float32).astype(np.float64);faces=np.asarray(faces,np.int64)
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    if mesh.volume<0:mesh=trimesh.Trimesh(vertices,faces[:,::-1],process=False)
    return mesh
