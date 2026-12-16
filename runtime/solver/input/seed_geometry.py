from pathlib import Path
import numpy as np
import trimesh
def parameters(radius=2/30):
    h=2/255;construction=8*np.finfo(np.float32).eps*np.sqrt(12.);query_placement=.15/30000
    gamma=construction+query_placement
    return dict(radius=radius,h=h,construction_roundoff=construction,query_placement_bound=query_placement,gamma_D=gamma,
                threshold_squared=(radius+gamma)**2+3*h*h/4,squared_grid_compensation=3*h*h/4)
def canonical_mesh(vertices,faces):
    vertices=np.asarray(vertices,np.float32).astype(np.float64);faces=np.asarray(faces,np.int64)
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    if mesh.volume<0:mesh=trimesh.Trimesh(vertices,faces[:,::-1],process=False)
    return mesh
def save_mesh(mesh,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    from mesh_io import export_mesh64
    export_mesh64(mesh,out/'dilated_mesh.ply')
    with (out/'dilated_mesh.off').open('w') as stream:
        stream.write('OFF\n%d %d 0\n'%(len(mesh.vertices),len(mesh.faces)))
        np.savetxt(stream,np.asarray(mesh.vertices),fmt='%.17g')
        np.savetxt(stream,np.c_[np.full(len(mesh.faces),3),mesh.faces],fmt='%d')
    for suffix in ['off','ply']:
        loaded=trimesh.load(out/('dilated_mesh.'+suffix),process=False,force='mesh')
        if not np.array_equal(loaded.vertices,mesh.vertices) or not np.array_equal(loaded.faces,mesh.faces):raise RuntimeError('OFF/PLY canonical geometry mismatch')

