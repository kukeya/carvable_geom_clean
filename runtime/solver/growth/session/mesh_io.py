"""Binary PLY with explicit float64 positions; no authority-losing export cast."""
from pathlib import Path
import numpy as np

def export_mesh64(mesh,path):
    vertices=np.ascontiguousarray(mesh.vertices,dtype='<f8')
    faces=np.asarray(mesh.faces)
    if faces.ndim!=2 or faces.shape[1]!=3 or faces.max()>np.iinfo(np.int32).max:raise ValueError('Expected int32 triangular faces')
    records=np.empty(len(faces),dtype=[('count','u1'),('indices','<i4',(3,))]);records['count']=3;records['indices']=faces
    header=('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty double x\nproperty double y\nproperty double z\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n'%(len(vertices),len(faces))).encode('ascii')
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:f.write(header);f.write(vertices.tobytes());f.write(records.tobytes())
    tmp.replace(path)
