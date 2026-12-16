"""Extract a closed field proxy on a lattice ending exactly at the fixture plane."""
import numpy as np
import trimesh
from skimage.measure import marching_cubes


def extract_above(values, top, force_tetra=False):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (256,)*3 or not np.isfinite(values).all() or not -1 < top < 1:
        raise ValueError("Expected a finite uniform256 field and an interior fixture plane")
    axis = np.linspace(-1., 1., 256)
    upper = np.searchsorted(axis, top, side="right")
    t = (top-axis[upper-1])/(axis[upper]-axis[upper-1])
    layer = (1-t)*values[:,:,upper-1] + t*values[:,:,upper]
    ghost = np.maximum(np.abs(layer), np.finfo(np.float32).tiny)
    cropped = np.concatenate((ghost[:,:,None], layer[:,:,None], values[:,:,upper:]), axis=2)
    vertices, faces, _, _ = marching_cubes(cropped, 0., method="lewiner",
                                             gradient_direction="ascent", allow_degenerate=False)
    vertices = vertices.astype(float)
    vertices[:,:2] = -1 + vertices[:,:2]*(2/255)
    vertices[:,2] = np.interp(vertices[:,2], np.arange(cropped.shape[2]), np.r_[top,top,axis[upper:]])
    mesh = trimesh.Trimesh(vertices,faces,process=False)
    if mesh.volume < 0:
        mesh.invert()
    if force_tetra or not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0 or np.any(mesh.area_faces==0):
        mesh=tetra_proxy(cropped,np.r_[top,top,axis[upper:]])
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0 or np.any(mesh.area_faces==0):
            raise RuntimeError("Invalid field-clipped workpiece after float64 extraction")
    return mesh


def tetra_proxy(field, levels):
    """Fallback for grid edges collapsed by float32 marching-cubes coordinates."""
    import itertools
    shape=np.array(field.shape)
    a,b,c=shape-1
    low=np.ones((a,b,c),bool); high=np.zeros_like(low)
    for x,y,z in itertools.product((0,1),repeat=3):
        neg=field[x:x+a,y:y+b,z:z+c]<0
        low &= neg
        high |= neg
    cells=np.argwhere(high & ~low)
    xyz=[];faces=[];offset=0;keys=[]
    for perm in itertools.permutations(range(3)):
        path=np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[list(perm)],axis=0)))
        nodes=cells[:,None,:]+path
        ids=np.ravel_multi_index(tuple(nodes.transpose(2,0,1)),shape)
        vals=field.ravel()[ids].astype(float)
        codes=(vals<0)@np.array([1,2,4,8])
        for code in range(1,15):
            use=codes==code
            if not use.any():continue
            ins=[k for k in range(4) if code&(1<<k)];outs=[k for k in range(4) if k not in ins]
            pairs=list(itertools.product(ins,outs))
            if len(pairs)==4:pairs=[pairs[k] for k in (0,1,3,2)]
            local=[];edges=[]
            for left,right in pairs:
                l=ids[use,left];r=ids[use,right];v=vals[use,left];w=vals[use,right]
                point=nodes[use,left]+(v/(v-w))[:,None]*(path[right]-path[left])
                local.append(point); l=np.where(w==0,r,l)
                edges.append(np.minimum(l,r)*np.int64(field.size)+np.maximum(l,r))
            points=np.stack(local,axis=1);k=len(pairs)
            ix=np.arange(points.shape[0]*k).reshape(-1,k)+offset
            for tri in ([[0,1,2],[0,2,3]] if k==4 else [[0,1,2]]):
                u,v,w=points[:,tri].transpose(1,0,2)
                reverse=np.cross(v-u,w-u)@(path[outs[0]]-path[ins[0]])<0
                face=ix[:,tri].copy();face[reverse]=face[reverse,::-1];faces.append(face)
            xyz.append(points.reshape(-1,3));keys.append(np.stack(edges,axis=1).ravel());offset+=ix.size
    _,first,inverse=np.unique(np.concatenate(keys),return_index=True,return_inverse=True)
    vertices=np.concatenate(xyz)[first]; vertices[:,:2]=vertices[:,:2]*(2/255)-1
    vertices[:,2]=np.interp(vertices[:,2],np.arange(len(levels)),levels)
    faces=inverse[np.concatenate(faces)]
    # Flattening the virtual cap layer can also identify coincident cap vertices.
    vertices,idx=np.unique(vertices,axis=0,return_inverse=True);faces=idx[faces]
    faces=faces[(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,0]!=faces[:,2])]
    return trimesh.Trimesh(vertices,faces,process=False)
