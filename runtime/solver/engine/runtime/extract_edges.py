"""Uniform fixed-six-tetrahedra extraction with shared float64 edge roots."""
import numpy as np
import trimesh
TETS=np.array([[0,4,6,7],[0,5,4,7],[0,6,2,7],[0,2,3,7],[0,1,5,7],[0,3,1,7]])
BITS=np.array([[x,y,z] for x in [0,1] for y in [0,1] for z in [0,1]])
EDGES=np.array([[0,1],[1,2],[2,0],[0,3],[1,3],[2,3]])
TABLE=[[],[0,3,2],[0,1,4],[1,4,2,2,4,3],[1,2,5],[0,3,5,0,5,1],[0,2,5,0,5,4],[5,4,3],
       [3,4,5],[4,5,0,5,2,0],[1,5,0,5,3,0],[5,2,1],[3,4,2,2,4,1],[4,1,0],[2,3,0],[]]

def extract_with_edges(values,*,spacing,minimum=-1.,level=0.):
 a=np.asarray(values);N=a.shape[0]
 if a.shape!=(N,)*3 or N**3>=2**32:raise ValueError('uniform cubic uint32-node grid required')
 negative=a<level;active=np.zeros((N-1,)*3,bool);base=negative[:-1,:-1,:-1]
 for x,y,z in BITS:active|=negative[x:x+N-1,y:y+N-1,z:z+N-1]!=base
 cells=np.argwhere(active);del negative,active
 node_ids=((cells[:,None,0]+BITS[None,:,0])*N+(cells[:,None,1]+BITS[None,:,1]))*N+cells[:,None,2]+BITS[None,:,2]
 tetra=node_ids[:,TETS].reshape(-1,4);sv=a.ravel()[tetra];cases=np.sum((sv<level)*(1<<np.arange(4)),axis=1)
 pieces=[]
 for case in range(1,15):
  rows=tetra[cases==case]
  if not len(rows):continue
  edge_indices=EDGES[np.asarray(TABLE[case])]
  pair=rows[:,edge_indices].reshape(-1,2).astype(np.uint64);lo=pair.min(1);hi=pair.max(1)
  pieces.append((lo<<np.uint64(32))|hi)
 codes=np.concatenate(pieces);unique,inverse=np.unique(codes,return_inverse=True)
 lo=(unique>>np.uint64(32)).astype(np.int64);hi=(unique&np.uint64(0xffffffff)).astype(np.int64)
 def world(ids):return minimum+np.c_[ids//(N*N),(ids//N)%N,ids%N]*spacing
 v0,v1=world(lo),world(hi);s0=a.ravel()[lo].astype(float);s1=a.ravel()[hi].astype(float)
 t=(level-s0)/(s1-s0)
 if not np.all((t>=0)&(t<=1)):raise RuntimeError('invalid tetrahedron edge crossing')
 vertices=v0+t[:,None]*(v1-v0);faces=inverse.reshape(-1,3)
 mesh=trimesh.Trimesh(vertices,faces,process=False)
 if mesh.volume<0:mesh.invert()
 return mesh,lo,hi
