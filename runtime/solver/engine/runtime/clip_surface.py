"""Preserved open-surface clipping; no cap changes the collision mesh."""
import numpy as np

def clip_above(vertices,faces,cut):
 v=np.asarray(vertices,float);f=np.asarray(faces,np.int64);xyz=v[f];inside=xyz[:,:,2]>cut;count=inside.sum(axis=1)
 pieces=[xyz[count==3]];owners=[np.flatnonzero(count==3)]
 for k in range(3):
  ids=np.flatnonzero((count==1)&inside[:,k])
  if len(ids):
   a=xyz[ids,k];b=xyz[ids,(k+1)%3];c=xyz[ids,(k+2)%3]
   ab=a+(b-a)*((cut-a[:,2])/(b[:,2]-a[:,2]))[:,None]
   ac=a+(c-a)*((cut-a[:,2])/(c[:,2]-a[:,2]))[:,None]
   pieces.append(np.stack([a,ab,ac],axis=1));owners.append(ids)
  ids=np.flatnonzero((count==2)&~inside[:,k])
  if len(ids):
   a=xyz[ids,k];b=xyz[ids,(k+1)%3];c=xyz[ids,(k+2)%3]
   ab=a+(b-a)*((cut-a[:,2])/(b[:,2]-a[:,2]))[:,None]
   ac=a+(c-a)*((cut-a[:,2])/(c[:,2]-a[:,2]))[:,None]
   pieces.extend([np.stack([ab,b,c],axis=1),np.stack([ab,c,ac],axis=1)]);owners.extend([ids,ids])
 t=np.concatenate(pieces);source=np.concatenate(owners);area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;good=area>1e-16;t=t[good];source=source[good]
 return t.reshape(-1,3),np.arange(len(t)*3).reshape(-1,3),source
