"""Orthographic model footprint on an independent processing plane."""
import json
import os
from pathlib import Path
import numpy as np
import trimesh
from numba import njit
CASE=Path(__file__).resolve().parent
ROOT=CASE.parents[1]
OUT=Path(os.environ['FOGAS_BASE_FILE']).parent
INFO=json.loads((OUT/'base.json').read_text())
LO,HI=np.asarray(INFO['bounds'])
TOP=INFO['top_z'];N=INFO['shadow_resolution'];DX=(HI[:2]-LO[:2])/N;H=2/255;PLANE_TOL=H*1.e-4
@njit(cache=True)
def projection(triangles, low, pitch, size, top, tolerance):
    shadow=np.zeros((size,size),np.bool_)
    exposed=np.zeros((size,size),np.bool_)
    for triangle in triangles:
        a=triangle[0];u=triangle[1]-a;v=triangle[2]-a
        det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1.e-18:continue
        is_top=max(abs(triangle[0,2]-top),abs(triangle[1,2]-top),abs(triangle[2,2]-top))<=tolerance
        if not is_top and max(triangle[0,2],triangle[1,2],triangle[2,2])<=top+tolerance:continue
        start=np.maximum(0,np.floor((np.minimum(np.minimum(triangle[0,:2],triangle[1,:2]),triangle[2,:2])-low)/pitch-.5).astype(np.int64))
        end=np.minimum(size,np.ceil((np.maximum(np.maximum(triangle[0,:2],triangle[1,:2]),triangle[2,:2])-low)/pitch+.5).astype(np.int64))
        for i in range(start[0],end[0]):
            x=low[0]+(i+.5)*pitch[0]-a[0]
            for j in range(start[1],end[1]):
                y=low[1]+(j+.5)*pitch[1]-a[1]
                b=(x*v[1]-y*v[0])/det
                c=(u[0]*y-u[1]*x)/det
                if b>=-1.e-10 and c>=-1.e-10 and b+c<=1+1.e-10:
                    if is_top:exposed[i,j]=True
                    elif a[2]+b*u[2]+c*v[2]>top+tolerance:shadow[i,j]=True
    return shadow,exposed


def shadow_domain(mesh):
    shadow,exposed=projection(np.ascontiguousarray(mesh.triangles),LO[:2],DX,N,TOP,PLANE_TOL)
    return shadow&~exposed,shadow,exposed


def contains(mask,xy):
    index=np.floor((xy-LO[:2])/DX).astype(int)
    valid=np.all((index>=0)&(index<N),axis=1)
    out=np.zeros(len(index),bool)
    out[valid]=mask[tuple(index[valid].T)]
    return out


def sample_surface(v,faces,area,count,rng):
    owners=rng.choice(len(faces),count,p=area/area.sum())
    t=rng.random((count,2));t[:,0]=np.sqrt(t[:,0])
    weights=np.c_[1-t[:,0],t[:,0]*(1-t[:,1]),t[:,0]*t[:,1]]
    return np.einsum('ij,ijk->ik',weights,v[faces[owners]]),owners

