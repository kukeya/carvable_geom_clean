"""One render-only isosurface and the complete, independently selectable Set B ledger."""
import base64
import json
from pathlib import Path
import numpy as np
from skimage.measure import marching_cubes
from . import ROOT


def mesh(field,case):
    # Voxel size for the display proxy only. Tile interiors separated from
    # the unchanged D0 interface use its certified 1-Lipschitz sign.
    pitch=max(.1,np.ptp(case.V,axis=0).max()/192)
    origin=np.floor(case.V.min(0)/pitch)*pitch-2*pitch
    high=case.V.max(0)+2*pitch
    if len(field.keys):
        origin=np.minimum(origin,field.keys.min(0)*16*field.h-2*pitch)
        high=np.maximum(high,(field.keys.max(0)+1)*16*field.h+2*pitch)
    origin[2]=field.z_min-1.5*pitch
    tile=8
    dims=np.ceil((high-origin)/(tile*pitch)).astype(int)+1
    ij=np.indices(dims).reshape(3,-1).T
    centers=origin+(ij*tile+(tile-1)*.5)*pitch
    d=field.base_distance(centers)+field.radius
    active=np.abs(d)<=pitch*(tile+1)*np.sqrt(3)/2
    if len(field.keys):
        from scipy.spatial import cKDTree
        dist=cKDTree((field.keys+.5)*16*field.h).query(centers,p=np.inf)[0]
        active |= dist<=8*field.h+tile*pitch/2+pitch
    grid=np.repeat(np.repeat(np.repeat(d.reshape(dims).astype('f'),tile,axis=0),tile,axis=1),tile,axis=2)
    offs=np.indices((tile,)*3).reshape(3,-1).T
    todo=ij[active]
    for start in range(0,len(todo),96):
        ids=(tile*todo[start:start+96,None]+offs).reshape(-1,3)
        grid[tuple(ids.T)]=field.distance(origin+ids*pitch)+field.radius
    np.maximum(grid,(field.z_min-origin[2]-np.arange(grid.shape[2])*pitch)[None,None,:],out=grid)
    v,f,_,_=marching_cubes(grid,0,spacing=(pitch,)*3,allow_degenerate=False)
    v=np.ascontiguousarray(v+origin,dtype='<f4');f=np.ascontiguousarray(f,dtype='<u4')
    p=v.astype(float)
    delta=field.base_distance(p)+field.radius-field.workpiece(p)
    changed=((delta>.001)&(p[:,2]>field.z_min+1e-5)).astype('u1')
    return v,f,changed,pitch


def export(folder,case,field,verdict):
    data=verdict.pop('samples')
    p,q,axis=data['p'],data['q'],data['axis']
    rows=data['baseline_row'];ok=axis>=0
    u=np.full_like(q,np.nan);u[ok]=case.axes[axis[ok]]
    kind=np.where(rows<0,2,np.where(np.isin(rows,data['registered_rows']),1,0)).astype('u1')
    frozen=int(np.sum(rows>=0));witness=np.full_like(q,np.nan);bad_axis=u.copy()
    reasons={};evidence=[]
    for r in verdict['witnesses']:
        if r['suite']=='B':idx=frozen+r['site']
        elif 'baseline_row' in r:
            matches=np.flatnonzero(rows==r['baseline_row'])
            if not len(matches):continue
            idx=int(matches[0])
        elif r['suite']=='B_frozen_U0':idx=np.flatnonzero(np.isin(rows,np.flatnonzero(case.u0_mask)))[r['site']]
        else:continue
        if ok[idx]:continue
        evidence.append(dict(sample_index=int(idx),**r))
        hits=[a for a in r['axis_witnesses'] if a.get('witness_mm') is not None]
        if hits:
            a=min(hits,key=lambda a:a['penetration_um'])
            witness[idx]=a['witness_mm']
            if a['axis_index']>=0:bad_axis[idx]=case.axes[a['axis_index']]
        reasons[int(idx)]=r['category']
    assert len(reasons)==int((~ok).sum())
    np.savez(folder/'final_setB_samples.npz',p=p,q=q,u=u,axis_index=axis,baseline_row=rows,
             category=np.array(['retained_A0','re_registered_A0','new_surface_samples'])[kind],
             passed=ok,witness=witness,witness_axis=bad_axis,failure_category=np.array([reasons.get(i,'') for i in range(len(p))]))
    field.save(folder/'final_field.npz')
    v,f,changed,pitch=mesh(field,case)
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar modified\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n'
    with (folder/'final_visual_mesh.ply').open('wb') as stream:
        stream.write(header.encode())
        verts=np.empty(len(v),dtype=[('xyz','<f4',(3,)),('modified','u1')]);verts['xyz']=v;verts['modified']=changed;verts.tofile(stream)
        faces=np.empty(len(f),dtype=[('n','u1'),('ids','<i4',(3,))]);faces['n']=3;faces['ids']=f;faces.tofile(stream)
    encode=lambda a:base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    payload=dict(visual_pitch_mm=pitch,v=encode(v),f=encode(f),changed=encode(changed),p=encode(p.astype('<f4')),q=encode(q.astype('<f4')),u=encode(bad_axis.astype('<f4')),w=encode(witness.astype('<f4')),kind=encode(np.where(ok,kind,3).astype('u1')),reason=reasons,seeds=encode(case.p[case.u0_mask].astype('<f4')))
    view=folder/'view3d';view.mkdir(exist_ok=True)
    from cg_native import ASSETS
    assets=ASSETS/'viewer'
    lib='data:text/javascript;base64,'+encode(np.frombuffer((assets/'three.module.js').read_bytes(),dtype='u1'))
    orbit=(assets/'OrbitControls.js').read_text().replace('./three.module.js','three')
    html=(assets/'viewer.html').read_text().replace('LIBRARY_URL',lib).replace('ORBIT_URL','data:text/javascript;base64,'+base64.b64encode(orbit.encode()).decode()).replace('MODEL_DATA',json.dumps(payload,separators=(',',':')))
    (view/'index.html').write_text(html)
    return dict(mesh_vertices=len(v),mesh_faces=len(f),mesh_modified_vertices=int(changed.sum()),visual_pitch_mm=pitch,sample_count=len(p),witnesses=evidence)
