"""Drive the real model surface from independent plane contacts, with an exact planar export boundary."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import trimesh

from plane_geometry import CASE,ROOT,OUT,INFO,TOP,LO,HI,N,DX,H,PLANE_TOL,contains,shadow_domain

LAST={}


def _audit_clip(mesh, audit):
    info = audit(mesh.vertices, mesh.faces)
    if info['self_intersection'] or not all(info[k] for k in ('closed','outward','valid_polygon_mesh')):
        raise RuntimeError(f"Invalid processing-plane clip: {info}")


def sample(mesh,count,seed,min_z,*,radius=1/30,**kwargs):
    import igl
    import sampler_fast
    from clip_surface import clip_above
    tick=time.perf_counter()
    mask,projected,footprint=shadow_domain(mesh)
    plane_area=float(mask.sum()*np.prod(DX))
    v,f,_=clip_above(mesh.vertices,mesh.faces,TOP+PLANE_TOL)
    model_area=trimesh.triangles.area(v[f]).sum()
    plane_count=int(np.floor(count*plane_area/(model_area+plane_area)+.5))
    body_count=count-plane_count
    points,faces,report=sampler_fast.sample_mesh(mesh,body_count,seed,TOP+PLANE_TOL,radius=radius,**kwargs)
    cells=np.column_stack(np.nonzero(mask))
    rng=np.random.default_rng(seed+17)
    base=[];base_faces=[];left=plane_count
    while left:
        choice=cells[rng.integers(0,len(cells),max(256,left*2))]
        xy=LO[:2]+(choice+rng.random(choice.shape))*DX
        p=np.c_[xy,np.full(len(xy),TOP)]
        distance,face,_=igl.point_mesh_squared_distance(np.ascontiguousarray(p),mesh.vertices,mesh.faces)
        # Reject points inside the current footprint, including pixel-boundary discrepancies.
        keep=np.flatnonzero(distance>PLANE_TOL**2)[:left]
        base.append(p[keep]);base_faces.append(face[keep]);left-=len(keep)
    if plane_count:
        points=np.vstack((points,np.concatenate(base)))
        faces=np.r_[faces,np.concatenate(base_faces)]
    LAST.update(mesh=mesh,model_count=body_count,base_count=plane_count,mask=mask,shadow=projected,occupied=footprint)
    report.update(count=count,model_count=body_count,base_count=plane_count,
                  model_area_mm2=model_area/INFO['scale']**2,base_shadow_area_mm2=plane_area/INFO['scale']**2,
                  seconds=time.perf_counter()-tick,
                  domain='Independent projected plane contacts plus model above plane; no slab in level set or collision.')
    return points,faces,report


def install(original,report):
    import igl
    import complete_observe
    import mesh_observe
    import probe_initial
    from batched_query import batched_scene
    from plane_extract import extract_above
    from native_geometry import audit_mesh
    def extract(phi):
        mesh = extract_above(phi, TOP)
        try:
            _audit_clip(mesh, audit_mesh)
        except RuntimeError as failure:
            if "Invalid processing-plane clip" not in str(failure):raise
            mesh=extract_above(phi,TOP,force_tetra=True)
            _audit_clip(mesh,audit_mesh)
        return mesh
    complete_observe.extract_C=extract
    mesh_observe.extract_C=extract
    complete_observe.sample_mesh=sample
    base_scene=complete_observe.HybridScene
    class Scene(base_scene):
        def __init__(self,vertices,faces):
            from clip_surface import clip_above
            v,f,_=clip_above(vertices,faces,TOP+PLANE_TOL)
            super().__init__(v,f)
    complete_observe.HybridScene=batched_scene(Scene,2048)
    from functools import partial
    detector=partial(complete_observe.observe,plate=True)

    def observe(*args,**kwargs):
        obs,info=detector(*args,**kwargs)
        mask=np.arange(len(obs['points']))>=info['sampling']['model_count']
        obs['base_shadow_mask']=mask
        obs['patch_types'][mask]=1
        selected=np.flatnonzero(mask)
        if len(selected):
            v,f,_=__import__('clip_surface').clip_above(LAST['mesh'].vertices,LAST['mesh'].faces,TOP+PLANE_TOL)
            sq,_,_=igl.point_mesh_squared_distance(np.ascontiguousarray(obs['witnesses'][selected]),v,f)
            blocked=selected[sq<(args[0].Rclose-max(64*args[1].guard,1.e-10))**2]
            obs['unreachable_mask'][blocked]=True
            obs['confirmed_unreachable_mask'][blocked]=True
            obs['best_direction'][blocked]=-1
        # Transfer the contact demand to the actual model boundary for the original Gaussian operator.
        # The plane contacts remain the observed samples, with their own poses and statuses.
        seeds=obs['points'].copy()
        if len(selected):
            _,_,seeds[selected]=igl.point_mesh_squared_distance(np.ascontiguousarray(obs['points'][selected]),
                                                               LAST['mesh'].vertices,LAST['mesh'].faces)
        obs['growth_source_points']=seeds
        info.update(unreachable=int(obs['unreachable_mask'].sum()),confirmed_unreachable=int(obs['confirmed_unreachable_mask'].sum()),
                    model_bad=int((obs['unreachable_mask']&~mask).sum()),base_bad=int((obs['unreachable_mask']&mask).sum()),
                    model_count=int((~mask).sum()),base_count=int(mask.sum()),
                    geometry='Current model exactly clipped at the independent plane; fixture is display-only.')
        n=int(Path(args[2]).parent.name.rsplit('_',1)[-1])
        d=OUT/'shadows';d.mkdir(exist_ok=True)
        binary=d/f'round_{n:06d}.bin'
        LAST['mask'].astype('u1').tofile(binary)
        (d/f'round_{n:06d}.json').write_text(json.dumps(dict(size=N,file=binary.name,bounds=np.stack((LO[:2],HI[:2])).tolist(),z=TOP)))
        np.savez_compressed(d/f'round_{n:06d}.npz',mask=LAST['mask'],shadow=LAST['shadow'],exposed=~LAST['occupied'],
                            bounds=np.stack((LO[:2],HI[:2])),z=TOP)
        return obs,info
    original.observe=observe
    probe_initial.observe=observe

    # A query below the plane may refer to a model patch that is still above it.
    # Locate its source on the same incoming raw zero field, then use the original kernel constructor.
    build=original.build_kernels
    def kernels(state,cache,requests,*args,**kwargs):
        request=np.asarray(requests).copy()
        plane=abs(request[:,2]-TOP)<1.e-9
        if plane.any():
            _,_,foot=igl.point_mesh_squared_distance(np.ascontiguousarray(request[plane]),LAST['mesh'].vertices,LAST['mesh'].faces)
            request[plane]=foot
        return build(state,cache,request,*args,**kwargs)
    original.build_kernels=kernels
    from region_control import EulerianMemory
    current=EulerianMemory.refresh
    refresh=current.__globals__.get('old_refresh',current)
    def refresh_sources(memory,state,graph,observation,*args,**kwargs):
        prepared=dict(observation)
        p=observation['points'].copy()
        plane=abs(p[:,2]-TOP)<1.e-9
        if plane.any():
            _,faces,foot=igl.point_mesh_squared_distance(np.ascontiguousarray(p[plane]),LAST['mesh'].vertices,LAST['mesh'].faces)
            p[plane]=foot
            normals=observation['normals'].copy()
            normals[plane]=LAST['mesh'].face_normals[faces]
            prepared['normals']=normals
        prepared['points']=p
        return refresh(memory,state,graph,prepared,*args,**kwargs)
    # growth.py captured memory.refresh before install(), so patch its closure's original reference.
    # Its global namespace contains old_refresh, which is the intended integration point.
    if 'old_refresh' in current.__globals__:
        current.__globals__['old_refresh']=refresh_sources
    else:
        EulerianMemory.refresh=refresh_sources
