"""Compatible observation interface, isolated from the existing growth experiment.

Current C256 Voronoi contacts and current D centres are regenerated each call.
Only the collision consumer changes. No previous-round contact list is used.
"""
import bootstrap
from pathlib import Path
import time,json
import numpy as np
from mesh_observe import extract_C,candidate_order,sample_mesh,_publish
from solid_backend import HybridScene
from benchmark import search

DEFAULT_COLLISION_BATCH_SIZE=16384


def observe(state,oracle,folder,*,seed=0,count=80000,progress=None,persist=False,
            batch_size=DEFAULT_COLLISION_BATCH_SIZE,compact=True,collect_witnesses=None,plate=False):
    started=time.perf_counter();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if oracle.cache.values.shape!=(256,256,256):raise ValueError('uniform256 cache required')
    phi=(oracle.cache.values+state.Rclose).astype(np.float32)
    if oracle.floor_z is not None:
        z=-1+np.arange(256)*(2/255)
        phi=np.maximum(phi,np.asarray(oracle.floor_z-z,np.float32)[None,None,:])
    mesh=extract_C(phi);extraction=time.perf_counter()-started
    tick=time.perf_counter()
    p,faces,sampling=sample_mesh(mesh,count,0,oracle.floor_z+.001,radius=state.Rclose)
    mapped=state._query(p);q=mapped['closest_point'].copy();distance=np.linalg.norm(q-p,axis=1)
    valid=mapped['inside']&np.isfinite(distance)&(distance>1e-14)
    normals=np.zeros_like(p);normals[valid]=(q[valid]-p[valid])/distance[valid,None]
    if plate:
        plane_contact=np.arange(count)>=sampling['model_count']
        q[plane_contact]=p[plane_contact]+[0.,0.,state.Rclose]
        normals[plane_contact]=[0.,0.,1.]
        valid[plane_contact]=True
    sampling_seconds=time.perf_counter()-tick
    scene=HybridScene(mesh.vertices,mesh.faces);meta=scene.solid.metadata
    if not np.isclose(meta['radius_model'],state.Rclose,rtol=0,atol=1e-14):raise ValueError('tool/closing radius mismatch')
    tick=time.perf_counter();order=candidate_order(p,q,scene.axes);ordering=time.perf_counter()-tick
    ids=np.flatnonzero(valid)
    try:
        result=search(scene,p[ids],q[ids],order[ids],collect=False,block=8)
        best=np.full(len(p),-1,np.int32);best[ids]=result['best']
        unknown=~valid;unknown[ids]|=result['unknown'];tested=np.zeros(len(p),np.int32);tested[ids]=result['tested']
        bad=best<0
        obs=dict(points=p,normals=normals,witnesses=q,mesh_face_ids=faces,mesh_normals=np.asarray(mesh.face_normals)[faces],
                 patch_types=np.zeros(count,np.int8),feature_ids=faces,unreachable_mask=bad,confirmed_unreachable_mask=bad&~unknown,
                 uncertain_mask=bad&unknown,no_eligible_mask=np.zeros(count,bool),best_direction=best,tested_directions=tested,
                 primary_query_count=np.asarray(count),regional_query_count=np.asarray(0),auxiliary_query_count=np.asarray(0),history_query_count=np.asarray(0))
        report=dict(query_count=count,unreachable=int(bad.sum()),confirmed_unreachable=int((bad&~unknown).sum()),uncertain=int((bad&unknown).sum()),
                    no_eligible_axis=0,head_valid_by_erosion_construction=int(valid.sum()),ball_head_traversals=0,
                    physical_tolerance_um=0.,shaft_holder_physical_tolerance_um=0.,fixed_direction_count=401,normal_hard_veto=False,
                    tool_length_mm=meta['tool_length_mm'],tool=meta,sampling=sampling,sampling_seconds=sampling_seconds,
                    mesh_extraction_seconds=extraction,direction_ordering_seconds=ordering,build_seconds=scene.build_seconds,
                    optix_build_seconds=scene.optix.build_seconds,solid_build_seconds=scene.solid.build_seconds,
                    collision_seconds=result['seconds'],collision_with_build_seconds=scene.build_seconds+result['seconds'],
                    history=result['history'],full_volume_checks=scene.full_queries,ray_passes_rejected_by_solid=scene.ray_pass_full_fail,
                    geometry='Current C256 closed triangle proxy; original continuous C closing unchanged',
                    scope='80000 fresh current contacts,401 upper axes,complete shaft/holder withdrawal volume; ball not traversed',
                    total_seconds=time.perf_counter()-started)
        # Publish exactly the mesh used by the complete detector.
        number=int(folder.parent.name.rsplit('_',1)[-1])
        _publish(mesh,obs,report,number)
        report['publish_seconds']=time.perf_counter()-started-report['total_seconds']
        report['total_seconds']=time.perf_counter()-started
        if persist:
            np.savez_compressed(folder/'observation.npz',**obs);mesh.export(folder/'C_proxy.ply')
        report['persist_seconds']=time.perf_counter()-started-report['total_seconds']
        if persist:(folder/'observation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
        if progress:progress(dict(stage='complete_solid_collision',unreachable=report['unreachable'],seconds=report['total_seconds']))
        return obs,report
    finally:scene.close()
