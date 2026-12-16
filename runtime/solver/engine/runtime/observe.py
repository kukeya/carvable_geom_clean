"""Fresh80000, fixed401, no normal-axis veto, real tool-solid checks."""
import time,json,numbers
from pathlib import Path
import numpy as np
from continuous_surface_sampler import FeatureSurfaceSampler
from ray_backend import GPURayOracle
from physical_parameters import settings

def contact_overlap(points,centres,axes,radius=None,length=None,scale=None):
    if radius is None or length is None or scale is None:
        tool=settings()['tool']
        radius=tool['shaft_radius'] if radius is None else radius
        length=tool['tool_length'] if length is None else length
        scale=tool['scale'] if scale is None else scale
    d=axes/np.linalg.norm(axes,axis=1)[:,None];v=points-centres
    s=np.einsum('ij,ij->i',v,d);radial=np.linalg.norm(v-s[:,None]*d,axis=1)
    guard=512*np.finfo(float).eps*max(1.,length,float(np.abs(points).max()),float(np.abs(centres).max()))
    depth=np.minimum(np.minimum(s,length-s),radius-radial)-guard
    return depth>0,np.maximum(depth,0)*1000/scale

def candidate_order(points,centres,axes):
    # A geometric priority only; every one of the401 axes stays eligible.
    return np.argsort(-((centres-points)@axes.T),axis=1)

DEFAULT_COLLISION_BATCH_SIZE = 16384

def observe(state,oracle,folder,*,seed,count=80000,progress=None,persist=False,collect_witnesses=None,
            batch_size=DEFAULT_COLLISION_BATCH_SIZE,compact=True):
    """Return current observations in memory, with optional diagnostic archives.

    Ordinary rounds write only observation.json. Explicit persist=True retains
    the original full observation and direction-witness exports for audits.
    Compact batches keep per-ray evidence on the GPU and return identical
    direction decisions. Explicit witness collection uses the full evidence
    interface. A whole-observation placement guard is shared by every batch.
    """
    if isinstance(batch_size,bool) or not isinstance(batch_size,numbers.Integral) or batch_size<=0:
        raise ValueError('positive integer collision batch_size required')
    batch_size=int(batch_size)
    compact_output=bool(compact) and not (bool(persist) if collect_witnesses is None else bool(collect_witnesses))
    collect_witnesses=bool(persist) if collect_witnesses is None else bool(collect_witnesses)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    sampler=FeatureSurfaceSampler(state);s=sampler.sample(count,seed=seed,min_z=oracle.floor_z+.001)
    p,n,q=s['points'],s['normals'],s['witnesses']
    residual=float(np.max(np.abs(np.linalg.norm(q-p,axis=1)-state.Rclose)))
    if residual>sampler.witness_tolerance:raise RuntimeError('sphere construction identity failed')
    sampling_seconds=time.perf_counter()-start
    gpu=GPURayOracle(oracle,nodal_sd=oracle.cache.values,nodal_guard=oracle.cache.node_error_bound,max_steps=4096,leap_iterations=20,corner_cones=True)
    placement_guard=gpu.placement_guard_for_centres(q)
    order=candidate_order(p,q,gpu.axes)
    best=np.full(count,-1,np.int32);tested=np.zeros(count,np.int32);uncertain_seen=np.zeros(count,bool)
    witness=[] if collect_witnesses else None;solid_witness=[] if collect_witnesses else None;rows=[];total_rays=0;queries=0;solid_count=0;solid_seconds=0.;gpu_seconds=0.;penetrating_directions=0
    collision_start=time.perf_counter()
    for rank in range(401):
        ids=np.flatnonzero(best<0)
        for begin in range(0,len(ids),batch_size):
            chosen=ids[begin:begin+batch_size];axis=order[chosen,rank];tested[chosen]+=1
            t=time.perf_counter();inside,depth=contact_overlap(p[chosen],q[chosen],gpu.axes[axis],radius=gpu.template_metadata['shaft_radius_model'],length=gpu.template_metadata['tool_length_model'],scale=gpu.template_metadata['scale']);solid_seconds+=time.perf_counter()-t
            solid_count+=int(inside.sum())
            if collect_witnesses:
                for local in np.flatnonzero(inside):solid_witness.append((int(chosen[local]),int(axis[local]),float(depth[local])))
            active=chosen[~inside];active_axis=axis[~inside]
            if not len(active):continue
            certify=gpu.certify_native_compact if compact_output else gpu.certify_native_batch
            v=certify(q[active],active_axis,epsilon_um=0.,placement_guard=placement_guard)
            gpu_seconds+=v['seconds'];best[active[v['direction_clear']]]=active_axis[v['direction_clear']]
            uncertain_seen[active]|=v['direction_unknown'];total_rays+=int(v['rays']) if 'rays' in v else len(v['status']);queries+=v['queries']
            penetrating_directions+=int(v['direction_penetrating'].sum())
            if collect_witnesses:
                for local in np.flatnonzero(v['direction_penetrating']):
                    ray=local*303+np.flatnonzero(v['penetrating'].reshape(-1,303)[local])[0]
                    witness.append((int(active[local]),int(active_axis[local]),*v['witness_point'][ray],float(v['witness_penetration_lower_um'][ray])))
        if rank<3 or rank%20==0 or rank==400:
            row=dict(rank=rank,passed=int((best>=0).sum()),remaining=int((best<0).sum()),tested_directions=int(tested.sum()),
                     physical_contact_overlap_rejections=solid_count,seconds=time.perf_counter()-collision_start);rows.append(row)
            if progress:progress(row)
        if not (best<0).any():break
    bad=best<0;unknown=bad&(uncertain_seen|(tested<401));confirmed=bad&~unknown
    obs=dict(points=p,normals=n,witnesses=q,patch_types=s['patch_types'],feature_ids=s['feature_ids'],unreachable_mask=bad,
             confirmed_unreachable_mask=confirmed,uncertain_mask=unknown,no_eligible_mask=np.zeros(count,bool),best_direction=best,tested_directions=tested,
             primary_query_count=np.asarray(count),regional_query_count=np.asarray(0),auxiliary_query_count=np.asarray(0),history_query_count=np.asarray(0))
    if persist:
        np.savez_compressed(folder/'surface_observation.npz',**obs)
        if collect_witnesses:
            np.savez_compressed(folder/'direction_witnesses.npz',witnesses=np.asarray(witness),contact_solid_overlaps=np.asarray(solid_witness))
    report=dict(query_count=count,unreachable=int(bad.sum()),confirmed_unreachable=int(confirmed.sum()),uncertain=int(unknown.sum()),
                no_eligible_axis=0,head_valid_by_erosion_construction=count,head_touch_identity_residual_um=residual*30000,
                shaft_holder_physical_tolerance_um=0.,physical_tolerance_um=0.,numerical_guard_is_not_permission=True,
                batch_size=batch_size,compact=compact_output,compact_requested=bool(compact),
                placement_guard_um=placement_guard*1000/gpu.template_metadata['scale'],
                placement_guard_scope='one bound over all current constructive centres, shared by every batch',
                tool_length_mm=gpu.template_metadata['tool_length_mm'],
                tool_length_definition=gpu.template_metadata['tool_length_definition'],
                normal_hard_veto=False,fixed_direction_count=401,additional_directions=0,
                sampled_direction_count=400,fixed_vertical_axis_count=gpu.template_metadata['fixed_vertical_axis_count'],
                strictly_horizontal_axis_count=gpu.template_metadata['strictly_horizontal_axis_count'],
                direction_profile=gpu.template_metadata['direction_profile'],
                placement='float64 constructive centre q; normals never determine axis eligibility',
                geometry='C=max(sd_D+R,floor-z)<=0; Q1 cache is not collision authority',tool=gpu.template_metadata,
                sampling=s['report'],sampling_seconds=sampling_seconds,collision_seconds=time.perf_counter()-collision_start,
                physical_contact_overlap_rejections=solid_count,contact_solid_test_seconds=solid_seconds,gpu_ray_seconds=gpu_seconds,
                penetrating_direction_count=penetrating_directions,full_observation_persisted=bool(persist),
                direction_witnesses_collected=collect_witnesses,direction_witnesses_persisted=bool(persist and collect_witnesses),
                total_seconds=time.perf_counter()-start,rays=total_rays,bvh_queries=queries,history=rows,
                scope='finite current80000,fixed401 axes and303 complete withdrawal rays plus real contact-shaft solid test; unknown stays bad')
    (folder/'observation.json').write_text(json.dumps(report,indent=2)+'\n')
    return obs,report
