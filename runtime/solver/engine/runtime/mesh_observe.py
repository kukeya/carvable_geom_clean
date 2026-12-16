"""Fresh Voronoi-relaxed C256 sites, D centres, OptiX shaft/holder rays.

C256 is the accepted collision proxy in this experiment. It is not substituted
for the continuous erosion in the closing operator. No ball-head traversal,
normal-axis hard veto, historical contacts or physical penetration tolerance.
"""
from pathlib import Path
import sys
import time
import json
import numpy as np
import trimesh
from skimage.measure import marching_cubes
from env import HERE, PUB
sys.path.insert(0, str(Path(__file__).resolve().parent/'optix'))
from optix_backend import OptixScene
from tool_geometry import ToolGeometry
from voronoi_sampling import sample_mesh
from tail_region import statistics as tail_statistics

DEFAULT_COLLISION_BATCH_SIZE = 16384


def contact_overlap(points,centres,axes,*,radius,length,scale):
    """Preserved analytical current contact versus finite shaft-solid veto."""
    d=axes/np.linalg.norm(axes,axis=1)[:,None];v=points-centres
    s=np.einsum('ij,ij->i',v,d);radial=np.linalg.norm(v-s[:,None]*d,axis=1)
    guard=512*np.finfo(float).eps*max(1.,length,float(np.abs(points).max()),float(np.abs(centres).max()))
    depth=np.minimum(np.minimum(s,length-s),radius-radial)-guard
    return depth>0,np.maximum(depth,0)*1000/scale


def candidate_order(points,centres,axes):
    return np.argsort(-((centres-points)@axes.T),axis=1)


def extract_C(phi):
    a = np.asarray(phi, np.float32)
    if a.shape != (256,)*3 or not np.isfinite(a).all():
        raise ValueError('finite uniform256 C node values required')
    h = 2/255
    v, f, _, _ = marching_cubes(a, 0., spacing=(h,)*3,
        method='lorensen', gradient_direction='ascent', allow_degenerate=False)
    # Cast exactly once to the geometry actually uploaded to OptiX.
    mesh = trimesh.Trimesh(np.asarray(v-1., np.float32).astype(np.float64), f,
                           process=False)
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise RuntimeError('C256 collision proxy must be closed and oriented')
    return mesh




def _publish(mesh, obs, report, number):
    """Reuse the collision mesh, never re-extract a separate display surface."""
    frames = PUB/'frames'; frames.mkdir(parents=True, exist_ok=True)
    name = 'C_%03d.ply' % number
    mesh.export(frames/name)
    points = np.asarray(obs['points'])
    bad = np.asarray(obs['unreachable_mask'])
    cloud = 'bad_%03d.f32' % number
    points[bad].astype('<f4').tofile(frames/cloud)
    manifest_path = PUB/'frames.json'
    rows = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    row = dict(round=number, model='frames/'+name, bad_cloud='frames/'+cloud,
               unreachable=int(bad.sum()), sampling_count=len(points),
               sampling_seconds=report['sampling_seconds'],
               extraction_seconds=report['mesh_extraction_seconds'],
               build_seconds=report.get('build_seconds',report['optix_build_seconds']),
               optix_build_seconds=report['optix_build_seconds'],
               solid_build_seconds=report.get('solid_build_seconds',0.),
               collision_with_build_seconds=report.get('collision_with_build_seconds',report['optix_build_seconds']+report['collision_seconds']),
               ball_head_traversals=0,
               collision_seconds=report['collision_seconds'],
               observation_seconds=report['total_seconds'],
               tail_region=tail_statistics(obs['points'],obs['unreachable_mask']))
    rows = [r for r in rows if r['round'] != number]+[row]
    rows.sort(key=lambda r:r['round'])
    tmp = manifest_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(manifest_path)


def observe(state, oracle, folder, *, seed, count=80000, progress=None,
            persist=False, batch_size=DEFAULT_COLLISION_BATCH_SIZE,
            compact=True, collect_witnesses=None):
    if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError('positive integer batch_size required')
    started = time.perf_counter(); folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    number = int(folder.parent.name.rsplit('_', 1)[-1])
    n = oracle.cache.values.shape[0]
    if n != 256:
        raise ValueError('only the uniform256 contract is enabled')
    phi = (oracle.cache.values+state.Rclose).astype(np.float32)
    if oracle.floor_z is not None:
        z = -1+np.arange(n)*(2/(n-1))
        phi = np.maximum(phi, np.asarray(oracle.floor_z-z, np.float32)[None,None,:])
    mesh = extract_C(phi)
    extraction_seconds = time.perf_counter()-started
    sample_started = time.perf_counter()
    p, faces, sampling_report = sample_mesh(mesh,count,0,oracle.floor_z+.001,
                                                  radius=state.Rclose)
    query = state._query(p)
    q = query['closest_point'].copy()
    distance = np.linalg.norm(q-p, axis=1)
    valid = query['inside'] & np.isfinite(distance) & (distance > 1.e-14)
    normal = np.zeros_like(p)
    normal[valid] = (q[valid]-p[valid])/distance[valid,None]
    sampling_seconds = time.perf_counter()-sample_started
    tool = ToolGeometry(); metadata = tool.metadata()
    axes, offsets = tool.axes_offsets()
    scene = OptixScene(mesh.vertices, mesh.faces, offsets, axes)
    build_seconds = scene.build_seconds
    order_started = time.perf_counter()
    order = candidate_order(p, q, axes)
    ordering_seconds = time.perf_counter()-order_started
    best = np.full(count, -1, np.int32)
    tested = np.zeros(count, np.int32)
    rows = []; overlap_rejections = 0; overlap_seconds = 0.; backend_seconds = 0.
    collision_started = time.perf_counter()
    try:
        for rank in range(len(axes)):
            ids = np.flatnonzero((best < 0) & valid)
            for begin in range(0, len(ids), batch_size):
                chosen = ids[begin:begin+batch_size]
                axis = order[chosen,rank]; tested[chosen] += 1
                t = time.perf_counter()
                inside, _ = contact_overlap(p[chosen], q[chosen], axes[axis],
                    radius=metadata['shaft_radius_model'],
                    length=metadata['tool_length_model'], scale=metadata['scale'])
                overlap_seconds += time.perf_counter()-t
                overlap_rejections += int(inside.sum())
                active = chosen[~inside]; choices = axis[~inside]
                if not len(active):
                    continue
                t = time.perf_counter()
                result = scene.query(q[active], choices)
                backend_seconds += time.perf_counter()-t
                best[active[result['direction_clear']]] = choices[result['direction_clear']]
            if rank < 3 or rank%20 == 0 or rank == len(axes)-1:
                row = dict(rank=rank, passed=int((best>=0).sum()),
                    remaining=int((best<0).sum()), tested_directions=int(tested.sum()),
                    seconds=time.perf_counter()-collision_started)
                rows.append(row)
                if progress:
                    progress(row)
            if not ((best<0)&valid).any():
                break
        collision_seconds = time.perf_counter()-collision_started
        statistics = dict(optix_kernel_seconds=scene.kernel_seconds,
            optix_backend_seconds=backend_seconds, optix_calls=scene.calls,
            optix_traced_rays=scene.traced_rays)
    finally:
        scene.close()
    bad = best < 0; uncertain = bad & ~valid
    obs = dict(points=p, normals=normal, witnesses=q, mesh_face_ids=faces,
        mesh_normals=np.asarray(mesh.face_normals)[faces],
        patch_types=np.zeros(count,np.int8), feature_ids=faces,
        unreachable_mask=bad, confirmed_unreachable_mask=bad&~uncertain,
        uncertain_mask=uncertain, no_eligible_mask=np.zeros(count,bool),
        best_direction=best, tested_directions=tested,
        primary_query_count=np.asarray(count), regional_query_count=np.asarray(0),
        auxiliary_query_count=np.asarray(0), history_query_count=np.asarray(0))
    report = dict(query_count=count, unreachable=int(bad.sum()),
        confirmed_unreachable=int((bad&~uncertain).sum()), uncertain=int(uncertain.sum()),
        no_eligible_axis=0, head_valid_by_erosion_construction=int(valid.sum()),
        ball_head_traversals=0, shaft_holder_physical_tolerance_um=0.,
        physical_tolerance_um=0., fixed_direction_count=len(axes),
        normal_hard_veto=False, tool_length_mm=metadata['tool_length_mm'],
        tool_length_definition=metadata['tool_length_definition'], tool=metadata,
        geometry='C256 MC collision proxy; continuous C=erosion(D,R) retained for closing',
        placement='Voronoi-relaxed site p on C256; q=nearest point on the current D, float64',
        sampling=dict(sampling_report, floor_exclusion_model=.001,
            D_mapping_invalid_count=int((~valid).sum()),
            D_distance_minus_R_um_quantiles=np.quantile((distance-state.Rclose)*1000/state.scale,[0,.5,.9,.99,1]).tolist(),
            proxy_points_not_reprojected=True),
        mesh_extraction_seconds=extraction_seconds, sampling_seconds=sampling_seconds,
        optix_build_seconds=build_seconds, direction_ordering_seconds=ordering_seconds,
        collision_seconds=collision_seconds, physical_contact_overlap_rejections=overlap_rejections,
        contact_solid_test_seconds=overlap_seconds, total_seconds=time.perf_counter()-started,
        history=rows, **statistics,
        scope='finite80k current proxy samples,401 directions,303 forward rays and contact-shaft veto; no continuous whole-tool claim')
    _publish(mesh,obs,report,number)
    report['publish_seconds'] = time.perf_counter()-started-report['total_seconds']
    report['total_seconds'] = time.perf_counter()-started
    if persist:
        np.savez_compressed(folder/'surface_observation.npz', **obs)
    (folder/'observation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return obs,report
