"""Read-only adapters for the archived post-Step-0 platform and registrations."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.manufacturing_defaults import load_defaults


ROOT = Path(__file__).resolve().parents[1]
def _material_samples(vertices, faces, floor):
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    points = np.concatenate([vertices, vertices[edges].mean(1), vertices[faces].mean(1)])
    return points[points[:, 2] >= floor]


@dataclass
class Case:
    V: np.ndarray
    F: np.ndarray
    CV: np.ndarray
    CF: np.ndarray
    z_m: float
    axes: np.ndarray
    p: np.ndarray
    q: np.ndarray
    normal: np.ndarray
    old_axis: np.ndarray
    u0_mask: np.ndarray
    raw_material: np.ndarray
    query: object
    diagnostics: dict

    def base(self, points):
        return self.query.query(points)

    def base_gradient(self, points):
        points = np.asarray(points, dtype=np.float64)
        values, feet = self.query.query(points, closest=True)
        lengths = np.linalg.norm(points - feet, axis=1)
        grad = np.sign(values)[:, None] * (points - feet) / np.maximum(lengths[:, None], 1.e-30)
        near = lengths < 1.e-9
        if near.any():
            delta = 1.e-6 * np.eye(3)
            grad[near] = np.column_stack([(self.base(points[near] + e) - self.base(points[near] - e)) / 2.e-6 for e in delta])
        return grad


def load_case(name, *, progress=None):
    import igl
    from fogas_field_carving.platform_distance import PlatformDistance
    from fogas_field_carving.platform_input import project_proxy

    manifest,model_id=name
    path=Path(manifest).resolve()
    matches=[r for r in json.loads(path.read_text())['cases'] if r['model']==model_id]
    if len(matches)!=1:raise ValueError('expected one manifest row')
    row=matches[0]; files=row['files'];name=model_id
    source=(path.parent/row.get('archive',model_id)).resolve()
    proxy=(path.parent/row['platform_proxy']).resolve()
    proxy_scale=float(row['proxy_unit_mm'])
    if not np.isfinite(proxy_scale) or proxy_scale<=0:raise ValueError('invalid proxy unit')
    report = json.loads((source / 'acceptance_report.json').read_text())
    inputs = report['inputs']
    checkpoint = Path(files['checkpoint']['path'])
    if files['checkpoint']['sha256']!=inputs['checkpoint_sha256']:raise ValueError('archive checkpoint mismatch')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != inputs['checkpoint_sha256']:
        raise ValueError('checkpoint fingerprint differs from the D0 archive')
    defaults = load_defaults()
    from cg_native import ASSETS
    profile = json.loads((ASSETS/'directions_401.json').read_text())
    native = np.ascontiguousarray(profile['directions'], dtype='<f4')
    digest = hashlib.sha256(native.tobytes()).hexdigest()
    if digest != inputs['direction_sha256'] or digest != defaults['direction_binary_sha256'] or native.shape != (401, 3):
        raise ValueError('the archived directions differ from the manufacturing default')
    axes = native.astype(float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    if not np.allclose([report['config'][key] for key in ('R', 'L', 'H')],
                       [defaults[key] for key in ('radius_mm', 'tool_length_mm', 'holder_outer_radius_mm')]):
        raise ValueError('archive tools differ from manufacturing defaults')
    with np.load(source / 'D0.npz') as saved:
        v, f, z_m = saved['V_D'], saved['F_D'], float(saved['z_m_mm'])
    with np.load(source / 'baseline_registrations.npz') as saved:
        p, q, normal, old_axis = [saved[key] for key in ('p', 'q', 'normal', 'axis')]
        mask = np.isin(saved['site_id'], report['initial_residual_site_ids'])
    scale = defaults['scale']
    v_a, f_a = igl.read_triangle_mesh(inputs['original'])
    samples = _material_samples(v_a * (1. / scale), f_a, z_m)
    if len(samples) != report['step_0']['sample_count']:
        raise ValueError('original material sample denominator differs from the archive')
    if progress:
        progress('D0_distance', vertices=len(v), faces=len(f), U0=int(mask.sum()))
    query = PlatformDistance(v, f, z_m)
    if proxy.suffix != '.npz':
        cv, cf = igl.read_triangle_mesh(str(proxy))
    else:
        with np.load(proxy) as saved:
            cv, cf = saved['v'].astype(float), saved['f'].astype(np.int64)
    cv = cv * proxy_scale
    cv, cf, audit = project_proxy(cv, cf, query, z_m)
    diagnostics = dict(model=name, source=str(source), proxy_source=str(proxy), proxy_unit_mm=proxy_scale, checkpoint=str(checkpoint),
                       checkpoint_sha256=inputs['checkpoint_sha256'], direction_sha256=digest,
                       original=inputs['original'], proxy_audit=audit, n_u0=int(mask.sum()), n_a0=int((~mask).sum()),
                       material_samples=len(samples), plane_mm=z_m,
                       baseline_D0_sha256=hashlib.sha256((source/'D0.npz').read_bytes()).hexdigest(),
                       registry_sha256=hashlib.sha256((source/'baseline_registrations.npz').read_bytes()).hexdigest(),
                       seed_cohort='archived initial failure site IDs at 5 um',
                       missing_original_A0_axis=int(((old_axis < 0) & ~mask).sum()))
    return Case(v, f, cv, cf, z_m, axes, p, q, normal, old_axis, mask, samples, query, diagnostics)

def _area(vertices, faces):
    total = 0.
    for start in range(0,len(faces),100000):
        tri = vertices[faces[start:start+100000]]
        total += .5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()
    return float(total)


def midpoint_volume(field):
    """Measure C(D)−C0 on the world lattice without constructing a surface."""
    corners = np.array(list(np.ndindex(2,2,2)))
    gained = lost = changed = 0
    for start in range(0,len(field.keys),24):
        block = slice(start,start+24)
        values = field.values[block]
        delta = values != field.base_values[block]
        different = np.logical_or.reduce([delta[:,a:a+16,b:b+16,c:c+16] for a,b,c in corners])
        block_id,x,y,z = np.nonzero(different)
        if not len(block_id):
            continue
        local = np.column_stack((x,y,z))
        ijk = field.keys[block][block_id]*16 + local
        points = (ijk+.5)*field.h
        in_fixture_domain = points[:,2] >= field.z_min
        points = points[in_fixture_domain]
        old = field.base_distance(points)
        new = field.distance(points)
        gained += int(np.count_nonzero((old > -field.radius) & (new <= -field.radius)))
        lost += int(np.count_nonzero((old <= -field.radius) & (new > -field.radius)))
        changed += len(block_id)
    return dict(gained_cells=gained,lost_cells=lost,changed_cells=changed,
                delta_C_mm3=(gained-lost)*field.h**3,volume_rule='native field midpoint quadrature')



from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter
import os
import tempfile

STAGES=('t_input_and_worker','t_initial_stops','t_reference_psi_k','t_selection_and_fairing',
        't_redistance_d','t_incremental_sampling','t_set_b_verification','t_export_and_visual')

class Timer:
    def __init__(self,start):
        self.start=self.since=start
        self.stage='overhead_s'
        self.seconds=dict.fromkeys((*STAGES,'overhead_s'),0.)

    def __call__(self,name,**details):
        now=perf_counter()
        self.seconds[self.stage]+=now-self.since
        self.stage={'reference_psi_k':'t_reference_psi_k','compact_obstacle_and_psor':'t_selection_and_fairing'}.get(name,name)
        self.since=now


def run(manifest,model,folder,start=None,*,worker=None,timer=None):
    """Finish one case, optionally borrowing a device-local FastFieldContext.

    The caller owns the supplied worker and uses it sequentially on its GPU.
    Independent cases start with empty reconstruction and sampling state.
    """
    if timer is None:
        timer=Timer(perf_counter() if start is None else start)
    timer(STAGES[0])
    from .reconstruction import FastFieldContext
    from .reference import FixedCarvingReference,Controls,fair_field
    from .sampling import RoundSampler
    from .field import SparseTrilinearD
    from .verification import verify,LocalObstacle,RoundAudit,terminal_invariants
    from .delivery import export
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=folder.parent.parent) as scratch,ThreadPoolExecutor(max_workers=1) as pool:
        input_started=perf_counter()
        future=pool.submit(FastFieldContext,scratch) if worker is None else None
        try:
            case=load_case((manifest,model))
        except Exception:
            if future is not None and not future.cancel():
                with future.result():
                    pass
            raise
        loaded=perf_counter()
        with (future.result() if future is not None else nullcontext(worker)) as context:
            ready=perf_counter()
            context.reset_case()
            input_profile=dict(platform_load_s=loaded-input_started,worker_wait_after_load_s=ready-loaded,
                               worker_reused=worker is not None,
                               worker_start_s=context.info['cold_worker_s'] if worker is None else 0.,
                               fvdb_initial_op_s=context.info['initial_op_s'] if worker is None else 0.)
            src=Path(case.diagnostics['source'])
            report=json.loads((src/'acceptance_report.json').read_text())
            density=next((v['density_sites_per_mm2'] for v in report.values() if isinstance(v,dict) and 'density_sites_per_mm2' in v),None)
            if density is None:density=len(case.p)/_area(case.CV,case.CF)
            centers=case.q[case.u0_mask]
            timer(STAGES[1])
            ref=FixedCarvingReference(case,centers) if len(centers) else None
            timer(STAGES[2])
            ctrl=Controls.from_failures(centers,np.flatnonzero(case.u0_mask),ref) if ref else Controls(centers,np.empty(0),np.empty(0),np.empty(0),np.empty(0,int))
            sampler=RoundSampler();audit_cache=RoundAudit();history=[]
            for iteration in range(1,11):
                timer(STAGES[3])
                field=SparseTrilinearD(case.base,z_min=case.z_m,backend='cupy',base_gradient=case.base_gradient,base_closest=lambda p:case.query.query(p,closest=True)[1])
                if ref:
                    values,stats=fair_field(field,ctrl,ref,backend='cupy',context=context,progress=timer)
                    obstacle=field.snapshot(values) if np.any(field.values<values) else None
                    timer(STAGES[4])
                    redistance=context.incremental(field,ctrl)
                else:obstacle=None;redistance={}
                timer(STAGES[6])
                bounds=np.stack((case.V.min(0),case.V.max(0)))
                if len(field.keys):
                    bounds[0]=np.minimum(bounds[0],field.keys.min(0)*16*field.h)
                    bounds[1]=np.maximum(bounds[1],(field.keys.max(0)+1)*16*field.h)
                distance=LocalObstacle(obstacle,ctrl,context) if obstacle is not None else field.distance
                boxes=getattr(field,'dirty_material',None)
                sampler.boxes=None if boxes is None else (boxes[:,0],boxes[:,1])
                v=verify(field,axes=case.axes,bounds=bounds,material_points=case.raw_material,baseline_p=case.p,baseline_q=case.q,baseline_axis=case.old_axis,u0=case.u0_mask,controls=ctrl,obstacle_distance=distance,density=density,sampler=sampler,archived_clear_tolerance_mm=.005,base_mesh=(case.V,case.F),generating_axis=ref.generating_axis if ref else None,timer=timer,audit_cache=audit_cache)
                history.append(dict(round=iteration,passed=v['suite_b']['passed'],failed=v['suite_b']['failed'],
                                    counts=v['suite_b']['counts'],verification_milestones_s=v['milestones_s'],
                                    projection_queries=getattr(field,'projection_queries',{}),added=v['sampling']['added_count'],reused_samples=v['sampling']['reused_samples'],
                                    cached_axes=v['suite_b_added']['cached_passing_poses'],reused_u0=v['invariants']['u0_reused'],
                                    dirty_blocks=redistance.get('dirty_eval_bricks',0),reused_nodes=redistance.get('reused_native_nodes',0),
                                    archived_clear_releases=v['a0']['archived_clear_releases'],
                                    baseline_poses_tested=v['a0']['tested_poses'],
                                    added_poses_tested=v['suite_b_added']['tested_poses']))
                timer(STAGES[3])
                if v['converged'] or iteration==10 or not ref:break
                changed=ctrl.apply_actions(v['actions'],ref)
                history[-1]['deficit_radii_mm']=v['actions'].get('deficit_radii_mm',[])
                if not changed:break
            timer('overhead_s')
            timer(STAGES[6]);terminal_invariants(field,case,v)
            timer('overhead_s')
            volume=midpoint_volume(field)
            timer(STAGES[7])
            visual=export(folder,case,field,v)
            timer('overhead_s')
    result=dict(model=model,status='accepted' if v['accepted'] else 'residual',accepted=v['accepted'],rounds=len(history),history=history,
        source=case.diagnostics,grid_mm=field.h,tolerance_mm=.010,invariants=v['invariants'],set_b=v['suite_b'],u0_burial=v['u0_burial'],
        covered_A0=v['a0']['covered_A0'],re_registered_A0=v['re_registered_ball_center_A0']['total'],delta_C_mm3=volume['delta_C_mm3'],
        new_area_mm2=v['sampling']['measured_added_area_mm2'],input_profile=input_profile,**visual)
    timer('overhead_s')
    result.update(timings=timer.seconds,wall_s=timer.since-timer.start)
    (folder/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=='__main__':
    import sys
    run(*sys.argv[1:4],start=float(os.environ.get('FINISH_START',perf_counter())))
