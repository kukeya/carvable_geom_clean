"""In-memory regional Gaussian/fairing proposals with uniform full R-closing.

Execution is explicit. No experiment is started merely by importing this module.
Large persistence is limited to standalone initial/periodic/terminal checkpoints.
"""
import argparse
import datetime
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time
import traceback
from env import setup, HERE, PUB, SEED, ROOT
setup(HERE/'outputs/cache')
import numpy as np
from physical_parameters import settings
from tool_geometry import ToolGeometry
from sdf_native.state_geometry import GridState, LocalJetCache
from sdf_native.kernels import KernelPolicy, build_kernels
from sdf_native.surface_graph import get_surface_graph
from sdf_native.velocity import extend_velocity
from region_control import EulerianMemory, compensate
from region_flow import step
from corrected_closing import close_proposal
from complete_observe import observe, DEFAULT_COLLISION_BATCH_SIZE
from projection_memory import closing_transfer
from checkpointing import CheckpointStore, StoragePolicy
from probe_initial import initialize, FLOOR_Z, INITIAL_SEED


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2,
        default=lambda v: v.item() if isinstance(v,np.generic) else str(v))+'\n')
    tmp.replace(path)


def compact(value, depth=0):
    """Retain summary scalars without exporting per-source charts or CFL lists."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 16 else dict(shape=list(value.shape),dtype=str(value.dtype))
    if isinstance(value, dict):
        return {str(k): compact(v,depth+1) for k,v in value.items()} if depth < 4 else dict(keys=list(value))
    if isinstance(value, (list,tuple)):
        if len(value) <= 16 and all(v is None or isinstance(v,(str,bool,int,float,np.generic)) for v in value):
            return [compact(v,depth+1) for v in value]
        return dict(item_count=len(value))
    return value


class Floor:
    def __init__(self, z, resolution):
        h = 2/(resolution-1)
        self.values = np.asarray(z-(-1+np.arange(resolution)*h),np.float32)[None,None,:]
    def project(self, phi, label):
        return np.maximum(phi,self.values)


class PauseRequest:
    def __init__(self):
        self.requested = False
        self.signal = None
    def request(self, signum, frame=None):
        self.requested = True
        self.signal = int(signum)


def _defaults():
    path = ROOT/'experiments/manufacturing_defaults.py'
    spec = importlib.util.spec_from_file_location('closing_trajectory_defaults',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_defaults()


def configuration(limit=None):
    defaults = _defaults()
    cfg = settings()
    fingerprint = cfg.pop('all_derived_fingerprint')
    cfg['physical_parameters_fingerprint'] = fingerprint
    if cfg['field_resolution'] != int(defaults['field_resolution']):
        raise ValueError('configured field resolution and manufacturing defaults differ')
    cfg['sampling_count'] = int(defaults['primary_query_count'])
    chosen_limit = int(defaults['iteration_limit'] if limit is None else limit)
    if not 1 <= chosen_limit <= 200:
        raise ValueError('limit must be 1..200')
    if cfg['sampling_count'] < 1:
        raise ValueError('sampling_count must be positive')
    profile = ToolGeometry().metadata()
    if profile['tool_length_mm'] != defaults['tool_length_mm']:
        raise ValueError('actual tool consumer length differs from defaults')
    if profile['direction_binary_sha256'] != defaults['direction_binary_sha256']:
        raise ValueError('actual tool directions differ from manufacturing defaults')
    cfg.update(variant='closing_C256_true_edge_roots_complete_solid_collision_v1', eta=.25, pressure_gain=.25,
        memory_band_cells=4, observation_radius_cells=2*np.sqrt(3),
        generated_material_may_retreat=True, memory_variant='Eulerian_current_demand',
        limit=chosen_limit, normal_hard_veto=False, fixed_direction_count=profile['direction_count'],
        additional_directions=0, contact_shaft_solid_check=True,
        direction_sampling_count=400, fixed_vertical_axis_count=profile['fixed_vertical_axis_count'],
        strictly_horizontal_axis_count=profile['strictly_horizontal_axis_count'],
        direction_binary_sha256=profile['direction_binary_sha256'],
        direction_domain=profile['direction_domain'],
        tool_length_mm=profile['tool_length_mm'], tool_length_model=profile['tool_length_model'],
        tool_length_definition=profile['tool_length_definition'],
        geometry_authority='continuous erosion defines C; C256 mesh is the accepted sampling/collision proxy',
        stop_rule='current primary query bad==0 or configured limit; unknown stays bad',
        no_history_contacts=True, no_quality_gate=True, closing_each_round=True,
        closing_cache_recomputed_for_collision=False,
        collision_physical_tolerance_um=0., collision_zero_tolerance_enforced=True,
        collision_batch_size=DEFAULT_COLLISION_BATCH_SIZE,collision_gpu_compact=True,
        closing_overlap_sign_build=True,
        closing_memory_transfer='bounded Eulerian surface-foot mapping; never distance-value advection',
        initial_material_projection='global D union immutable D0 before erosion',
        closing_numerics='continuous-C plus Q1 delta true edge roots; direct distance-R; exact global D0 union; raw/D/C all256',
        source_root_correction=dict(enabled=True,steps=12,new_vertices=0,local_refinement=False,
            query='actual continuous C plus trilinear grid delta',
            limitation='reduces reconstruction bias; residual zero-update drift remains'),
        baseline_report='FOGAS_closing_edge256_dragon_20261102',
        angular_refinement_enabled=False,
        angular_refinement_policy='reserved for final few residuals; disabled in this comparable trajectory',
        closing_implementation='accelerated_source_band_parallel_exact_union_seeded_exact_cache_v1',
        closing_acceleration=dict(source_distance='capped_query_preserving_all_D_cut_cells',
            union='same_exact_operands_parallel_audit_binary_transfer',
            cache='seeded_float64_BVH_and_certified_sign_propagation',
            geometry_resolution=256,physical_tolerance_changed=False),
        manufacturing_defaults=defaults,
        manufacturing_defaults_fingerprint=hashlib.sha256(json.dumps(defaults,sort_keys=True,separators=(',',':')).encode()).hexdigest())
    return cfg


def validate_resume(saved, current):
    for key in ['physical_parameters_fingerprint','manufacturing_defaults_fingerprint',
                'direction_binary_sha256','variant']:
        if saved.get(key) != current.get(key):
            raise ValueError('resume configuration mismatch '+key)
    for key in ['eta','pressure_gain','memory_band_cells','observation_radius_cells',
                'sampling_count','field_resolution']:
        if saved.get(key) != current.get(key):
            raise ValueError('resume numerical control mismatch '+key)


DIAGNOSTIC_MATERIAL_REJECTIONS=[]

def trajectory_hook(*args,**kwargs):
    return None

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,default=None)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--checkpoint-every',type=int,default=10)
    parser.add_argument('--anchor-round',type=int,default=None,
                        help='one additional complete checkpoint for a requested comparison anchor')
    args = parser.parse_args(argv)
    cfg = configuration(args.limit)
    if args.checkpoint_every < 1:
        raise ValueError('checkpoint-every must be positive')
    out = HERE/'outputs'
    out.mkdir(exist_ok=True)
    PUB.mkdir(exist_ok=True)
    lock = (out/'trajectory.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not args.resume and (out/'checkpoints/LATEST.json').exists():
        lock.close()
        raise RuntimeError('trajectory already has a checkpoint; use --resume')
    storage_policy = StoragePolicy(keyframe_every=args.checkpoint_every)
    store = CheckpointStore(out/'checkpoints',storage_policy)
    cfg['storage_policy'] = storage_policy.as_dict()
    cfg['collision_backend'] = 'OptiX reject-only accelerator plus complete float64 triangle/shaft-holder BVH on C256'
    cfg['ball_head_traversals'] = 0
    cfg['solid_tool_complete_checks'] = True
    cfg['direction_batch_width'] = 8
    cfg['sampling_surface'] = 'preserved Voronoi relaxation on current C256'
    cfg['mesh_extraction_grids'] = dict(raw=256,D=256,C=256)
    cfg['C_mesh_reused_for_display'] = True
    cfg['surface_sampling_mode'] = 'voronoi_relaxation'
    cfg['surface_relaxation_iters'] = 8
    cfg['surface_candidate_multiplier'] = 8
    cfg['surface_relaxation_seed'] = 0
    cfg['surface_coverage_sample_count'] = 0
    cfg['surface_coverage_refine_max_points'] = 0
    pause = PauseRequest()
    previous_handlers = {}
    for signum in [signal.SIGTERM,signal.SIGINT]:
        previous_handlers[signum] = signal.signal(signum,pause.request)
    completed = 0
    started = time.perf_counter()
    previous_seconds = 0.
    active_number = 0
    rows = []
    finish_result = None
    def status(phase, **extra):
        dump(PUB/'status.json',dict(status=phase,completed_rounds=completed,limit=cfg['limit'],
            updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),
            pause_requested=pause.requested,**extra))
    try:
        resolution = int(cfg['field_resolution'])
        h = 2/(resolution-1)
        scale = float(cfg['tool']['scale'])
        floor = Floor(FLOOR_Z,resolution)
        initial = floor.project(np.load(SEED/'sdf_grid.npy',allow_pickle=False),'initial')
        if initial.shape != (resolution,)*3:
            raise ValueError('seed control field resolution mismatch')
        with np.load(SEED/'manufacturing_domain_80000.npz',allow_pickle=False) as z:
            protected_contacts = z['points'].copy()
        rng = np.random.default_rng(INITIAL_SEED)
        strata = -1+np.indices((16,)*3).reshape(3,-1).T*(2/16)
        volume_points = (strata[:,None,:]+rng.random((len(strata),64,3))*(2/16)).reshape(-1,3)
        def volume(o):
            return float((o.phi(volume_points)<=0).mean()*(2/scale)**3)
        if args.resume:
            saved = store.load_latest(backend='gpu')
            validate_resume(saved['metadata']['config'],cfg)
            state,oracle,phi = saved['state'],saved['oracle'],saved['phi']
            memory,obs = saved['memory'],saved['observation']
            completed = int(saved['round'])
            report = saved['metadata']['observation_report']
            rows = saved['metadata']['rows']
            initial_volume = saved['metadata']['initial_volume']
            previous_seconds = float(saved['metadata'].get('trajectory_seconds',0.))
            if completed > cfg['limit']:
                raise ValueError('resume checkpoint exceeds requested limit')
            # A previous terminal marker must not stop a newly resumed monitor.
            # Retain it only after every resume configuration check succeeds.
            previous_final = PUB/'final.json'
            if previous_final.exists():
                lifecycle = PUB/'lifecycle'
                lifecycle.mkdir(exist_ok=True)
                archived_final = lifecycle/('final_before_resume_%d.json'%time.time_ns())
                os.replace(str(previous_final),str(archived_final))
            status('RESUMED',unreachable=int(obs['unreachable_mask'].sum()),checkpoint=saved['checkpoint_path'])
        else:
            def initial_progress(row):
                status('INITIAL_STRICT_COLLISION',active_round=0,**row)
            first = initialize(cfg,out/'iter_000/observation',initial_phi=initial,
                               progress=initial_progress,persist=False)
            state,oracle,phi,obs,report = [first[k] for k in ['state','oracle','phi','observation','report']]
            initial_volume = None
            memory = EulerianMemory(phi.shape,h,[-1]*3,cfg['flat_budget'],
                                    gain=cfg['pressure_gain'],band_cells=cfg['memory_band_cells'])
            rows = [dict(round=0,unreachable=report['unreachable'],confirmed=report['confirmed_unreachable'],
                unknown=report['uncertain'],no_axis=report['no_eligible_axis'],
                head_valid=report['head_valid_by_erosion_construction'],elapsed_seconds=report['total_seconds'],
                closing_seconds=0.,collision_seconds=report['collision_seconds'],volume_change_percent=0.,
                volume_estimate_mm3=initial_volume,status='COMMON_INITIAL')]
            dump(PUB/'initial_observation.json',report)
        dump(PUB/'config.json',cfg)
        dump(out/'config.json',cfg)
        dump(PUB/'rounds.json',rows)
        policy = KernelPolicy(**{k:cfg['kernel_policy'][k] for k in ['ell','theta_g','g_max']})
        def snapshot_metadata():
            return dict(config=cfg,rows=rows,row=rows[-1],observation_report=report,
                        initial_volume=initial_volume,
                        trajectory_seconds=previous_seconds+time.perf_counter()-started)
        if not args.resume:
            initial_storage = store.commit(0,state,oracle,phi,memory,obs,snapshot_metadata())
            dump(out/'iter_000/storage.json',initial_storage)
            dump(PUB/'initialization_timing.json',dict(seconds=time.perf_counter()-started,scope='Load immutable initial R1 seed, fresh current80000 observation, initial thin/sparse snapshot; historical normalization and seed construction excluded'))
        trajectory_hook(completed,state,oracle,phi,memory,obs,report,rows,store,metadata=snapshot_metadata())
        for number in range(completed+1,cfg['limit']+1):
            if pause.requested or not obs['unreachable_mask'].any():
                break
            active_number = number
            iteration = time.perf_counter()
            folder = out/('iter_%03d'%number)
            folder.mkdir(exist_ok=True)
            timings = {}
            def timed(name,fn):
                status(name,active_round=number,unreachable=int(obs['unreachable_mask'].sum()))
                t = time.perf_counter()
                value = fn()
                timings[name] = time.perf_counter()-t
                dump(folder/'timing.json',timings)
                print('STEP',number,name,round(timings[name],2),flush=True)
                return value
            control_phi = np.minimum(phi,initial)
            field = GridState(control_phi,[-1]*3,[1]*3)
            jets = LocalJetCache(field)
            memory.events = []
            ids = np.flatnonzero(obs['confirmed_unreachable_mask'])
            requests = obs['points'][ids]
            known = np.flatnonzero(~obs['uncertain_mask'])
            known_source_ids = np.searchsorted(known,ids)
            load_obs = dict(points=obs['points'][known],normals=obs['normals'][known],
                            unreachable_mask=obs['confirmed_unreachable_mask'][known])
            graph = timed('surface_graph',lambda:get_surface_graph(field))
            def kernel_progress(row):
                dump(folder/'kernel_progress.json',compact(row))
            kernels,build = timed('kernels',lambda:build_kernels(field,jets,requests,
                cfg['kernel_policy']['d_task'],policy,progress=kernel_progress) if len(ids) else ([],{}))
            if len(kernels) != len(ids) or build.get('requires_candidate_rejection'):
                raise RuntimeError('current sources could not all be represented')
            if not len(ids):
                graph.attach_sources(np.empty((0,3)))
            dump(folder/'kernel_build.json',compact(build))
            del build
            pressure,region = timed('region_demand',lambda:memory.refresh(field,graph,load_obs,kernels,
                known_source_ids,cfg['observation_radius_cells']*h))
            region.update(total_current_observations=cfg['sampling_count'],
                          unknown_observations_not_loaded=int(obs['uncertain_mask'].sum()))
            dump(folder/'region.json',compact(region))
            kernels,comp = timed('regional_compensation',lambda:compensate(kernels,graph,pressure,policy) if kernels else ([],{}))
            dump(folder/'compensation.json',compact(comp))
            velocity,extension = timed('velocity_extension',lambda:extend_velocity(field,kernels,
                alpha=cfg['alpha'],total_time=cfg['macro_time']) if kernels else (np.zeros_like(phi),{}))
            dump(folder/'extension.json',compact(extension))
            proposal,energy,arrays = timed('original_growth_and_field_fairing',lambda:step(
                control_phi,initial,velocity,cfg,h=h,memory=memory,guard=floor))
            dump(folder/'energy.json',compact(energy))
            actual_raw_nodes = (phi+(proposal-control_phi)).astype(np.float32)
            dump(folder/'control_cache.json',dict(
                definition='temporary min(actualPhi_nodes,initial_nodes); only its delta moves physical Phi',
                calibration_nodes=int(np.count_nonzero(control_phi!=phi)),calibration_is_geometry_motion=False))
            del arrays,velocity,jets,graph
            gc.collect()
            def closing_progress(label,row):
                status('CLOSING_'+label,active_round=number,
                       unreachable=int(obs['unreachable_mask'].sum()),closing_elapsed_seconds=row['seconds'])
            newstate,neworacle,newphi,closing = timed('full_closing',lambda:close_proposal(
                phi,actual_raw_nodes,oracle,folder/'closing',progress=closing_progress))
            material_info=dict(status='NOT_EVALUATED',reason='User requested direct iteration without surface validation')
            dump(folder/'material_guard.json',material_info)
            transfer = timed('closing_memory_transport',lambda:closing_transfer(
                memory,oracle,neworacle,phi,actual_raw_nodes,newphi))
            dump(folder/'closing_memory_transfer.json',compact(transfer))
            memory.retire(newphi)
            new_obs,new_report = timed('current_collision',lambda:observe(newstate,neworacle,
                folder/'observation',seed=INITIAL_SEED+number,count=cfg['sampling_count'],persist=False,
                batch_size=cfg['collision_batch_size'],compact=cfg['collision_gpu_compact'],
                progress=lambda row:status('COLLISION',active_round=number,**row)))
            current_volume = None
            row = dict(round=number,unreachable=new_report['unreachable'],
                confirmed=new_report['confirmed_unreachable'],unknown=new_report['uncertain'],
                no_axis=new_report['no_eligible_axis'],head_valid=new_report['head_valid_by_erosion_construction'],
                elapsed_seconds=time.perf_counter()-iteration,closing_seconds=timings['full_closing'],
                collision_seconds=new_report['collision_seconds'],kernel_count=len(kernels),
                growth_substeps=energy['transport']['substeps'],minimum_growth_fraction=energy['minimum_growth_fraction'],
                volume_estimate_mm3=current_volume,volume_change_percent=None,
                volume_points=0,volume_scope='Not evaluated in direct iteration experiment',
                status='DIAGNOSTIC_ONLY',accepted=False,material_guard_passed=None,timings=timings,closing_cache_reused_for_collision=True,
                closing_implementation=cfg['closing_implementation'],
                distance_cache_rebuilt_for_collision=False,
                source_root_correction=closing.get('source_root_correction',{}),r_band_offset_correction=closing.get('r_band_offset_correction',{}))
            # Matching diagnostic state only; it is not an accepted production round.
            phi,state,oracle,obs,report = newphi,newstate,neworacle,new_obs,new_report
            completed = number
            rows.append(row)
            t = time.perf_counter()
            storage = store.commit(number,state,oracle,phi,memory,obs,snapshot_metadata(),
                                   reason=('user_pause' if pause.requested else
                                           'comparison_anchor' if number==args.anchor_round else None))
            timings['checkpoint_write'] = time.perf_counter()-t
            row['elapsed_seconds'] = time.perf_counter()-iteration
            row['storage'] = storage
            dump(folder/'storage.json',storage)
            dump(folder/'timing.json',timings)
            dump(folder/'commit.json',row)
            dump(PUB/'rounds.json',rows)
            status('RUNNING',unreachable=row['unreachable'])
            print('DIAGNOSTIC_COMMITTED',json.dumps(row),flush=True)
            finish_result = trajectory_hook(number,state,oracle,phi,memory,obs,report,rows,store,metadata=snapshot_metadata())
            del field,kernels,proposal,actual_raw_nodes,control_phi,requests,load_obs,pressure
            gc.collect()
            if pause.requested or finish_result is not None:
                break
        if pause.requested:
            terminal_status,reason = 'USER_PAUSED','user_pause'
        elif not obs['unreachable_mask'].any():
            terminal_status,reason = 'PRIMARY_QUERY_CLEAR','primary_query_clear'
        else:
            terminal_status,reason = 'ROUND_LIMIT','round_limit'
        terminal_status=('USER_PAUSED' if pause.requested else 'EXPERIMENTAL_QUERY_CLEAR_UNAUDITED' if not obs['unreachable_mask'].any() else 'EXPERIMENTAL_ROUND_LIMIT_UNAUDITED')
        if finish_result is not None:terminal_status='SINGLE_CHECK_CLEAR'
        reason='from_zero_experimental_trajectory'
        terminal_storage = store.commit(completed,state,oracle,phi,memory,obs,
                                        snapshot_metadata(),reason=reason)
        final = dict(status=terminal_status,completed_rounds=completed,diagnostic_only=True,accepted=False,material_guard_passed=None,
            unreachable=0 if finish_result is not None else int(obs['unreachable_mask'].sum()),unknown=0 if finish_result is not None else int(obs['uncertain_mask'].sum()),
            seconds=time.perf_counter()-started,trajectory_seconds=previous_seconds+time.perf_counter()-started,
            checkpoint=terminal_storage,pause_signal=pause.signal,
            scope='finite current sample/tool protocol; zero physical shaft-holder tolerance; no history queries')
        final.update(finishing_result=finish_result,acceptance='One current80000 check including permitted axis completion; no repeated seeds or post-clear checks',
                     accepted=finish_result is not None or not obs['unreachable_mask'].any(),accepted_for_production=False,
                     checkpoint_role='Untouched growth baseline, not the finishing geometry' if finish_result is not None else 'Current growth geometry')
        dump(PUB/'final.json',final)
        status(terminal_status,**{k:v for k,v in final.items() if k not in ['status','completed_rounds']})
        return final
    except Exception as exc:
        # Memory may have changed in place mid-step. Never checkpoint this mixture.
        try:
            recovery = str(store.latest_path(verify=True))
        except FileNotFoundError:
            recovery = None
        error = dict(status='FAILED_STAGE',completed_rounds=completed,active_round=active_number,
            error=str(exc),traceback=traceback.format_exc(),seconds=time.perf_counter()-started,
            last_complete_checkpoint=recovery,
            recovery_policy='resume complete keyframe; partially updated memory was not checkpointed')
        dump(PUB/'final.json',error)
        status('FAILED_STAGE',error=str(exc),last_complete_checkpoint=recovery)
        print(error['traceback'],flush=True)
        raise
    finally:
        for signum,handler in previous_handlers.items():
            signal.signal(signum,handler)
        lock.close()


if __name__=='__main__':
    main()
