"""Private growth, current-sample checks and finite finishing loop."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from acceptance import counts
from dual_plateau import DualPlateauGate
from detector import PlateauPolicy
H = 2 / 255


class Session:
    def __init__(self, solver, args, source, out, work, info, floor_z, fixture, case, root):
        self.solver, self.args, self.source, self.out, self.work = solver, args, source, out, work
        self.info, self.floor_z, self.fixture, self.case, self.root = info, floor_z, fixture, case, root
        self.history = []
        self.window = DualPlateauGate(PlateauPolicy(**json.loads((case/'plateau_policy.json').read_text())))
        failures=self.out/'attempted_relief.json'
        self.rejected = {tuple(entry) for entry in json.loads(failures.read_text())} if args.resume and failures.exists() else set()
        self.started = time.perf_counter()
        self.event = 0
        self.round = None

    def dump(self, name, value):
        self.solver.dump(self.out/name, value)

    def status(self, stage, **values):
        self.dump('progress.json', dict(stage=stage, round=self.round, updated=time.time(), pid=os.getpid(),
                                             growth_limit=getattr(self,'end',self.args.limit), **values))

    def failure(self, error):
        self.dump('failure.json', dict(error=str(error), round=self.round, traceback=traceback.format_exc()))
        self.status('FAILED_STAGE', error=str(error))

    def install(self, client):
        from latency_adapter import install as native
        from closing import install as closing
        from fast_observe import install as fast
        from extraction import extract_C
        from thin_store import install_observation_output
        from gpu_transfer import transfer
        from flow_flat import step
        import complete_observe
        import mesh_observe
        native()
        closing(self.solver, client)
        install_observation_output(self.solver, self.out, self.info)
        fast(self.solver, self.out)
        self.solver.closing_transfer = transfer
        self.solver.step = step
        complete_observe.extract_C = mesh_observe.extract_C = extract_C
        if self.fixture:
            import base_domain
            base_domain.OUT = self.out
            base_domain.install(self.solver, self.out)
            self.fixture_info = base_domain.INFO
            self.top = base_domain.TOP
        else:
            from batched_query import batched_scene
            self.solver.observe = self.model_observer(complete_observe, batched_scene)
            self.top = self.floor_z
            self.fixture_info = None
        from accelerated_growth import install_operators
        install_operators(self.solver)
        self.extract = complete_observe.extract_C
        self.dump('case.json', dict(model=self.info['model'], name=self.info['name'],
                                   fixture=self.fixture_info, checkpoint_source=str(self.source),
                                   replay_finish=self.args.replay_finish, fresh=self.args.fresh_ancestry, growth_limit=self.args.limit,
                                   local_finish_sampling=self.args.local_finish_sampling))

    @staticmethod
    def model_observer(observe, batched_scene):
        observe.HybridScene = batched_scene(observe.HybridScene, 2048)
        sample = observe.sample_mesh
        observe.sample_mesh = lambda mesh, count, seed, min_z, **kw: sample(mesh,count,seed,min_z-.001+H,**kw)
        def wrapped(*args, **kwargs):
            obs, report = observe.observe(*args, **kwargs)
            obs['base_shadow_mask'] = np.zeros(len(obs['points']), bool)
            return obs, report
        return wrapped

    def load(self):
        from restore import load
        from thin_store import ThinStore, MESHES
        from tool_geometry import ToolGeometry
        from base_domain import LAST
        self.MESHES, self.LAST = MESHES, LAST
        self.store = ThinStore(self.work/'outputs/checkpoints')
        self.axes = ToolGeometry().directions
        self.stock = np.load(self.work/'seed/exact_nodal256/signed_D256.npy', mmap_mode='r')
        self.floor = self.solver.Floor(self.floor_z, 256)
        self.initial = self.floor.project(np.load(self.work/'seed/sdf_grid.npy'), 'initial')
        self.raw = trimesh.load_mesh(self.info['source_normalized_model'], process=False)
        self.probes = np.vstack([self.raw.vertices, self.raw.triangles_center])
        stem = self.source/'restart'/f'iter_{self.args.checkpoint_round:06d}'
        if self.args.fresh:
            reference={'rows':[]}
            self.cfg=self.solver.configuration(max(1,self.args.limit if self.args.limit is not None else 200))
        else:
            if self.args.resume:
                latest=json.loads((self.out/'checkpoint.json').read_text())
                stem=self.out/latest['path']
            reference=json.loads(stem.with_suffix('.json').read_text())['metadata']['metadata']
            self.cfg=reference['config']
        self.cfg['limit']=self.args.limit if self.args.limit is not None else self.cfg['limit']
        if self.cfg['sampling_count'] != 80000 or not np.isclose(self.cfg['tool']['scale'],1/30):
            raise ValueError('Unsupported checkpoint tool or sampling protocol')
        if self.args.resume:
            latest = json.loads((self.out/'checkpoint.json').read_text())
            self.history = json.loads((self.out/'history.json').read_text())[:latest['history_length']]
            self.event = max([latest['event']] + [
                int(p.stem.rsplit('_',1)[-1]) for p in (self.out/'views').glob('check_*.json')])
            self.store.done = {r['round']:r for r in json.loads((self.out/'frames.json').read_text())}
            stem = self.out/latest['path']
        initialized = time.perf_counter()
        if self.args.fresh:
            self.round=0
            self.status('INITIALIZING')
            result = self.solver.initialize(self.cfg, self.work/'iter_000/observation', initial_phi=self.initial, persist=False)
            self.state, self.oracle, self.phi, self.obs = (result[k] for k in ['state','oracle','phi','observation'])
            self.memory = self.solver.EulerianMemory(self.phi.shape,H,[-1]*3,self.cfg['flat_budget'],
                                     gain=self.cfg['pressure_gain'],band_cells=self.cfg['memory_band_cells'])
            from band_cache import BandCache
            if not hasattr(self.oracle.cache,'cap'):
                exact=self.oracle.cache
                self.oracle.cache=BandCache(self.oracle,self.memory.band)
                self.oracle.cache.values[:]=np.clip(exact.values,-self.oracle.cache.cap,self.oracle.cache.cap)
                self.oracle.cache.certificate=dict(method='exact seed distances with a bounded storage band',
                                                    cap=self.oracle.cache.cap)
            self.round = 0
        else:
            result = load(stem)
            self.state, self.oracle, self.phi, self.memory, self.obs = (result[k] for k in ['state','oracle','phi','memory','observation'])
            self.round = result['round']
        self.obs.setdefault('base_shadow_mask', np.zeros(len(self.obs['points']),bool))
        self.mesh = self.extract(self.phi)
        self.LAST['mesh'] = self.mesh
        for row in self.history:
            if row.get('reset_window'):
                self.reset_window()
            if row.get('window'):
                self.window.observe(row['window'])
        if not self.history:
            history = reference['rows'][:-1] if not self.args.fresh else []
            if self.fixture and not self.args.fresh:
                frames = json.loads((self.source/'frames.json').read_text())
                history = [dict(round=r['round'],unreachable=r['model_bad'],
                                model_count=r['model_count'],unknown=r['unknown']) for r in frames if r['round']<self.round]
            for row in history:
                entry=dict(round=row['round'],bad=row['unreachable'],unknown=row['unknown'],count=row.get('model_count',80000))
                self.window.observe(entry)
                self.history.append(dict(window=entry, imported=True))
            self.save('initial' if self.args.fresh else 'input_checkpoint', time.perf_counter()-initialized if self.args.fresh else 0.)
        self.prior_axes = None
        if 'selected_axis' in self.obs:
            valid=np.isfinite(self.obs['selected_axis']).all(1)&~self.obs['unreachable_mask']&~self.obs['base_shadow_mask']
            self.prior_axes=(self.obs['points'][valid],self.obs['selected_axis'][valid])

    def reset_window(self):
        self.window = DualPlateauGate(self.window.policy)

    def scene(self, mesh):
        from solid_backend import SolidScene
        from clip_surface import clip_above
        if self.fixture:
            from plane_geometry import PLANE_TOL
            v,f,_ = clip_above(mesh.vertices,mesh.faces,self.top+PLANE_TOL)
            return SolidScene(v,f)
        return SolidScene(mesh.vertices,mesh.faces)

    def save(self, stage, seconds, **data):
        from array_bundle import write_bundle
        self.event += 1
        n = self.event
        meshfile=f'frames/check_{n:04d}.ply'
        viewfile=f'views/check_{n:04d}'
        self.mesh.export(self.out/meshfile)
        flag = np.where(self.obs['uncertain_mask'],2,self.obs['unreachable_mask']).astype('u1')
        shadow = self.obs['base_shadow_mask']
        selected = self.obs.get('selected_axis', np.full_like(self.obs['points'],np.nan)).copy()
        ids = (flag==0)&~np.isfinite(selected).all(1)
        selected[ids] = self.axes[self.obs['best_direction'][ids]]
        from scipy.spatial import cKDTree
        authorized=selected[flag==0]
        if len(authorized) and np.max(cKDTree(self.axes).query(authorized)[0])>1e-6: raise ValueError('off-table growth witness')
        if not np.isfinite(selected[(flag==0)&~shadow]).all():
            raise ValueError('Missing model pose')
        record=dict(event=n,round=self.round,stage=stage,seconds=seconds,model=meshfile,
                    view=viewfile+'.json',counts=counts(self.obs),**data)
        write_bundle(self.out/viewfile,dict(points=self.obs['points'],centres=self.obs['witnesses'],
                     base_shadow_mask=shadow.astype('u1'),status=flag,selected_axis=selected),record)
        self.history.append(record)
        # Checkpoints use a unique sequence number while retaining the growth
        # round in the restoration metadata.
        self.MESHES[n] = self.mesh
        row = dict(round=self.round,unreachable=int(flag.astype(bool).sum()),unknown=int((flag==2).sum()))
        meta=dict(config=self.cfg,rows=[row],observation_report=record)
        stored = self.store.commit(n,self.state,self.oracle,self.phi,self.memory,self.obs,meta)
        self.dump('history.json',self.history)
        self.dump('checkpoint.json',dict(path=str(Path(stored['path']).relative_to(self.out)),
                                         event=n,history_length=len(self.history)))
        # Only this new campaign's superseded private resume bundles are rotated.
        if n>3:
            for ext in ('json','bin'):
                (self.out/'restart'/f'iter_{n-2:06d}.{ext}').unlink(missing_ok=True)
        self.status('COMMITTED', event=n, committed_stage=stage, counts=record['counts'])

    def observe(self, state, oracle):
        from thin_store import MESHES
        obs, report = self.solver.observe(state,oracle,self.work/f'iter_{self.event+1:06d}'/'observation',
                                         seed=self.solver.INITIAL_SEED+self.round,count=80000,persist=False)
        return MESHES.pop(self.event+1),obs,report

    def rebuild_D(self, values):
        from array_bundle import derive_phi
        from band_cache import BandCache
        from construction_state import ContinuousClosingState
        from extraction import extract_C
        from implicit_collision import ImplicitClosingOracle
        dmesh = extract_C(values)
        new = ContinuousClosingState((dmesh.vertices,dmesh.faces),self.state.Rclose,scale=self.state.scale,backend='gpu')
        oracle = ImplicitClosingOracle(new,floor_z=self.floor_z)
        oracle.cache = BandCache(oracle, self.memory.band)
        oracle.cache.complete()
        return new, oracle, derive_phi(oracle.cache.values,self.state.Rclose,self.floor_z,H)

    @staticmethod
    def profile_stage(name):
        from contextlib import nullcontext
        return nullcontext()

    def grow(self, ordinary=None, patch=None):
        from base_domain import LAST
        from finish_with_base_field import extend_basal_field
        tick = time.perf_counter()
        self.status('GROWTH')
        cfg=self.cfg
        with self.profile_stage('T_growth_kernel'):
            control=np.minimum(self.phi,self.initial)
            field=self.solver.GridState(control,[-1]*3,[1]*3)
            ids=np.flatnonzero(self.obs['confirmed_unreachable_mask'] if ordinary is None else ordinary)
            if len(ids):
                known=np.flatnonzero(~self.obs['uncertain_mask'])
                load=dict(points=self.obs['points'][known],normals=self.obs['normals'][known],
                          unreachable_mask=np.isin(known, ids))
                policy=self.solver.KernelPolicy(**{k:cfg['kernel_policy'][k] for k in ['ell','theta_g','g_max']})
                graph=self.solver.get_surface_graph(field)
                kernels,build=self.solver.build_kernels(field,self.solver.LocalJetCache(field),
                                     self.obs['points'][ids],cfg['kernel_policy']['d_task'],policy)
                if len(kernels)!=len(ids) or build.get('requires_candidate_rejection'):
                    raise RuntimeError('Growth sources could not all be represented')
                pressure,_=self.memory.refresh(field,graph,load,kernels,np.searchsorted(known,ids),cfg['observation_radius_cells']*H)
                kernels,_=self.solver.compensate(kernels,graph,pressure,policy)
                velocity,_=self.solver.extend_velocity(field,kernels,alpha=cfg['alpha'],total_time=cfg['macro_time'])
            else:
                velocity=np.zeros_like(self.phi)
            proposal,energy,_=self.solver.step(control,self.initial,velocity,cfg,h=H,memory=self.memory,guard=self.floor)
            raw=(self.phi+(proposal-control)).astype(np.float32)
            grounded=patch is not None and bool(np.any(patch))
            if grounded:
                levels=-1+np.arange(256)*H
                k=int(np.searchsorted(levels,self.top+H,'right')-1)
                raw=extend_basal_field(raw, levels, k, self.top-H)
        new, oracle, phi, close = self.solver.close_proposal(self.phi,raw,self.oracle,self.work/f'closing_{self.event+1:06d}')
        if grounded:
            R=self.state.Rclose
            k=int(np.searchsorted(levels,self.top+R+H))
            new,oracle,phi=self.rebuild_D(extend_basal_field(oracle.cache.values, levels,k,self.top-2*R))
        with self.profile_stage('T_growth_kernel'):
            self.solver.closing_transfer(self.memory,self.oracle,oracle,self.phi,raw,phi)
            self.memory.retire(phi)
        self.round+=1
        self.mesh,self.obs,report=self.observe(new,oracle)
        LAST['mesh']=self.mesh
        self.state,self.oracle,self.phi=new,oracle,phi
        self.save('ground_fill' if grounded else 'growth',time.perf_counter()-tick,
                  sources=len(ids),ground_faces=int(patch.sum()) if grounded else 0,
                  closing_seconds=close['seconds'],collision_seconds=report['collision_seconds'],
                  reset_window=ordinary is not None)

    def model_clear(self):
        current=counts(self.obs)
        return current['model_bad']==current['model_unknown']==0 and current['model_count']>0

    def stop(self, status):
        result=dict(status=status,round=self.round,growth_limit=self.end,seconds=time.perf_counter()-self.started,
                    **counts(self.obs),event=self.event)
        self.dump('final.json',result)
        self.status(status, **counts(self.obs))

