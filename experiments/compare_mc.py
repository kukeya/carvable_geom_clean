"""Paired three-update trajectories. Reuse frozen seeds, never intermediate outcomes."""
import argparse
from contextlib import contextmanager
import fcntl
import functools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from ..core import RuntimeContext, SolverConfig, solve
from .runner import GOLD, ROOT, gpu_state, now
from .observers import ReleaseObserver, save, sha

OUT = ROOT / 'refactor_workspace/deterministic_mc'
MODELS = ('thingi10k_423069', 'thingi10k_41493')


class SeededContext(RuntimeContext):
    def initialize_geometry(self, mesh):
        import numpy as np
        # A fresh G0 observation is formed independently on each GPU.
        self.source.mkdir()
        shutil.copyfile(mesh, self.source/mesh.name)
        shutil.copytree(mesh.parent/'seed', self.source/'seed',copy_function=shutil.copyfile)
        cfg = self.source / 'input.json'
        data = json.loads((mesh.parent/'input.json').read_text())
        seed = self.source / 'seed'
        data.update(source_normalized_model=str(self.source/'normalized.off'), source_seed=str(seed))
        save(cfg, data)
        self.audit['input_sha256'] = sha(mesh)
        assert self.audit['input_sha256'] == data['original_mesh_sha256']
        self.worker.bind(np.load(seed/'exact_nodal256/signed_D256.npy', mmap_mode='r'))
        return seed


class Trace(ReleaseObserver):
    def __init__(self, ctx, dest, ref, arm):
        super().__init__(ctx, dest, ref)
        self.arm = arm
        self.folder = dest/'arrays'
        self.folder.mkdir()
        self.step = 0
        self.calls = []
        self.snapshots = []
        self.timing = []
        self.clock = ctx.profile

    def barrier(self, stage):
        dev = self.context.device
        (self.dest/stage).touch()
        peer = self.dest.parent/f'gpu{1-dev}'
        start = time.monotonic()
        while not (peer/stage).exists():
            if (peer/'error.txt').exists() or time.monotonic()-start > 300:
                raise RuntimeError('peer did not reach '+stage)
            time.sleep(.05)

    def snap(self, label, **items):
        import numpy as np
        with self.clock.segment('io_and_debug_s'):
            for k, a in items.items():
                if hasattr(a,'detach'):
                    a = a.detach().cpu().numpy()
                elif hasattr(a,'__cuda_array_interface__'):
                    a = a.get()
                a = np.asarray(a)
                name = f'g{self.step}_{label}_{k}'
                path = self.folder/(name+'.npy')
                if path.exists() or a.dtype.hasobject:
                    raise ValueError(name)
                np.save(path, a, allow_pickle=False)
                self.snapshots.append(name)

    def measure(self, name, fn, *args, **kwargs):
        before = self.clock.times['io_and_debug_s']
        start = self.clock.stamp()
        result = fn(*args, **kwargs)
        dt = self.clock.stamp()-start-(self.clock.times['io_and_debug_s']-before)
        self.timing.append(dict(update=self.step, stage=name, ms=dt*1000))
        return result

    def bind(self, obj, name, label, before=None, after=None):
        old = getattr(obj,name)
        @functools.wraps(old)
        def traced(*a,**kw):
            if before: before(*a,**kw)
            r = self.measure(label, old, *a, **kw)
            if after: after(r)
            return r
        setattr(obj,name,traced)

    def begin_round(self, number):
        if shutil.disk_usage(OUT).free < 30*2**30:
            raise OSError('free space below guard')
        self.step = number
        self.calls.clear()
        self.barrier('ready'+str(number))

    def state(self, s):
        self.snap('80_mesh',vertices=s.mesh.vertices,faces=s.mesh.faces)
        self.snap('81_obs',**{k:v for k,v in s.obs.items() if hasattr(v,'dtype') and not v.dtype.hasobject})
        self.snap('82_memory',**{k:getattr(s.memory,k) for k in ('load','known','bad')})
        self.snap('83_labels',sources=s.obs['confirmed_unreachable_mask'].nonzero()[0])

    def attach_trace(self,s):
        import numpy as np
        import sampler_fast
        self.s = s
        self.snap('00_seed',initial=s.initial,phi=s.phi,band=s.oracle.cache.values,
                  vertices=s.state.V,faces=s.state.F,axes=s.axes)
        self.state(s)
        worker=self.context.worker
        solver=s.solver

        def kernels(tag, values):
            with self.clock.segment('io_and_debug_s'):
                params={name:np.asarray([getattr(k,name) for k in values])
                        for name in ('centre','normal','curvature','radii','tangents','amplitude')}
            self.snap(tag,**params)

        self.bind(solver,'build_kernels','build',after=lambda r:kernels('10_kernels',r[0]))
        self.bind(solver,'compensate','adjust',before=lambda k,g,p,policy:self.snap('11_pressure',p=p),
                  after=lambda r:kernels('12_adjusted',r[0]))
        self.bind(solver,'step','flow',
                  before=lambda a,b,v,*args,**kw:self.snap('13_flow',control=a,speed=v),
                  after=lambda r:self.snap('20_step',flow=r[2]['transported_phi'],maintained=r[0]))
        self.bind(solver,'close_proposal','closing',
                  before=lambda a,b,*args,**kw:self.snap('21_proposal',raw=b),
                  after=lambda r:self.snap('55_closed',V=r[0].V,F=r[0].F,band=r[1].cache.values,phi=r[2]))
        self.bind(worker,'request','worker',before=lambda v:self.snap('22_worker',raw=v),
                  after=lambda r:self.snap('50_result',V=r[0],F=r[1]))
        self.bind(worker,'repair','repair',after=lambda r:self.snap('36_offset',values=r[0]))
        redistance=worker.redistance
        def redist(grid, values, coords,*a):
            tag='40_protected' if self.calls else '30_source'
            self.snap(tag,coords=coords,values=values)
            out=self.measure(tag,redistance,grid,values,coords,*a)
            self.snap(tag+'_redist',field=out)
            return out
        worker.redistance=redist
        extract=worker.extract
        if self.arm=='native':
            worker.ready['meshing']='original-fvdb'
        def mesh(grid,coords,field):
            label=('31_source_mc','41_final_mc')[len(self.calls)]
            self.calls.append(label)
            if self.arm=='native':
                result=self.measure(label,grid.marching_cubes,field)
            else:
                result=self.measure(label,extract,grid,coords,field)
            v,f,keys=result
            self.snap(label,keys=keys,faces=f,vertices=v)
            return result
        worker.extract=mesh
        self.bind(sampler_fast,'sample_mesh','sampler',
            before=lambda m,count,seed,*a,**kw:self.snap('60_sampling',v=m.vertices,f=m.faces,seed=seed),
            after=lambda r:self.snap('70_sites',positions=r[0],triangles=r[1]))
        self.bind(solver,'observe','observe')
        original=s.save
        def save_state(*a,**kw):
            original(*a,**kw)
            if self.calls!=['31_source_mc','41_final_mc']:
                raise RuntimeError('two mesh calls required')
            self.state(s)
        s.save=save_state

    def prefix(self,history):
        super().prefix(history)
        save(self.dest/'stages.json',self.snapshots)
        save(self.dest/'timings.json',self.timing)


def child(args, folder):
    import traceback
    dev=args.device
    dest=folder/f'gpu{dev}'
    dest.mkdir()
    try:
        with Path('/dev/shm',f'carvable_geom_gpu{dev}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu=gpu_state(dev)
            cfg=SolverConfig()
            ref=GOLD/args.model
            audit=dict(start=now(),device_info=gpu,arm=args.arm,reference_sha256=sha(ref/'manifest.json'),
                       sources={str(p.relative_to(ROOT)):sha(p)for p in (ROOT/'carvable_geom_clean').rglob('*.py')})
            with SeededContext(cfg,dev,args.model,'release') as ctx:
                tracer=Trace(ctx,dest,ref,args.arm)
                result=solve(ctx,ref/'input/normalized.off',tracer,check_rounds=3)
                audit.update(ctx.audit,profile=ctx.profile.report(),status=result['status'],end=now())
                assert ctx.worker.requests==3 and all(x['exact'] for x in audit['seed_checks'].values())
                save(dest/'receipt.json',audit)
    except BaseException:
        (dest/'error.txt').write_text(traceback.format_exc())
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch',required=True)
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--arm',choices=('native','fp64'))
    p.add_argument('--device',type=int,choices=[0,1])
    args=p.parse_args()
    if not args.batch.isalnum():raise ValueError('batch identifier must be alphanumeric')
    batch=OUT/args.batch
    if args.device is not None:
        return child(args,batch/args.model/args.arm)
    batch.mkdir()
    # Reverse order on the second model to avoid systematically favoring one arm.
    plan=[(MODELS[0],'fp64'),(MODELS[1],'native'),(MODELS[1],'fp64'),(MODELS[0],'native')]
    if args.arm is not None:
        plan=[pair for pair in plan if pair[1]==args.arm]
    if args.model is not None:
        plan=[pair for pair in plan if pair[0]==args.model]
    save(batch/'plan.json',plan)
    for model,arm in plan:
        if shutil.disk_usage(OUT).free<30*2**30:raise OSError('low disk')
        folder=batch/model/arm
        folder.mkdir(parents=True)
        jobs=[]
        print(now(),model,arm,flush=True)
        for dev in (0,1):
            with (folder/f'gpu{dev}.log').open('x') as f:
                cmd=[sys.executable,'-Bu','-m','carvable_geom_clean.experiments.compare_mc',
                     '--batch',args.batch,'--model',model,'--arm',arm,'--device',str(dev)]
                jobs.append(subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                                             env=dict(os.environ,PYTHONHASHSEED='0')))
        codes=[job.wait() for job in jobs]
        save(folder/'exit.json',codes)
        if any(codes):raise SystemExit(codes)
        time.sleep(2)
    print(now(),'finished',flush=True)

if __name__=='__main__':
    main()
