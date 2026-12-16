"""Single-process diagnostic. Exclusive host ranges and asynchronous CUPTI activity."""
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from contextlib import contextmanager
import numpy as np
import torch
from threadpoolctl import threadpool_info
from .runner import GOLD, gpu_state
from .compare_mc import SeededContext
from .observers import NullObserver, save, sha
from ..core import SolverConfig, solve

DATA=[]
ROUND=0
OUT=Path(sys.argv[1]).resolve()
MODEL='thingi10k_423069'
REF=GOLD/MODEL
OMP=int(os.environ['OMP_NUM_THREADS'])

@contextmanager
def span(label):
    torch.cuda.nvtx.range_push(f"diag|{ROUND}|{label}")
    a=time.perf_counter_ns()
    cpu=time.process_time_ns()
    try:
        yield
    finally:
        DATA.append((ROUND,label,a,time.perf_counter_ns(),time.process_time_ns()-cpu))
        torch.cuda.nvtx.range_pop()

def wrap(obj,key,label):
    original=getattr(obj,key)
    @functools.wraps(original)
    def run(*args,**kwargs):
        name=label if isinstance(label,str) else label(*args,**kwargs)
        with span(name):
            return original(*args,**kwargs)
    setattr(obj,key,run)

def fingerprint(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(str((a.dtype.str,a.shape)).encode())
    h.update(a.view('u1'))
    return h.hexdigest()

def pools():
    assert int(os.environ['OMP_NUM_THREADS'])==OMP
    import numba
    return dict(omp=OMP,torch=torch.get_num_threads(),numba=numba.get_num_threads(),
                igl=os.environ.get('IGL_NUM_THREADS'),libs=threadpool_info())

class Observer(NullObserver):
    debug=True
    def __init__(self,ctx):
        super().__init__(ctx)
        self.hashes={}

    def attach_trace(self,s):
        import solid_backend,complete_observe,flow_flat,warm_inverted
        self.session=s
        self.pool=pools()
        self.frame(0,s.mesh,None)
        for name,label in [('build_kernels','kernels'),('get_surface_graph','graph'),
                           ('compensate','compensate'),('extend_velocity','velocity'),
                           ('step','step'),('closing_transfer','transfer')]:
            wrap(s.solver,name,label)
        wrap(s.memory,'refresh','pressure')
        wrap(s.memory,'retire','retire')
        wrap(s.solver.LocalJetCache,'geometry','jets')
        wrap(warm_inverted.Inverted,'__call__','splat')
        wrap(flow_flat,'advance_cumulative','advance')
        wrap(flow_flat,'maintain_distance','distance')
        wrap(complete_observe,'HybridScene','scene')
        wrap(complete_observe,'search','search')
        wrap(complete_observe,'candidate_order','order')
        wrap(type(s.state),'_query','mapping')
        wrap(solid_backend.SolidScene,'query',lambda self,c,d,*a,**kw:
             'hits' if a or kw.get('hit_faces') is not None else 'full')
        wrap(self.context.rays.scene,'query','ray')
        # Child modules cannot mask parent exclusive accounting in the NVTX trace.
        wrap(s,'observe','observe')
        wrap(s,'grow','round')

    def begin_round(self,number):
        global ROUND
        ROUND=number

    def frame(self,n,mesh,entry):
        s=self.session
        with span('hash'):
            arrays=dict(phi=s.phi,band=s.oracle.cache.values,v=mesh.vertices,f=mesh.faces,
                        dv=s.state.V,df=s.state.F)
            arrays.update({k:v for k,v in s.obs.items() if hasattr(v,'dtype') and not v.dtype.hasobject})
            self.hashes[n]={k:fingerprint(v) for k,v in arrays.items()}

def step0(ctx):
    global ROUND
    ROUND=4
    sys.path[:0]=[str(ctx.runtime),str(ctx.runtime/'step0/src'),str(ctx.runtime/'orchestration')]
    import step0.prepare as prep
    from fogas_finish import d_boolean as db,exact_geometry as ex
    for key in ('load_case','build_zero_surface','build_dual_shells','sampling_surface','sample_voronoi',
                'projected_contacts','TwoStageDetector','_record_verdicts','_nominal_material_demand','generate_proxy'):
        wrap(prep,key,key)
    wrap(db,'_audit_monotonicity','monotonicity')
    wrap(db,'sanitize_boolean_mesh','cleanup')
    wrap(db._cgal(),'mesh_boolean','cgal_union')
    wrap(ex,'boolean_union_D','boolean')
    wrap(ex.ExactDQuery,'_reference','reference')
    timings={}
    orig=prep.prepare_machining_D
    def report(*a,**kw):
        with span('prepare_D'):
            r=orig(*a,**kw)
        timings.update(r[4])
        return r
    prep.prepare_machining_D=report
    platform=ctx.root/'diag_platform'
    ck=ctx.root/'same/growth/restart/iter_000053.json'
    with span('step0'),ctx.profile.stage('T_step0'):
        prep.prepare(MODEL,ck,platform,ctx.source/'normalized.off')
    return platform,timings

def main():
    import subprocess
    assert OMP in (2,8,16) and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    # Seed service imports CUDA before Torch. Resolve the torch wheel CUPTI first.
    import sysconfig
    cupti=Path(sysconfig.get_path("purelib"))/"nvidia/cuda_cupti/lib/libcupti.so.12"
    os.environ["LD_PRELOAD"]=str(cupti)+":"+os.environ.get("LD_PRELOAD","")
    with Path('/dev/shm/carvable_geom_gpu0.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=gpu_state(0)
        (OUT/'ps.txt').write_text(subprocess.check_output(['ps','aux','--sort=-%cpu'],text=True)[:3000])
        with SeededContext(SolverConfig(),0,MODEL,'benchmark') as ctx:
            # Warmup must use the ordinary synthetic seed builder.
            from ..core import RuntimeContext
            ctx.initialize_geometry=RuntimeContext.initialize_geometry.__get__(ctx)
            ctx.warmup(solve,NullObserver,enable_nvtx=True)
            del ctx.initialize_geometry
            snap=ctx.root/'same/growth'
            (snap/'restart').mkdir(parents=True)
            for p in ['base.json','restart/iter_000053.json','restart/iter_000053.bin']:
                shutil.copyfile(REF/'growth'/p,snap/p)
            obs=Observer(ctx)
            print('warmup complete',OMP,flush=True)
            torch.cuda.cudart().cudaProfilerStart()
            solve(ctx,REF/'input/normalized.off',obs,check_rounds=3)
            assert ctx.history[-1]['round']==3
            save(OUT/'growth.json',dict(gpu=gpu,config=ctx.config.config_sha256(),pools=obs.pool,
                  hashes=obs.hashes,counts=[x['counts'] for x in ctx.history],profile=ctx.profile.report()))
            save(OUT/'ranges.json',DATA)
            print('growth complete',ctx.profile.rounds,flush=True)
            platform,timing=step0(ctx)
            torch.cuda.cudart().cudaProfilerStop()
            save(OUT/'ranges.json',DATA)
            files=['archive/D0.npz','archive/baseline_registrations.npz','C0.npz']
            def hashes(folder):
                result={}
                for f in files:
                    with np.load(folder/f,allow_pickle=False) as z:
                        result[f]={key:fingerprint(z[key])for key in z.files}
                return result
            h=hashes(platform)
            original=hashes(REF/'step0')
            save(OUT/'step0.json',dict(pools=pools(),timing=timing,hashes=h,reference=original,
                checkpoint=sha(snap/'restart/iter_000053.bin'),
                total=ctx.profile.times['T_step0'],report=json.loads((platform/'archive/acceptance_report.json').read_text())))
            print('step0 complete',ctx.profile.times['T_step0'],h==original,flush=True)

if __name__=='__main__':
    main()
