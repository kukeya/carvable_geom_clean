"""Model timing and post-clock verification, one exclusive GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from ..core import RuntimeContext, SolverConfig, solve
from .runner import GOLD,gpu_state,now
from .observers import NullObserver,ReleaseObserver,save,sha

class Peak:
    def __init__(self,device):
        import pynvml as nv
        self.nv=nv
        nv.nvmlInit()
        self.handle=nv.nvmlDeviceGetHandleByIndex(device)
        self.pid=os.getpid()
        self.done=threading.Event()
        self.peak=self.family=self.samples=0
        self.errors=[]
        self.foreign=set()

    def monitor(self):
        import psutil
        process=psutil.Process()
        while True:
            try:
                pids={p.pid for p in process.children(recursive=True)}|{self.pid}
                usage={p.pid:p.usedGpuMemory or 0 for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)}
                self.peak=max(self.peak,usage.get(self.pid,0))
                self.family=max(self.family,sum(v for k,v in usage.items() if k in pids))
                self.foreign.update(set(usage)-pids)
                self.samples+=1
            except Exception as ex:
                self.errors.append(str(ex))
            if self.done.wait(.05):break

    def start(self):
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.thread=threading.Thread(target=self.monitor,daemon=True)
        self.thread.start()

    def stop(self):
        import torch
        torch.cuda.synchronize()
        self.done.set()
        self.thread.join()
        self.nv.nvmlShutdown()
        return dict(torch_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            torch_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
            nvml_self_gib=self.peak/2**30,nvml_process_tree_gib=self.family/2**30,
            samples=self.samples,errors=self.errors,foreign=sorted(self.foreign))

def counters(pid="self"):
    return {k:int(v)for k,v in [s.split(':') for s in Path(f'/proc/{pid}/io').read_text().splitlines()]}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--nvtx',action='store_true')
    args=ap.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True)
    cfg=SolverConfig()
    ref=GOLD/args.model
    boot=float(os.environ['CG_BOOT'])
    with Path('/dev/shm',f'carvable_geom_gpu{args.gpu}.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=gpu_state(args.gpu)
        ps=subprocess.check_output(['ps','aux','--sort=-%cpu'],text=True)
        (out/'preflight.txt').write_text(gpu+'\n'+'\n'.join(l[:150] for l in ps.splitlines()[:15]))
        peak=Peak(args.gpu)
        ctx=RuntimeContext(cfg,args.gpu,args.model,'benchmark')
        with ctx:
            ctx.warmup(solve,NullObserver,enable_nvtx=args.nvtx)
            clock=ctx.profile
            clock.times['session_cold_startup_s']=clock.stamp()-boot
            with clock.stage('io_and_eval_s'):
                mesh=ctx.root/'normalized.off'
                shutil.copyfile(ref/'input/normalized.off',mesh)
                save(out/'warmup.json',ctx.audit)
            print('Warmup completed',now(),flush=True)
            peak.start()
            processes={'main':os.getpid(), 'seed':ctx.seed_worker.pid,
                       'finishing':ctx.v6_worker._proc.pid}
            before={k:counters(pid) for k,pid in processes.items()}
            try:
                result=solve(ctx,mesh,NullObserver(ctx))
            except BaseException:
                save(out/'failure.json',dict(history=ctx.history,profile=clock.report(),audit=ctx.audit))
                if (ctx.growth/'restart').exists():
                    shutil.copytree(ctx.growth/'restart',out/'restart')
                    if (ctx.growth/'base.json').is_file():shutil.copyfile(ctx.growth/'base.json',out/'base.json')
                raise
            finally:
                after={k:counters(pid) for k,pid in processes.items()}
                memory=peak.stop()
            print('Model done',now(),flush=True)
            with clock.stage('io_and_eval_s'):
                obs=ReleaseObserver(ctx,out,ref)
                obs.seed(ctx.source/'seed')
                obs.final(result)
            delta={name:{key:after[name][key]-v for key,v in first.items()}
                   for name,first in before.items()}
            ctx.audit.update(memory=memory,main_io=delta['main'],process_io=delta,
               optix_cache_path=os.environ['OPTIX_CACHE_PATH'],
               threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','IGL_NUM_THREADS')},
               gpu=gpu,profile=clock.report(),nvtx=args.nvtx,status=result['status'],ended=now())
            save(out/'receipt.json',ctx.audit)
            from .regression import check
            with clock.stage('io_and_eval_s'):
                verdict=check(args.model,out.parent)
            ctx.audit.update(profile=clock.report())
            save(out/'receipt.json',ctx.audit)
            verdict['report_sha256']=sha(out/'receipt.json')
            verdict['new_phase_sum_s']=sum(ctx.audit['profile'][k] for k in (
                'session_cold_startup_s','seed_build_s','growth_total_s',
                'step0_and_v6_s','acceptance_s','io_and_eval_s'))
            save(out/'equivalence.json',verdict)
            from .timing_report import report
            (out/'audit.md').write_text(report(out))
            print(ctx.audit['profile']['solver_s'],verdict['checks'])
if __name__=='__main__':
    main()
