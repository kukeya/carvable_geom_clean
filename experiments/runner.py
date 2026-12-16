"""One clean solver session with one explicit device and tool contract."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from ..core import SolverConfig,ToolSpec,RuntimeContext,solve
from .observers import NullObserver,ReleaseObserver,DebugObserver,sha,save

ROOT=Path(__file__).resolve().parents[2]
# Locations only. Solver settings come exclusively from SolverConfig.
GOLD=Path(os.environ.get('CG_GOLDEN', ROOT/'refactor_workspace/golden_baseline')).resolve()
OUT=Path(os.environ.get('CG_OUTPUT', ROOT/'runs/carvable_geom_clean')).resolve()
MODES={'release':ReleaseObserver,'benchmark':NullObserver,'debug':DebugObserver}

def gpu_state(gpu):
    def query(arg):
        return subprocess.check_output(['nvidia-smi','-i',str(gpu),arg,'--format=csv,noheader,nounits'],text=True).strip()
    info=query('--query-gpu=uuid,name,memory.used,utilization.gpu')
    if query('--query-compute-apps=pid') or int(info.split(',')[-2])>64:
        raise RuntimeError('GPU not idle '+info)
    return info

def now():
    return datetime.now(timezone.utc).isoformat()

def run(args):
    if not re.fullmatch('thingi10k_[0-9]+|reference_dragon',args.model):raise ValueError(args.model)
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.batch):raise ValueError('bad batch')
    cfg=SolverConfig(tool=ToolSpec() if args.radius is None else ToolSpec(R=args.radius))
    ref=None if args.mesh else GOLD/args.model
    mesh=args.mesh.resolve() if args.mesh else ref/'input/normalized.off'
    if ref and not (ref/'manifest.json').is_file():raise FileNotFoundError(ref)
    dest=OUT/args.batch/args.model if args.mode!='benchmark' else None
    if dest:
        dest.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest.parent if dest else ROOT).free<30*2**30:raise OSError('storage guard')
    lock_path=Path('/dev/shm')/('carvable_geom_gpu%d.lock'%args.gpu)
    with lock_path.open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=gpu_state(args.gpu)
        if dest:dest.mkdir(parents=True)
        receipt=dict(started=now(),gpu=gpu,config_sha256=cfg.config_sha256(),mode=args.mode,
                     argv=sys.argv,source_sha256={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'carvable_geom_clean').rglob('*.py')})
        try:
            with RuntimeContext(cfg,args.gpu,args.model,args.mode) as ctx:
                try:
                    obs=MODES[args.mode](ctx,dest,ref)
                    result=solve(ctx,mesh,obs,check_rounds=args.check_rounds)
                    receipt.update(status=result['status'],set_b=result['set_b'],v6_rounds=result['rounds'])
                except BaseException:
                    if dest:
                        save(dest/'failed_history.json',ctx.history)
                        if (ctx.root/'handoff.json').exists():
                            for name in ['base.json','tool.json','history.json']:
                                f=ctx.growth/name
                                if f.is_file():shutil.copyfile(f,dest/name)
                            shutil.copytree(ctx.growth/'restart',dest/'restart')
                    raise
                finally:
                    receipt.update(ctx.audit,profile=ctx.profile.report())
        except BaseException as ex:
            receipt.update(status='error',error=repr(ex))
            raise
        finally:
            receipt['ended']=now()
            if dest:save(dest/'receipt.json',receipt)
            print(json.dumps({k:v for k,v in receipt.items() if k in ['status','error','profile','config_sha256']}),flush=True)
    return receipt

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--batch',default='regression')
    ap.add_argument('--mode',choices=MODES,default='release')
    ap.add_argument('--mesh',type=Path)
    ap.add_argument('--radius',type=float)
    ap.add_argument('--check-rounds',type=int,help='Stop after this many updates without Step-0 or V6')
    run(ap.parse_args())
