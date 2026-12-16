"""Launch exactly the frozen three-case set, with one session per card at a time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from .runner import ROOT,GOLD,OUT
from .observers import save,sha

def run_entry(action,model,gpu,batch,log):
    cmd=[sys.executable,'-Bu','-m','carvable_geom_clean.experiments.'+action,'--model',model,'--gpu',str(gpu)]
    if action=='runner':cmd.extend(['--batch',batch,'--mode','release'])
    with log.open('x')as f:
        return subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT).returncode

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',required=True)
    ap.add_argument('--adopt',type=Path,help='JSON mapping model names to already launched release batches and PIDs')
    args=ap.parse_args()
    folder=OUT/args.batch
    if folder.resolve().parent!=OUT.resolve():raise ValueError('expected new batch directory')
    folder.mkdir()
    refs=json.loads((GOLD/'index.json').read_text())['models']
    models=[r['model']for r in sorted(refs,key=lambda x:-x['growth_rounds'])]
    assert len(models)==3
    live=json.loads(args.adopt.read_text()) if args.adopt else {}
    def wait_or_run(model,gpu):
        if model not in live:
            return run_entry('runner',model,gpu,args.batch,folder/(model+'.log'))
        row=live[model]
        origin=OUT/row['batch']/model
        if origin.resolve().parent.parent!=OUT.resolve():raise ValueError('invalid run')
        assert row['gpu']==gpu
        (folder/model).symlink_to(Path('..')/row['batch']/model,target_is_directory=True)
        while Path('/proc/%d'%row['pid']).is_dir():
            if shutil.disk_usage(ROOT).free<30*2**30:raise SystemExit('storage guard')
            time.sleep(5)
        report=origin/'receipt.json'
        return int(not report.exists() or json.loads(report.read_text())['status']=='error')
    def lane(gpu,items):
        codes={}
        for model in items:
            code=wait_or_run(model,gpu)
            codes[model]=code
            save(folder/('lane%d.json'%gpu),codes)
        if gpu==0:
            codes['injection']=run_entry('test_contract',items[-1],gpu,args.batch,folder/'injection.log')
            save(folder/('lane%d.json'%gpu),codes)
        return codes
    save(folder/'plan.json',dict(golden_sha256=sha(GOLD/'index.json'),models=models,adopted=live))
    with ThreadPoolExecutor(max_workers=2)as pool:
        a=pool.submit(lane,1,models[:1])
        b=pool.submit(lane,0,models[1:])
        print(a.result(),b.result(),flush=True)
    return subprocess.run([sys.executable,'-Bu','-m','carvable_geom_clean.experiments.regression','--batch',args.batch],cwd=ROOT).returncode

if __name__=='__main__':
    sys.exit(main())
