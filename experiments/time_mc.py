"""Replay identical first and second MC inputs on both GPUs. Does not run growth."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import statistics
import numpy as np

from ..core import SolverConfig, RuntimeContext
from .compare_mc import OUT, MODELS
from .runner import gpu_state, now
from .check_mc import table, digest, read
from .observers import save


def replay(ctx, model, step, lane, inputs, result):
    import torch
    import fvdb
    cfg=ctx.config
    def load(name):
        return np.load(inputs/f'g{step}_{name}.npy')
    coords=torch.from_numpy(load('30_source_coords')).cuda()
    fields=[torch.from_numpy(load(name)).cuda() for name in
            ('30_source_values','40_protected_redist_field')]
    mask=torch.zeros((cfg.resolution,)*3,dtype=torch.bool,device='cuda')
    mask[tuple(coords.T)]=True
    grid=fvdb.Grid.from_dense([cfg.resolution]*3,mask=mask,voxel_size=1.,origin=0.,device='cuda')
    assert torch.equal(grid.ijk,coords)
    reference=[(load(tag+'_vertices'),load(tag+'_faces')) for tag in ('31_source_mc','41_final_mc')]
    for pair in range(-6,40):
        for arm in (('native','fp64') if pair%2==0 else ('fp64','native')):
            out=[]
            start=ctx.profile.stamp()
            for field in fields:
                if arm=='native':
                    v,f,_=grid.marching_cubes(field)
                else:
                    v,f,_=ctx.worker.extract(grid,coords,field)
                out.append((v.cpu().numpy().astype(float)*cfg.pitch-1,f.cpu().numpy().astype(np.int64)))
            end=ctx.profile.stamp()
            if pair>=0:
                result.append(dict(model=model,gpu=lane,update=step,pair=pair,arm=arm,ms=1000*(end-start)))
                if arm=='fp64':
                    for (v,f),(rv,rf) in zip(out,reference):
                        if not np.array_equal(v,rv*cfg.pitch-1) or not np.array_equal(f,rf):
                            raise ValueError('replay disagrees with solver result')
            del out,v,f


def worker(base,dev):
    with Path('/dev/shm',f'carvable_geom_gpu{dev}.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=dict(gpu=gpu_state(dev),script=digest(Path(__file__)),started=now())
        times=[]
        with RuntimeContext(SolverConfig(),dev,'benchmark','benchmark') as ctx:
            info.update(ctx.audit)
            for model in MODELS:
                inputs=base/model/'fp64/gpu0/arrays'
                for step in range(1,4):
                    replay(ctx,model,step,dev,inputs,times)
        table(base/f'replay_gpu{dev}.csv',times)
        info.update(ended=now(),timed_calls=len(times),validated_pairs=len(times)//2)
        save(base/f'replay_gpu{dev}.json',info)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',required=True)
    parser.add_argument('--device',type=int,choices=[0,1])
    args=parser.parse_args()
    if not args.batch.isalnum():raise ValueError('batch')
    base=OUT/args.batch
    if args.device is not None:
        return worker(base,args.device)
    for model in MODELS:
        for arm in ['native','fp64']:
            assert read(base/model/arm/'exit.json')==[0,0]
    jobs=[subprocess.Popen([sys.executable,'-Bu','-m','carvable_geom_clean.experiments.time_mc',
                            '--batch',args.batch,'--device',str(i)]) for i in [0,1]]
    assert [job.wait()for job in jobs]==[0,0]
    import csv
    rows=[]
    for i in (0,1):
        with (base/f'replay_gpu{i}.csv').open() as f:
            rows.extend(csv.DictReader(f))
    summary=[]
    for model in MODELS:
        times=[[float(row['ms'])for row in rows if row['model']==model and row['arm']==arm]
               for arm in ('native','fp64')]
        assert len(times[0])==len(times[1])==240
        x,y=map(statistics.mean,times)
        summary.append(dict(model=model,paired_replays=len(times[0]),native_ms=x,fp64_ms=y,
                            overhead_ms=y-x,overhead_pct=100*(y/x-1)))
    print(summary)
    table(base/'replay_summary.csv',summary)

if __name__=='__main__':
    main()
