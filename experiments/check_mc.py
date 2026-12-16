"""Byte-level per-stage verification of the complete three-update prefix on both cards."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import statistics
import numpy as np

from .compare_mc import OUT
from .observers import save
from .runner import GOLD


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def table(path,rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_mesh(folder,step,tag):
    prefix = f'g{step}_{tag}'
    def get(name):
        return np.load(folder/(name+'.npy'), mmap_mode='r')
    keys=get(prefix+'_keys')
    field_prefix=f'g{step}_'+('30_source' if tag=='31_source_mc' else '40_protected')
    field=get(field_prefix+('_values' if tag=='31_source_mc' else '_redist_field')).reshape(-1)
    xyz=get(field_prefix+'_coords')
    vert=get(prefix+'_vertices')
    assert vert.dtype==np.float64 and len(vert)==len(keys)
    assert (keys[:,0]==0).all() and (keys[:,1]>keys[:,2]).all()
    i,j=keys[:,1],keys[:,2]
    a,b=xyz[i].astype(float),xyz[j].astype(float)
    assert (np.abs(a-b).sum(axis=1)==1).all()
    x,y=field[i],field[j]
    assert ((x<0)!=(y<0)).all()
    t=x.astype(float)/(x.astype(float)-y.astype(float))
    t[abs(x-y)<1.e-5]=0
    t[abs(y)<1.e-5]=1
    t[abs(x)<1.e-5]=0
    cpu=a+t[:,None]*(b-a)
    return float(abs(cpu-vert).max(initial=0))


def compare(folder,model,arm):
    base=folder/model/arm
    lanes=[base/f'gpu{k}' for k in (0,1)]
    receipts=[read(p/'receipt.json') for p in lanes]
    assert read(base/'exit.json')==[0,0]
    for name in ['config_sha256','effective_growth','input_sha256','seed_sha256',
                 'reference_sha256','runtime_manifest','memory_kernel','native','sources']:
        assert receipts[0][name]==receipts[1][name],name
    assert receipts[0]['sources']['carvable_geom_clean/runtime/meshing.py']==digest(
        Path(__file__).parents[1]/'runtime/meshing.py')
    assert receipts[0]['input_sha256']==digest(GOLD/model/'input/normalized.off')
    assert receipts[0]['device_info'].split(',')[0]!=receipts[1]['device_info'].split(',')[0]
    stages=read(lanes[0]/'stages.json')
    assert stages==read(lanes[1]/'stages.json') and len(stages)==len(set(stages))
    hist=[read(p/'history.json')for p in lanes]
    for r in receipts:
        assert r['worker_requests']==3 and r['growth_rounds']==3 and r['status']=='prefix_only'
        assert all(t['exact'] for t in r['seed_checks'].values())
    times=[read(p/'timings.json')for p in lanes]
    rows=[]
    counts=[]
    for step in range(4):
        step_rows=[]
        for name in [n for n in stages if n.startswith(f'g{step}_')]:
            p,q=[z/'arrays'/(name+'.npy')for z in lanes]
            ha,hb=digest(p),digest(q)
            a,b=[np.load(f,mmap_mode='r') for f in (p,q)]
            diff=0
            maximum=0.
            if ha!=hb:
                if a.shape==b.shape:
                    ix=a!=b
                    if a.dtype.kind=='f':
                        ix&=~(np.isnan(a)&np.isnan(b))
                    diff=int(ix.sum())
                    maximum=float(np.abs(a[ix].astype(float)-b[ix].astype(float)).max(initial=0))
                else:
                    diff=maximum=None
            step_rows.append(dict(model=model,arm=arm,update=step,stage=name,match=ha==hb,
                                sha0=ha,sha1=hb,shape0=str(a.shape),shape1=str(b.shape),
                                different_elements=diff,max_element_delta=maximum))
        assert len(step_rows)>0
        mismatch=[x['stage'] for x in step_rows if not x['match']]
        rows.extend(step_rows)
        data=dict(model=model,arm=arm,update=step,arrays=len(step_rows),matched=len(step_rows)-len(mismatch),
                  first_mismatch=mismatch[0] if mismatch else '',cpu_max_grid_delta=None,
                  counts_identical=hist[0][step]['counts']==hist[1][step]['counts'])
        if step and arm=='fp64':
            data['cpu_max_grid_delta']=max(check_mesh(lane/'arrays',step,tag)
                for lane in lanes for tag in ['31_source_mc','41_final_mc'])
        for j in range(2):
            c=hist[j][step]['counts']
            data['bad'+str(j)]=c['model_bad']
            data['body'+str(j)]=c['model_count']
            if step:
                ms=[r['ms']for r in times[j]if r['update']==step and r['stage'].endswith('_mc')]
                assert len(ms)==2
                data['seconds'+str(j)]=receipts[j]['profile']['rounds_s'][step-1]
                data['mesh_ms'+str(j)]=sum(ms)
            else:
                data['seconds'+str(j)]=data['mesh_ms'+str(j)]=None
        counts.append(data)
    return rows,counts


def evaluate(folder):
    full=[];summary=[]
    for model,arm in read(folder/'plan.json'):
        if not (folder/model/arm/'exit.json').exists():continue
        rows,counts=compare(folder,model,arm)
        print(model,arm,[(r['update'],r['matched'],r['arrays'],r['first_mismatch'])for r in counts],flush=True)
        full.extend(rows)
        summary.extend(counts)
    if not full:return 2
    table(folder/'array_comparison.csv',full)
    table(folder/'rounds.csv',summary)
    costs=[]
    for model in sorted(set(r['model']for r in summary)):
        row={'model':model}
        for arm in ('native','fp64'):
            cases=[r for r in summary if r['model']==model and r['arm']==arm and r['update']]
            if not cases:break
            for key in ('seconds','mesh_ms'):
                for hot in [False,True]:
                    vals=[r[key+str(i)]for r in cases if not hot or r['update']>1 for i in [0,1]]
                    row[arm+'_'+key+('_hot' if hot else '')]=statistics.mean(vals)
        else:
            for k in ['seconds','seconds_hot','mesh_ms','mesh_ms_hot']:
                row[k+'_delta_pct']=100*(row['fp64_'+k]/row['native_'+k]-1)
            costs.append(row)
    if costs:table(folder/'costs.csv',costs)
    if len(summary)!=16:return 2
    for model in {r['model']for r in full}:
        # Confirm the A/B comparison starts on exactly the same data and reaches MC unchanged.
        target={r['stage']:r['sha0'] for r in full if r['model']==model and r['arm']=='fp64'}
        for r in full:
            if r['model']==model and (r['update']==0 or r['stage']<'g1_31_source_mc_vertices'):
                assert target[r['stage']]==r['sha0']==r['sha1'],r['stage']
    return int(any(r['matched']!=r['arrays'] or not r['counts_identical'] or
                   (r['cpu_max_grid_delta'] or 0)>0 for r in summary if r['arm']=='fp64'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',required=True)
    args=parser.parse_args()
    if not args.batch.isalnum():raise ValueError('batch')
    raise SystemExit(evaluate(OUT/args.batch))
