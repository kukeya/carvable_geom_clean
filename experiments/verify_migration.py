"""Compare isolated runtime outputs to the locked pre-migration deterministic trajectories."""
from pathlib import Path
import json, csv, argparse, statistics, hashlib
import numpy as np

def load(file):
    return json.loads(file.read_text())

def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,data):
    with path.open('w') as file:
        w=csv.DictWriter(file, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def compare(before,after):
    results=[];timings=[];allrows=[]
    for case,arm in load(after/'plan.json'):
        if arm!='fp64':raise ValueError('expected deterministic arm only')
        old,new=[root/case/arm for root in (before,after)]
        assert load(new/'exit.json')==load(old/'exit.json')==[0,0]
        base_names=load(old/'gpu0/stages.json')
        frames={}
        receipts=[]
        for i in range(2):
            a,b=[p/f'gpu{i}' for p in (old,new)]
            pre,post=[load(p/'receipt.json') for p in (a,b)]
            for k in ('config_sha256','input_sha256','seed_sha256','effective_growth','gpu_name','device_info','reference_sha256'):
                assert pre[k]==post[k],(k,pre[k],post[k])
            for k in ('cuda','torch','fvdb','meshing'):
                assert pre['worker'][k]==post['worker'][k]
            for r in (pre,post):
                assert r['growth_rounds']==r['worker_requests']==3
                assert r['optix_pipeline_builds']==1 and r['geometry_refreshes']==3
            receipts.append(post)
            for tag,p in (('before',a),('after',b)):
                assert load(p/'stages.json')==base_names
                frames[tag+str(i)]=load(p/'history.json')
            for j,(x,y) in enumerate(zip(pre['profile']['rounds_s'],post['profile']['rounds_s']),1):
                timings.append(dict(model=case,gpu=i,update=j,before_s=x,after_s=y,change_pct=100*(y/x-1)))
        assert receipts[0]['native']==receipts[1]['native']
        for stage in base_names:
            files=[p/f'gpu{i}/arrays/{stage}.npy'for p in (old,new)for i in range(2)]
            hashes=[sha(path)for path in files]
            equal=len(set(hashes))==1
            errors=[]
            if not equal:
                ref=np.load(files[0],mmap_mode='r')
                for f in files[1:]:
                    arr=np.load(f,mmap_mode='r')
                    errors.append('shape mismatch' if ref.shape!=arr.shape else
                                  str(np.nanmax(np.abs(ref.astype(float)-arr.astype(float)))))
            allrows.append(dict(model=case,stage=stage,update=int(stage[1]),bitwise_equal=equal,
                    before0=hashes[0],before1=hashes[1],after0=hashes[2],after1=hashes[3],errors=' '.join(errors)))
        for j in range(4):
            part=[q for q in allrows if q['model']==case and q['update']==j]
            p=[q for q in timings if q['model']==case and q['update']==j]
            count=[h[j]['counts'] for h in frames.values()]
            results.append(dict(model=case,update=j,arrays=len(part),identical=sum(x['bitwise_equal']for x in part),
                old_bad=count[0]['model_bad'],new_bad=frames['after0'][j]['counts']['model_bad'],
                denominator=count[0]['model_count'],counts_equal=all(x==count[0]for x in count),
                before_s=statistics.mean(q['before_s']for q in p) if p else None,
                after_s=statistics.mean(q['after_s']for q in p) if p else None))
        print(case,results[-4:],flush=True)
    write(after/'bitwise.csv',allrows)
    write(after/'performance.csv',timings)
    write(after/'summary.csv',results)
    return all(r['bitwise_equal'] for r in allrows) and all(r['counts_equal']for r in results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    opts=parser.parse_args()
    raise SystemExit(0 if compare(opts.before,opts.after) else 1)
