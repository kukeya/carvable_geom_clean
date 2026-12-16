"""Compare only completed matched updates. Interrupted long runs use saved logs and observer receipts."""
from pathlib import Path
import csv
import json
import re
import statistics
from .runner import OUT,GOLD
from .observers import sha,save
from .audit import static
from ..core import SolverConfig

def read(p):
    return json.loads(p.read_text())

def audit(folder,count):
    entries=[]
    inputs={}
    versions=set()
    checks={}
    for name in read(folder/'plan.json')['models']:
        ref=GOLD/name
        history=read(ref/'growth/history.json')
        dest=folder/name
        receipt=read(dest/'receipt.json')
        assert receipt['config_sha256']==SolverConfig().config_sha256()
        assert receipt['input_sha256']==sha(ref/'input/normalized.off')
        assert receipt['effective_growth']==read(ref/'configuration.json')
        assert receipt['worker']['mode']=='in-process'
        versions.add((receipt['worker']['python'],receipt['worker']['torch'],receipt['worker']['cuda'],receipt['worker']['fvdb']))
        steps=receipt['profile']['rounds_s']
        n=min(count,len(history)-1)
        assert len(steps)>=n
        inputs[name]={'receipt':sha(dest/'receipt.json'),'gold':sha(ref/'manifest.json')}
        seeds=receipt['seed_checks']
        assert len(seeds)==4
        for file,flag in seeds.items():
            if flag['exact']:assert receipt['seed_sha256'][file]==sha(ref/'input/seed'/file)
        checks[name]=dict(seed=all(item['exact'] or item['max_mm']<1e-6 for item in seeds.values()),
                          exact=sum(item['exact']for item in seeds.values()),executed=len(steps),
                          used=n,reason=receipt['status'],config_sha256=receipt['config_sha256'])
        counts=[receipt['initial_counts']]
        if (dest/'history.json').is_file():
            nh=read(dest/'history.json')
            assert nh[0]['counts']==counts[0]
            counts.extend(r['counts']for r in nh[1:n+1])
        else:
            assert 'KeyboardInterrupt' in receipt['error']
            checks[name]['reason']='prefix_from_user_stopped_run'
            tag=read(folder/'plan.json')['adopted'][name]['batch']
            output=OUT/'logs'/(tag+'_'+name.split('_')[-1]+'.log')
            inputs[name]['log']=sha(output)
            pattern=r'^G (\d+) bad (\d+) s ([0-9.]+)$'
            for tick,bad,sec in re.findall(pattern,output.read_text(),re.M)[:n]:
                j=int(tick)
                assert len(counts)==j and abs(steps[j-1]-float(sec))<=.00051
                record=OUT/'prefix'/name/f'obs_{j+1:06d}.json'
                item=read(record)
                inputs[name][record.name]=sha(record)
                assert item['sampling']['seed']==0 and item['fixed_direction_count']==401
                counts.append(dict(model_bad=int(bad),model_count=item['sampling']['model_count']))
        assert len(counts)==n+1
        for j,new in enumerate(counts):
            old=history[j]['counts']
            entries.append(dict(model=name,round=j,old_bad=old['model_bad'],new_bad=new['model_bad'],
                diff_bad=new['model_bad']-old['model_bad'],old_den=old['model_count'],new_den=new['model_count'],
                old_s=history[j]['seconds'] if j else None,new_s=steps[j-1] if j else None))
        matched=[r for r in entries if r['model']==name and r['round']]
        old=sum(x['old_s']for x in matched)
        new=sum(x['new_s']for x in matched)
        checks[name].update(old_s=old,new_s=new,wall_change_pct=100*(new/old-1),
                            same_counts=all(r['diff_bad']==0 and r['old_den']==r['new_den']for r in matched))
    assert len(versions)==1
    with (OUT/'prefix_comparison.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader();w.writerows(entries)
    doc=dict(versions=list(versions),evidence_sha256=inputs,summary=checks,static=static(),
             note='Only G0 to requested prefix, no final surface or Set B equivalence claim')
    save(OUT/'prefix_receipt.json',doc)
    return doc
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',default='golden_v1')
    ap.add_argument('--updates',type=int,default=3)
    args=ap.parse_args()
    data=audit(OUT/args.batch,args.updates)
    print(json.dumps(data['summary'],indent=2))
    raise SystemExit(0 if all(v['seed'] and v['same_counts'] for v in data['summary'].values()) else 1)
