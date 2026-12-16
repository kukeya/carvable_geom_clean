"""Join the three observed arms without extrapolation or timing normalization."""
import sys
import json
import csv
import collections
from pathlib import Path
from diag_analyze import analyze

def js(f):
    return json.loads(f.read_text())

def table(f,records):
    with f.open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def diff(a,b):
    return [(i,k)for i in a for k in a[i] if a[i][k]!=b[i][k]]

def main(folder):
    settings=[]
    parts=[]
    root=folder/'omp2b'
    base=js(root/'growth.json')
    orig=js(root/'step0.json')
    for n in (2,8,16):
        path=folder/f'omp{n}b'
        if not (path/'step0.json').exists():continue
        analyze(path)
        g=js(path/'growth.json')
        s=js(path/'step0.json')
        assert g['config']==base['config'] and s['checkpoint']==orig['checkpoint']
        assert g['pools']['omp']==s['pools']['omp']==n
        p=g['profile']
        row=dict(omp=n,**{k:p[k] for k in ('T_growth_total','T_collision_optix','T_growth_kernel','T_closing','T_meshing')},
                 step0=s['total'],probe_s=p['T_growth_total']+s['total'],
                 growth_diff=diff(g['hashes'],base['hashes']),step0_diff=diff(s['hashes'],orig['hashes']),
                 vs_old_step0=diff(s['hashes'],s['reference']),counts_match=g['counts']==base['counts'])
        agg=collections.defaultdict(collections.Counter)
        for r in csv.DictReader((path/'device.csv').open()):
            if r['name']=='outside':continue
            v={k:float(r[k])for k in ('wall','gpu','copy','launch','bytes','gpu_calls','copy_calls','launch_calls')}
            agg[r['group'],r['name']].update(v)
        for (group,key),v in agg.items():
            parts.append(dict(omp=n,group=group,name=key,**v))
        row['build_scene']=agg['P0','scene']['wall']
        row['order_map']=agg['P0','order']['wall']+agg['P0','mapping']['wall']
        row['other_observe']=agg['P0','other']['wall']
        row['CGAL']=agg['P2','cgal_union']['wall']
        settings.append(row)
        print(n, row)
    table(folder/'threads.csv',settings)
    table(folder/'parts.csv',parts)

if __name__=='__main__':
    main(Path(sys.argv[1]))
