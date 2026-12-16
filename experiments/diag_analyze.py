"""Exclusive NVTX wall, device activity and CUDA launch API by time overlap."""
from pathlib import Path
import csv
import collections
import json
import bisect
import sqlite3
import sys

def classify(stack):
    labels=[v.split('|')[-1] for v in stack]
    if 'T_step0' in labels:
        return ('P2',next((v for v in reversed(labels) if v not in ('step0','T_step0')),'host'))
    if 'round_total' not in labels:
        return ('other','outside')
    if 'T_meshing' in labels:
        return ('mesh','jets' if 'jets' in labels else 'mesh')
    if 'T_collision_optix' in labels:
        return ('P0',next((v for v in reversed(labels) if v in ('scene','mapping','order','ray','hits','full','search')),'other'))
    if 'T_growth_kernel' in labels:
        return ('P1',next((v for v in reversed(labels) if v not in ('T_model_total','T_growth_kernel','round_total','round')),'host'))
    return ('other','closing' if 'T_closing' in labels else 'gap')

def analyze(d):
    db=sqlite3.connect((d/'trace.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    raw=list(db.execute("select text,start,end from NVTX_EVENTS where end>start and (text like 'diag|%' or text like 'T_%' or text='round_total') order by start"))
    edges=[]
    for i,(key,start,end) in enumerate(raw):
        edges.extend([(start,1,i),(end,0,i)])
    stack={}
    stats=collections.defaultdict(collections.Counter)
    starts=[]
    segments=[]
    r=0
    prev=0
    for t,add,i in sorted(edges):
        if t>prev:
            tag=classify(stack.values())
            index=(4 if tag[0]=='P2' else r,*tag)
            starts.append(prev)
            segments.append((t,index))
            stats[index]['wall']+=t-prev
        if add:
            stack[i]=raw[i][0]
            if raw[i][0]=='round_total':
                r+=1
        else:
            del stack[i]
        prev=t
    assert r==3, r
    for name,q in [
        ('gpu','SELECT start,end,0 FROM CUPTI_ACTIVITY_KIND_KERNEL'),
        ('copy','SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind IN (1,2,3,4)'),
        ('launch',"SELECT start,end,0 FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id WHERE value LIKE '%LaunchKernel%'")]:
        for a,b,size in db.execute(q):
            j=max(0,bisect.bisect_right(starts,a)-1)
            while j<len(starts) and starts[j]<b:
                stop,index=segments[j]
                ns=min(stop,b)-max(a,starts[j])
                if ns>0:
                    stats[index][name]+=ns
                    if a>=starts[j]:
                        stats[index][name+'_calls']+=1
                        stats[index]['bytes']+=size
                j+=1
    fields=['wall','gpu','copy','launch','bytes','gpu_calls','copy_calls','launch_calls']
    with (d/'device.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['round','group','name',*fields])
        for k,v in sorted(stats.items()):
            writer.writerow([*k,*[v[n]/1e9 if n in fields[:4] else v[n] for n in fields]])
    # Host CPU seconds are computed from the independently recorded nested host spans.
    table=collections.defaultdict(collections.Counter)
    active=[]
    for i,label,a,b,cpu in sorted(json.loads((d/'ranges.json').read_text()),key=lambda q:q[2]):
        while active and active[-1][1]<=a:
            active.pop()
        row=table[label]
        row.update(wall=b-a,cpu=cpu,calls=1)
        if active:
            table[active[-1][0]].subtract(wall=b-a,cpu=cpu)
        active.append((label,b))
    with (d/'host.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['name','calls','wall_s','process_cpu_s'])
        for label,v in table.items():
            w.writerow([label,v['calls'],v['wall']/1e9,v['cpu']/1e9])

if __name__=='__main__':
    for folder in sys.argv[1:]:
        analyze(Path(folder))
