"""Independent gate against unmodified phase-1 files, never a reference-driven solver."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import io
import sys
from .runner import GOLD,OUT,ROOT
from .observers import sha,save
from ..core import SolverConfig

SURFACE_MM=1e-4
VOLUME_PCT=.01
SEED_MM=1e-6

def read(p):
    return json.loads(p.read_text())

def check_archive():
    lines=(GOLD/'SHA256SUMS.txt').read_text().splitlines()
    for row in lines:
        digest,rel=row.split('  ',1)
        if sha(GOLD/rel)!=digest:
            raise RuntimeError('golden file modified '+rel)
    return len(lines)

def distances(source,target):
    import numpy as np
    import igl
    index=igl.AABB()
    index.init(target.vertices,target.faces)
    far=-1.
    witness=None
    for pts in [source.vertices,source.triangles_center]:
        for start in range(0,len(pts),65536):
            part=pts[start:start+65536]
            sq,_,other=index.squared_distance(target.vertices,target.faces,part)
            if not np.isfinite(sq).all():
                raise ValueError('nonfinite distance')
            j=int(sq.argmax())
            if sq[j]>far:
                far=float(sq[j])
                witness=[part[j].tolist(),other[j].tolist()]
    return float(np.sqrt(far)),witness

def bound_pair(x,y):
    import numpy as np
    blob=io.BytesIO()
    for mesh in (x,y):
        blob.write(f'{len(mesh.vertices)} {len(mesh.faces)}\n'.encode())
        np.savetxt(blob,mesh.vertices,fmt='%.17g')
        np.savetxt(blob,mesh.faces,fmt='%d')
    args=[str(Path(__file__).resolve().parents[1]/'build/bin/surface_bound')]
    s=subprocess.run(args,input=blob.getvalue(),stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE,timeout=600,check=True)
    return list(map(float,s.stdout.split()))

def geometry(a,b,design_volume):
    import numpy as np
    import trimesh
    old,new=[trimesh.load_mesh(path,process=False) for path in (a,b)]
    if not all(m.is_watertight and m.is_winding_consistent and m.volume>0 for m in (old,new)):
        raise ValueError('invalid signed volume')
    same=sha(a)==sha(b)
    ab,wa=distances(old,new) if not same else (0.,None)
    ba,wb=distances(new,old) if not same else (0.,None)
    lower=max(ab,ba)
    # For identical connectivity each barycentric surface point has a corresponding
    # point no farther than the maximum displacement of its three vertices.
    upper=None
    if old.vertices.shape==new.vertices.shape and np.array_equal(old.faces,new.faces):
        upper=float(np.max(np.linalg.norm(old.vertices-new.vertices,axis=1)))
    bounds={}
    if not same:
        try:
            x,y,tol=bound_pair(old,new)
            bounds=dict(old_to_new_mm=x,new_to_old_mm=y,error_mm=tol)
            estimate=max(x,y)
            if not np.isfinite(estimate) or estimate+tol<lower:
                raise ValueError('CGAL conflicts with explicit witness')
            upper=min(estimate+tol, upper if upper is not None else float('inf'))
            lower=max(lower,estimate-tol)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            bounds={'error':str(exc)}
    if lower>=SURFACE_MM:
        state='FAIL'
    elif upper is not None and upper<SURFACE_MM:
        state='PASS'
    else:
        state='UNRESOLVED'
    net=old.volume-design_volume
    dd=abs(new.volume-old.volume)
    relative=float(100*dd/abs(net)) if net else (0. if not dd else None)
    return dict(reference_to_new_mm=ab,new_to_reference_mm=ba,lower_mm=lower,upper_mm=upper,cgal=bounds,
                witness=wa if ab>=ba else wb,geometry=state,old_net_mm3=float(net),
                new_net_mm3=float(new.volume-design_volume),volume_difference_mm3=float(dd),
                net_error_pct=relative,deltaV_error_pp=float(100*dd/design_volume),
                volume_ok=relative is not None and relative<VOLUME_PCT,same_mesh_sha256=same)

def check(model,location):
    ref=GOLD/model
    run=location/model
    info=read(ref/'manifest.json')['info']
    old=read(ref/'terminal/result.json')
    receipt=read(run/'receipt.json')
    if receipt.get('status')=='error':
        return dict(model=model,passed=False,error=receipt.get('error'))
    new=read(run/'terminal/result.json')
    manifest=receipt['terminal_sha256']
    assert all(sha(run/'terminal'/k)==v for k,v in manifest.items())
    assert sha(ref/'input/normalized.off')==receipt['input_sha256']
    assert receipt['config_sha256']==SolverConfig().config_sha256()
    oldlog=read(ref/'growth/history.json')
    newlog=read(run/'history.json')
    rounds=receipt['growth_rounds']
    assert [x['round']for x in newlog]==list(range(rounds+1))
    assert len(receipt['profile']['rounds_s'])==rounds
    assert receipt['worker_requests']==rounds
    assert receipt['worker']['mode']=='in-process'
    assert receipt['v6_python']==receipt['python']
    assert receipt['optix_pipeline_builds']==1 and receipt['geometry_refreshes']==rounds
    assert receipt['effective_growth']==info['configuration']
    ah=read(ref/'common_metrics.json')['values']
    d=geometry(ref/'terminal/final_visual_mesh.ply',run/'terminal/final_visual_mesh.ply',ah['target_volume_mm3'])
    first=next(({'round':x['round'],'old':x['counts'],'new':y['counts']}
                for x,y in zip(oldlog,newlog) if x['counts']!=y['counts']),None)
    checks=receipt['seed_checks']
    seeds=set(checks)=={'sdf_grid.npy','dilated_mesh.ply','exact_input_sdf256.npy','exact_nodal256/signed_D256.npy'}
    accept=(new['status']==old['status'] and new['accepted']==old['accepted'] and
            new['set_b']['failed']==old['set_b']['failed'])
    ledger=dict(seed=seeds and all(v['exact'] or v['max_mm']<SEED_MM for v in checks.values()),
                rounds=rounds==info['growth_rounds'],surface=d['geometry']=='PASS',
                volume=d['volume_ok'],acceptance=accept)
    oldtimes=[r['seconds']for r in oldlog[1:]]
    timing=receipt['profile']
    measured=sum(timing[k] for k in
        ('session_cold_startup_s','seed_build_s','growth_total_s','step0_and_v6_s','acceptance_s','io_and_debug_s'))
    oldgrowth=read(ref/'growth/final.json')['seconds']
    return dict(model=model,passed=all(ledger.values()),checks=ledger,seed_exact=all(q['exact'] for q in checks.values()),
                old_rounds=info['growth_rounds'],new_rounds=rounds,first_count_difference=first,
                old_accepted=old['accepted'],new_accepted=new['accepted'],old_failed=old['set_b']['failed'],
                new_failed=new['set_b']['failed'],old_passed=old['set_b']['passed'],new_passed=new['set_b']['passed'],
                config_sha256=receipt['config_sha256'],report_sha256=sha(run/'receipt.json'),
                old_mean_round_s=statistics.mean(oldtimes),new_mean_round_s=statistics.mean(timing['rounds_s']),
                old_recorded_growth_s=oldgrowth,new_recorded_growth_s=timing['growth_total_s'],
                old_full_measured_s=ah['full_measured_s'],old_seed_measured_s=ah['initialization_s'],
                new_phase_sum_s=measured,new_solver_s=timing['solver_s'],**d)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',default='unified01')
    args=parser.parse_args()
    location=OUT/args.batch
    if location.resolve().parent!=OUT.resolve():raise ValueError('invalid batch')
    total=check_archive()
    rows=[]
    for row in read(GOLD/'index.json')['models']:
        m=row['model']
        if not (location/m/'receipt.json').is_file():
            rows.append(dict(model=m,passed=False,error='no completed receipt'))
            continue
        rows.append(check(m,location))
    save(location/'regression.json',dict(reference_files=total,results=rows))
    with (location/'regression.csv').open('w') as stream:
        keys=list(dict.fromkeys(k for row in rows for k,v in row.items() if not isinstance(v,(dict,list))))
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2))
    return 0 if len(rows)==3 and all(x['passed']for x in rows) else 1

if __name__=='__main__':
    sys.exit(main())
