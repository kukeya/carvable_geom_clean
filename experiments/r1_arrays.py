"""Read-only native vs fixed-order fVDB array comparison. No GPU."""
from pathlib import Path
import numpy as np
import csv
import sys

def compare(case,out):
    rows=[]
    for gpu in ('gpu0','gpu1'):
        src,dst=[case/a/gpu/'arrays' for a in ('native','fp64')]
        for f in sorted(src.glob('g[01]_*.npy')):
            a,b=[np.load(p/f.name,mmap_mode='r') for p in (src,dst)]
            same=a.shape==b.shape and a.dtype==b.dtype and np.array_equal(a.view('u1'),b.view('u1')) if a.ndim else a.tobytes()==b.tobytes()
            n,maximum,where=0,0,None
            if f.stem.endswith('labels_sources'):
                where=np.setxor1d(a,b).tolist()
            if not same and a.shape==b.shape:
                delta=np.abs(a.astype(float)-b.astype(float))
                n=int(np.count_nonzero(a!=b))
                maximum=float(np.nanmax(delta))
                if where is None:where=np.unravel_index(np.nanargmax(delta),a.shape)
            rows.append([gpu,f.stem,a.shape,b.shape,same,n,maximum,where])
            if f.stem.startswith(('g1_31','g1_41','g1_55_closed_phi','g1_81_obs_unreachable','g1_83','g1_36')):
                print(rows[-1][:7],str(where)[:90],a.dtype,b.dtype)
    with out.open('w') as fd:
        writer=csv.writer(fd)
        writer.writerow(['gpu','stage','native_shape','fp64_shape','equal_bits','changed_elements_if_aligned','max_abs_if_aligned','argmax_or_symmetric_difference'])
        writer.writerows(rows)

if __name__=='__main__':
    compare(Path(sys.argv[1]),Path(sys.argv[2]))
