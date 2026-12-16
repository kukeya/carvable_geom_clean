"""Reconcile the captured Step-0 arrays after accounting for indexing only."""
import sys
import numpy as np
from pathlib import Path
import json

def ordered(v,f):
    idx=np.lexsort(v.T[::-1])
    rank=np.empty_like(idx)
    rank[idx]=np.arange(len(idx))
    ids=rank[f]
    rows=ids[np.arange(len(ids))[:,None],(ids.argmin(1)[:,None]+np.arange(3))%3]
    return v[idx],rows[np.lexsort(rows.T[::-1])]

def compare(old,new):
    stats={}
    with np.load(old/'D0.npz') as x,np.load(new/'D0.npz') as y:
        stats['vertex_shapes']=[list(m['V_D'].shape) for m in (x,y)]
        a,b=[ordered(m['V_D'],m['F_D']) for m in (x,y)]
        stats['ordered_vertices_equal']=np.array_equal(a[0],b[0])
        stats['ordered_faces_equal']=np.array_equal(a[1],b[1])
        if not stats['ordered_vertices_equal']:
            from scipy.spatial import cKDTree
            stats['max_nn_mm']=max(float(cKDTree(q).query(p)[0].max()) for p,q in [(a[0],b[0]),(b[0],a[0])])
    with np.load(old/'baseline_registrations.npz') as x,np.load(new/'baseline_registrations.npz') as y:
        for key in x.files:
            u,v=x[key],y[key]
            stats[key]=dict(equal_nanmask=np.array_equal(np.isnan(u),np.isnan(v)),changed=int(np.sum(~((u==v)|(np.isnan(u)&np.isnan(v))))),max_abs=float(np.nanmax(abs(u.astype(float)-v.astype(float)),initial=0)))
    return stats

if __name__=='__main__':
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
