import bootstrap
from bootstrap import ROOT,HERE,BASE,PUB
import argparse,json,time,hashlib
import numpy as np
import trimesh
from solid_backend import HybridScene,SolidScene
from mesh_observe import candidate_order
from witness_check import reconstruct_on_triangle


def dump(path,value):
    path=path if hasattr(path,'write_text') else PUB/path
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n');temp.replace(path)


def search(scene,p,q,order,*,collect=True,block=8):
    t=time.perf_counter();n=len(q);best=np.full(n,-1,np.int32);unknown=np.zeros(n,bool);tested=np.zeros(n,np.int32)
    witnesses=[];history=[];rejected_missed=0
    for rank in range(0,order.shape[1],block):
        ids=np.flatnonzero(best<0)
        if not len(ids):break
        end=min(rank+block,order.shape[1]);width=end-rank
        expanded=np.repeat(ids,width);choices=order[ids,rank:end].reshape(-1);tested[ids]+=width
        result=scene.query(q[expanded],choices)
        good=result['clear'].reshape(-1,width);has=good.any(1);firstpos=good.argmax(1)
        best[ids[has]]=order[ids[has],rank+firstpos[has]]
        unknown[ids]|=result['unknown'].reshape(-1,width).any(1)
        missed=np.flatnonzero((result['status']==1)&result['sparse_clear'])
        rejected_missed+=len(missed)
        if collect:
            for j in missed[:max(0,48-len(witnesses))]:
                i=int(expanded[j]);witnesses.append(dict(source_index=i,rank=rank+j%width,choice=int(choices[j]),point=p[i].tolist(),q=q[i].tolist(),axis=scene.axes[choices[j]].tolist(),status=1,old_clear=True,face=int(result['face'][j]),component=int(result['component'][j]),witness=result['witness'][j].tolist(),depth_model=float(result['depth'][j])))
        if rank%48==0 or end==401:
            row=dict(rank=rank,remaining=int((best<0).sum()),seconds=time.perf_counter()-t);history.append(row)
            print(json.dumps(row),flush=True)
    return dict(best=best,unknown=(best<0)&unknown,tested=tested,witnesses=witnesses,history=history,seconds=time.perf_counter()-t,missed=rejected_missed)
