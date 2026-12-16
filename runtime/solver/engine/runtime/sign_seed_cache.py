"""Exact full256 node distances with certified sign propagation.

Every node still gets the original GPU nearest-distance query. CPU winding
signs are evaluated on a global coarse seed lattice and on every node for
which the segment to its nearest seed might cross D. No GPU pseudonormal
sign is trusted. Control grid, geometry, tolerances and cache bounds stay
unchanged; unresolved signs never become guessed signs.
"""
import time,json
from pathlib import Path
import numpy as np
from implicit_collision import ExactNodalEnvelope

def certified(seed_signed,offset_distance,guard):
    value=np.asarray(seed_signed,float);offset=np.asarray(offset_distance,float)
    known=np.abs(value)>offset+2*guard
    return value<0,known

class SeedCertifiedNodalEnvelope(ExactNodalEnvelope):
    def __init__(self,oracle,resolution=256,seed_stride=4):
        super().__init__(oracle,resolution)
        if seed_stride not in [2,4,8]:raise ValueError('global seed stride2,4,8 required')
        self.seed_stride=seed_stride;self.certificate=None

    def complete(self,*,chunk=262144,progress=None):
        if np.isfinite(self.values).all():return self.values
        started=time.perf_counter();op=self.oracle;state=op.state
        if state._scene is None:raise ValueError('GPU scene required for full-node distances')
        axis=np.unique(np.r_[np.arange(0,256,self.seed_stride),255])
        index=np.indices((len(axis),)*3).reshape(3,-1).T
        seed_indices=axis[index];seed_points=-1+seed_indices*self.h
        t=time.perf_counter();seed_d=np.sqrt(np.maximum(state._scene.query_squared_distance(seed_points),0))
        seed_inside=state._exact_sign(seed_points,seed_d)
        seed_signed=np.where(seed_inside,-seed_d,seed_d).reshape((len(axis),)*3)
        seed_seconds=time.perf_counter()-t
        nearest=np.argmin(np.abs(np.arange(256)[:,None]-axis[None,:]),axis=1)
        guard=8*max(op.guard,state._scene.machine_guard)
        propagated=0;fallback=0;gpu_seconds=0.;cpu_seconds=0.;flat=self.values.ravel();pending_ids=[];pending_distances=[]
        for begin in range(0,len(flat),chunk):
            ids=np.arange(begin,min(len(flat),begin+chunk))
            ind=np.column_stack(np.unravel_index(ids,self.values.shape));p=-1+ind*self.h
            loc=nearest[ind];sd=seed_signed[tuple(loc.T)]
            distance_to_seed=np.linalg.norm((ind-axis[loc])*self.h,axis=1)
            inside,known=certified(sd,distance_to_seed,guard)
            t=time.perf_counter();distance=np.sqrt(np.maximum(state._scene.query_squared_distance(p),0));gpu_seconds+=time.perf_counter()-t
            flat[ids]=np.where(inside,-distance,distance)
            if (~known).any():
                pending_ids.append(ids[~known]);pending_distances.append(distance[~known]);flat[ids[~known]]=np.nan
            propagated+=int(known.sum());fallback+=int((~known).sum());self.node_queries+=len(ids)
            if progress:progress(dict(completed_nodes=min(len(flat),begin+chunk),total_nodes=len(flat),
                                      seconds=time.perf_counter()-started,certified_sign_nodes=propagated,cpu_fallback_sign_nodes=fallback))
        if pending_ids:
            ids=np.concatenate(pending_ids);distance=np.concatenate(pending_distances)
            ind=np.column_stack(np.unravel_index(ids,self.values.shape));p=-1+ind*self.h
            t=time.perf_counter();inside=state._exact_sign(p,distance);cpu_seconds+=time.perf_counter()-t
            flat[ids]=np.where(inside,-distance,distance)
            if progress:progress(dict(completed_nodes=len(flat),total_nodes=len(flat),seconds=time.perf_counter()-started,
                                      certified_sign_nodes=propagated,cpu_fallback_sign_nodes=fallback,cpu_fallback_complete=True))
        self.seconds+=time.perf_counter()-started
        self.certificate=dict(method='CPU winding at global seeds and ambiguous nodes; no-boundary-crossing sign propagation elsewhere',
                              proof='distance(seed,D)>distance(seed,node)+2*guard => segment cannot cross D',
                              control_grid=256,global_seed_stride=self.seed_stride,seed_count=len(seed_points),
                              propagated_node_count=propagated,cpu_fallback_node_count=fallback,total_nodes=len(flat),
                              sign_certificate_guard_calculation=guard,seed_seconds=seed_seconds,
                              all_node_gpu_distance_seconds=gpu_seconds,cpu_fallback_sign_seconds=cpu_seconds,seconds=time.perf_counter()-started,
                              gpu_pseudonormal_sign_used=False,geometry_changed=False,local_refinement=False)
        return self.values

    def save(self,folder,**kwargs):
        meta=super().save(folder,**kwargs)
        meta['sign_source']='CPU winding signs at global seeds and ambiguous nodes; certified boundary-free propagation at other nodes'
        meta['sign_certificate']=self.certificate
        (Path(folder)/'cache.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        return meta
