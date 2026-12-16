"""GPU-resident original Eulerian same-normal projection/transfer.

True nearest-D geometry is retained. Cache-unknown signs, invalid features and
outside-delta queries use the ORIGINAL CPU callback for that subset. No unknown
query creates a donor; no tool axes, observations or tolerances are changed.
"""
import cg_native as _cg
import time
from pathlib import Path
import numpy as np
import cupy as cp
from scipy.ndimage import map_coordinates
HERE=Path(__file__).resolve().parent
def row_norm(x):return cp.sqrt((x[:,0]*x[:,0]+x[:,1]*x[:,1])+x[:,2]*x[:,2])
class Geometry:
    def __init__(self,oracle,delta=None):
        import projection_memory as pm
        from sdf_native.state_geometry import GridState
        self.oracle=oracle;self.scene=oracle.state._scene;self.values=getattr(oracle.cache,"device_values",None);self.values=cp.asarray(oracle.cache.values) if self.values is None else self.values;oracle.cache.device_values=self.values;self.delta=cp.asarray(delta) if delta is not None else cp.zeros(1,cp.float32);self.raw=delta is not None;self.fallback_queries=0;self.queries=0
        self.kernel=_cg.kernel('geometry', 'geometry_values');self.kernel.compile();self.base=pm.callback(oracle);self.field=GridState(delta,[-1]*3,[1]*3) if self.raw else None
    def evaluate(self,points,seeds=None):
        points=cp.ascontiguousarray(points,cp.float64);n=len(points)
        if not n:return cp.empty(0,cp.float64),cp.empty((0,3),cp.float64),cp.empty(0,cp.int32)
        seeds=cp.full(n,-1,cp.int32) if seeds is None else cp.ascontiguousarray(seeds,cp.int32);v=cp.empty(n,cp.float64);g=cp.empty((n,3),cp.float64);hints=cp.empty(n,cp.int32);flags=cp.empty(n,cp.uint8);o=self.oracle
        self.kernel(((n+127)//128,),(128,),(points,np.int32(n),seeds,*self.scene.arrays,self.values,self.delta,np.int32(self.raw),np.float64(o.re),np.float64(o.floor_z or 0.),np.int32(o.floor_z is not None),np.float64(o.cache.h),np.float64(8*max(o.guard,o.cache.node_error_bound)),v,g,hints,flags))
        pending=cp.flatnonzero(flags);count=len(pending)
        if count:
            p=cp.asnumpy(points[pending]);value,gradient=self.base(p)
            if self.raw:dv,dg=self.field.sample_with_gradient(p);value+=dv;gradient+=dg
            v[pending]=cp.asarray(value);g[pending]=cp.asarray(gradient);hints[pending]=-1
        self.fallback_queries+=count;self.queries+=n;return v,g,hints
def transfer(memory,old_oracle,new_oracle,old_phi,raw_phi,new_phi):
    started=time.perf_counter();timings={};h=memory.h;band=memory.band;origin=cp.asarray(memory.origin);tol=64*max(old_oracle.guard,new_oracle.guard);delta=np.asarray(raw_phi-old_phi,np.float32)
    old=Geometry(old_oracle,delta);new=Geometry(new_oracle);phi=cp.asarray(new_phi);ids=cp.flatnonzero(cp.abs(phi.ravel())<=np.float32(band));indices=cp.stack([ids//65536,(ids//256)%256,ids%256],axis=1);x=origin+indices*h
    cp.cuda.get_current_stream().synchronize();timings['setup_compile_upload']=time.perf_counter()-started;tick=time.perf_counter()
    value,normal,newseeds=new.evaluate(x);length=row_norm(normal);valid=cp.isfinite(value)&cp.isfinite(length)&(length>1e-12);normal[valid]/=length[valid,None];p=cp.zeros_like(x);p[valid]=x[valid]-value[valid,None]*normal[valid];k=cp.flatnonzero(valid)
    if len(k):v,_,_=new.evaluate(p[k],newseeds[k]);valid[k]&=cp.abs(v)<=tol
    cp.cuda.get_current_stream().synchronize();timings['new_surface_projection']=time.perf_counter()-tick;tick=time.perf_counter()
    previous=p.copy();iterations=max(2,int(np.ceil(band/h))*2);pending=cp.flatnonzero(valid);oldseeds=cp.full(len(x),-1,cp.int32);query_rows=0
    for iteration in range(iterations):
        k=pending
        if not len(k):break
        query_rows+=len(k);f,g,seed=old.evaluate(previous[k],oldseeds[k]);oldseeds[k]=seed;norm2=(g[:,0]*g[:,0]+g[:,1]*g[:,1])+g[:,2]*g[:,2];good=cp.isfinite(f)&cp.isfinite(norm2)&(norm2>1e-24);valid[k[~good]]=False;active=good&(cp.abs(f)>tol)
        if not bool(cp.any(active)):break
        shift=f[active,None]*g[active]/norm2[active,None];size=row_norm(shift);shift*=cp.minimum(1.,h/cp.maximum(size,1e-30))[:,None];previous[k[active]]-=shift;pending=k[active]
    k=cp.flatnonzero(valid);oldnormal=cp.zeros_like(x);displacement=row_norm(previous-p)
    if len(k):
        f,g,_=old.evaluate(previous[k],oldseeds[k]);length=row_norm(g);good=cp.isfinite(f)&(cp.abs(f)<=tol)&cp.isfinite(length)&(length>1e-12);oldnormal[k[good]]=g[good]/length[good,None];dot=(oldnormal[k,0]*normal[k,0]+oldnormal[k,1]*normal[k,1])+oldnormal[k,2]*normal[k,2];good&=(dot>0)&(displacement[k]<=band);valid[k[~good]]=False
    cp.cuda.get_current_stream().synchronize();timings['raw_projection_and_validation']=time.perf_counter()-tick;tick=time.perf_counter()
    k=cp.flatnonzero(valid);world=previous[k]+value[k,None]*oldnormal[k];coordinates=cp.asnumpy((world-origin)/h).T;target=cp.asnumpy(ids[k]);result=[]
    # SciPy preserves the existing float32 subnormal tail exactly. Its three
    # interpolations are cheap; only donor coordinates cross back to CPU once.
    for field in [memory.load,memory.bad,memory.known]:
        arr=np.zeros_like(field);arr.ravel()[target]=map_coordinates(field,coordinates,order=1,prefilter=False,mode='constant',cval=0);result.append(arr)
    memory.load,memory.bad,memory.known=result;memory.known=np.clip(memory.known,0,1);memory.bad=np.clip(memory.bad,0,memory.known);memory.load=np.clip(memory.load,0,memory.budget*memory.known);memory.check();timings['original_interpolation_clip_check']=time.perf_counter()-tick
    valid_count=int(cp.count_nonzero(valid));info=dict(method='Original same-normal Eulerian transfer, GPU-resident projection; original SciPy interpolation',new_band_nodes=len(ids),valid_donors=valid_count,unresolved_donors=len(ids)-valid_count,maximum_iterations=iterations,numerical_surface_residual_tolerance=tol,maximum_inherited_surface_displacement_mm=float(cp.max(displacement[valid]).get()/old_oracle.scale) if valid_count else 0.,seconds=time.perf_counter()-started,timings=timings,iteration_query_rows=query_rows,geometry_query_rows=old.queries+new.queries,geometry_fallback_query_rows=old.fallback_queries+new.fallback_queries,collision_points_added=0,historical_point_ids=0,geometry='Unchanged true continuousD BVHs; no Q1-only geometry',compact_converged_queries=True)
    memory.events.append(info);return info
