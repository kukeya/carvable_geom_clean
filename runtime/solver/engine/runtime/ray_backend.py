"""Frozen continuous-body ray backend adapted to explicit R1 float64 tool geometry."""
import cg_native as _cg
from pathlib import Path
import time,hashlib
import numpy as np
import cupy as cp
from tool_geometry import ToolGeometry
from zero_tolerance import require_zero_physical_tolerance
HERE=Path(__file__).resolve().parent
def native_templates():
 t=ToolGeometry(dtype=np.float64)
 axes,offsets=t.axes_offsets()
 return offsets,axes,t.metadata()

class GPURayOracle:
    def __init__(self,oracle,nodal_sd=None,*,nodal_guard=None,max_steps=4096,leap_iterations=20,corner_cones=False):
        self.oracle=oracle;self.state=oracle.state;self.scene=self.state._scene
        if self.scene is None:raise ValueError('GPU-backed continuous state required')
        if nodal_sd is None:
            if oracle.cache is None:raise ValueError('Exact signed-D nodal enclosure required')
            nodal_sd=oracle.cache.values
        self.nodal_sd=np.asarray(nodal_sd,np.float64)
        if self.nodal_sd.shape!=(256,)*3:raise ValueError('256 cubed signed-D cache required')
        self.nodal_guard=float(getattr(oracle.cache,'node_error_bound',oracle.guard) if nodal_guard is None else nodal_guard)
        if not np.isfinite(self.nodal_guard) or self.nodal_guard<oracle.guard:raise ValueError('Nodal enclosure must include oracle guard')
        self.guard=max(float(oracle.guard),float(self.scene.machine_guard),2e-12)
        self.max_steps=int(max_steps);self.leap_iterations=int(leap_iterations)
        self.corner_cones=bool(corner_cones)
        if self.max_steps<0 or not 0<=self.leap_iterations<=60:raise ValueError('Invalid finite budgets')
        self.offsets,self.axes,self.template_metadata=native_templates()
        self.device=self.scene.device
        with cp.cuda.Device(self.device):
            self.cache_gpu=cp.asarray(np.ascontiguousarray(self.nodal_sd))
            self.offsets_gpu=cp.asarray(self.offsets);self.axes_gpu=cp.asarray(self.axes)
            self.bbox_gpu=cp.asarray(np.ascontiguousarray(oracle.bbox))
            options=('--std=c++11','--fmad=false','-DCORNER_CONES=%d'%self.corner_cones)
            self.kernel=_cg.kernel('rays1' if self.corner_cones else 'rays0', 'implicit_rays')
            self.kernel.compile()
            self.bounds_kernel=_cg.kernel('rays1' if self.corner_cones else 'rays0', 'nodal_bounds')
            self.summary_kernel=_cg.kernel('rays1' if self.corner_cones else 'rays0', 'summarize_rays')
            self.summary_kernel.compile()
            self._dummy_d=cp.zeros(3,cp.float64);self._dummy_i=cp.zeros(1,cp.int32)
        self.calls=0;self.seconds=0.
        self._workspaces={};self.workspace_allocations=0


    def placement_guard_for_centres(self,centres):
        """Uniform placement roundoff bound independent of the chosen batch size."""
        centres=np.asarray(centres,np.float64)
        if centres.ndim!=2 or centres.shape[1]!=3 or not np.isfinite(centres).all():
            raise ValueError('Finite Nx3 centres required')
        return (32*np.finfo(np.float64).eps*max(1.,float(np.abs(centres).max())+self.oracle.re+
                float(np.abs(self.offsets).max()))) if len(centres) else 0.

    def _workspace(self,n,groups,templated):
        key=bool(templated);w=self._workspaces.get(key)
        if w is None or n>w['capacity'] or groups>w['group_capacity']:
            # Never initialize outputs that the ray kernel unconditionally writes.
            # The same buffers serve every direction rank and every later batch.
            w=dict(capacity=n,group_capacity=groups,
                   status=cp.empty(n,cp.uint8),flags=cp.empty(groups,cp.int32),
                   steps=cp.empty(n,cp.int32),bvhs=cp.empty(n,cp.int32),leaps=cp.empty(n,cp.int32),
                   witness=cp.empty((n,3),cp.float64),penetration=cp.empty(n,cp.float64),
                   statistics=cp.empty(8,cp.uint64),bbox=cp.empty((2,3),cp.float64))
            if templated:
                w.update(centres=cp.empty((groups,3),cp.float64),choices=cp.empty(groups,cp.int32))
            else:
                w.update(origins=cp.empty((n,3),cp.float64),directions=cp.empty((n,3),cp.float64))
            self._workspaces[key]=w;self.workspace_allocations+=1
        return w

    def _run(self,origins,directions,*,centres=None,choices=None,epsilon_um=0.,
             max_steps=None,t_min=0.,t_max=np.inf,placement_guard=None,compact=False):
        start=time.perf_counter();templated=centres is not None
        epsilon_um=require_zero_physical_tolerance(epsilon_um)
        if compact and not templated:raise ValueError('Compact output requires native grouped templates')
        if templated:
            centres=np.ascontiguousarray(centres,np.float64);choices=np.ascontiguousarray(choices,np.int32)
            if choices.ndim!=1 or centres.shape!=(len(choices),3) or not np.isfinite(centres).all() or np.any(choices<0) or np.any(choices>=401):raise ValueError('Native batch dimensions/axis invalid')
            n=len(choices)*303;groups=len(choices)
        else:
            origins=np.ascontiguousarray(origins,np.float64);directions=np.ascontiguousarray(directions,np.float64)
            if origins.shape!=directions.shape or origins.ndim!=2 or origins.shape[1]!=3 or not np.isfinite(origins).all() or not np.isfinite(directions).all() or np.any(np.linalg.norm(directions,axis=1)==0):raise ValueError('Finite matching Nx3 rays required')
            n=len(origins);groups=n
        minimum_placement=self.placement_guard_for_centres(centres) if templated else 0.
        placement_guard=minimum_placement if placement_guard is None else float(placement_guard)
        if not np.isfinite(placement_guard) or placement_guard<minimum_placement:
            raise ValueError('Placement guard must enclose native roundoff for every supplied centre')
        ray_guard=self.guard+placement_guard
        with cp.cuda.Device(self.device):
            w=self._workspace(n,groups,templated)
            if templated:
                gc=w['centres'][:groups];gi=w['choices'][:groups];gc.set(centres);gi.set(choices)
                go=gd=self._dummy_d
            else:
                go=w['origins'][:n];gd=w['directions'][:n];go.set(origins);gd.set(directions)
                gc=self._dummy_d;gi=self._dummy_i
            flags=w['flags'][:groups];flags.fill(0)
            status=w['status'][:n];steps=w['steps'][:n];bvhs=w['bvhs'][:n];leaps=w['leaps'][:n]
            witness=w['witness'][:n];penetration=w['penetration'][:n]
            if not compact:witness.fill(cp.nan);penetration.fill(0.)
            arr=self.scene.arrays
            w['bbox'].set(np.asarray(self.oracle.bbox)+np.array([[-1.]*3,[1.]*3])*ray_guard)
            args=(go,gd,np.int32(n),np.int32(templated),gc,gi,self.offsets_gpu,self.axes_gpu,
                  self.cache_gpu,np.float64(self.nodal_guard),arr[0],*arr[6:],w['bbox'],
                  np.float64(self.oracle.re),np.float64(0.),np.float64(ray_guard),
                  np.float64(self.oracle.floor_z or 0),np.int32(self.oracle.floor_z is not None),
                  np.int32(self.max_steps if max_steps is None else max_steps),np.int32(self.leap_iterations),
                  np.int32(templated),np.float64(t_min),np.float64(t_max),status,flags,steps,bvhs,leaps,witness,penetration)
            if n:self.kernel(((n+127)//128,),(128,),args)
            if compact:
                totals=w['statistics'];totals.fill(0)
                if groups:self.summary_kernel((groups,),(128,),
                    (status,steps,bvhs,leaps,np.int32(groups),totals))
                host_flags=cp.asnumpy(flags);host_totals=cp.asnumpy(totals)
            else:
                values=[cp.asnumpy(x) for x in [status,flags,steps,bvhs,leaps,witness,penetration]]
        elapsed=time.perf_counter()-start;self.calls+=1;self.seconds+=elapsed
        if compact:
            clear=(host_flags==0);penetrating=(host_flags&1)!=0
            counts={k:int(v) for k,v in zip(['clear','penetrating','unknown','pruned','steps','bvh_queries','tube_leaps','max_steps'],host_totals)}
            counts.update(rays=n,seconds=elapsed)
            return dict(direction_clear=clear,direction_penetrating=penetrating,
                        direction_unknown=~clear&~penetrating,group_flags=host_flags,
                        rays=n,queries=counts['bvh_queries'],seconds=elapsed,statistics=counts,
                        epsilon_um=0.,complete_bbox=True,
                        native_position_guard_um=placement_guard*self.oracle.um_per_unit,
                        workspace_allocations=self.workspace_allocations,compact=True)
        status,flags,steps,bvhs,leaps,witness,penetration=values
        result=dict(status=status,clear=status==0,bad=status!=0,penetrating=status==1,unknown=status==2,
                    pruned=status==3,group_flags=flags,steps=steps,bvh_queries=bvhs,tube_leaps=leaps,
                    witness_point=witness,witness_penetration_lower_um=penetration*self.oracle.um_per_unit,
                    seconds=elapsed,epsilon_um=0.,rays=n,complete_bbox=True,queries=int(bvhs.sum()),native_position_guard_um=placement_guard*self.oracle.um_per_unit,
                    statistics=dict(rays=n,clear=int((status==0).sum()),penetrating=int((status==1).sum()),
                    unknown=int((status==2).sum()),pruned=int((status==3).sum()),steps=int(steps.sum()),
                    max_steps=int(steps.max()) if len(steps) else 0,bvh_queries=int(bvhs.sum()),tube_leaps=int(leaps.sum()),seconds=elapsed))
        if templated:
            result['direction_clear']=np.all((status==0).reshape(-1,303),axis=1)
            result['direction_penetrating']=(flags&1)!=0
            result['direction_unknown']=~result['direction_clear']&~result['direction_penetrating']
        return result

    def certify_segments(self,origins,directions,**kwargs):return self._run(origins,directions,**kwargs)
    def certify_native_batch(self,centres,choices,**kwargs):return self._run(None,None,centres=centres,choices=choices,**kwargs)
    def certify_native_compact(self,centres,choices,**kwargs):return self._run(None,None,centres=centres,choices=choices,compact=True,**kwargs)

    def nodal_bounds(self,points):
        p=np.ascontiguousarray(points,np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('Finite Nx3 points required')
        with cp.cuda.Device(self.device):
            gp=cp.asarray(p);lo=cp.empty(len(p),cp.float64);hi=cp.empty(len(p),cp.float64)
            self.bounds_kernel(((len(p)+127)//128,),(128,),(gp,np.int32(len(p)),self.cache_gpu,np.float64(self.nodal_guard),lo,hi))
            return cp.asnumpy(lo),cp.asnumpy(hi)

