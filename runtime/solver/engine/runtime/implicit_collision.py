"""Sandbox-only whole-ball and native 303-ray checks against ONE continuous C.

C={max(sd_D+re, floor_z-z)<=0}.  The floor is evaluated pointwise.
The 256 lattice is only a Lipschitz enclosure cache; it never defines C.
No mesh ray hit, missing hit, finite iteration budget, or cache interpolation
alone can yield clearance. Unknown is always counted as bad.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import trimesh
from zero_tolerance import require_zero_physical_tolerance

HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[2]

def _points(p):
    p=np.ascontiguousarray(p,np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 required')
    return p

class ExactNodalEnvelope:
    """Lazy exact 256 signed-D samples, with float64 rounding enclosure.

    Corner values use the CPU reference sign and shared nearest-D BVH distance.
    Jensen/Cauchy-Schwarz gives |sd(x)-Q1(sd_nodes)| <=
    h*sqrt(sum_j t_j*(1-t_j)); Q1 is never treated as exact geometry.
    """
    def __init__(self,oracle,resolution=256):
        if resolution!=256:raise ValueError('this contract requires 256 nodes')
        self.oracle=oracle;self.h=2/255;self.values=np.full((256,)*3,np.nan,np.float64)
        self.node_queries=0;self.seconds=0.;self.node_error_bound=oracle.guard
    def complete(self,*,chunk=262144,progress=None):
        """Fill the exact nodal cache; sign comes from CPU reference at each node.

        This is deliberately independent of Q1 and of MC material labels. It
        permits a fused GPU consumer to upload one immutable dense cache once.
        """
        started=time.perf_counter();flat=self.values.ravel();count=len(flat)
        for a in range(0,count,chunk):
            ids=np.arange(a,min(count,a+chunk));ids=ids[np.isnan(flat[ids])]
            if len(ids):
                ind=np.column_stack(np.unravel_index(ids,self.values.shape));p=-1+ind*self.h
                flat[ids]=self.oracle._signed_D_exact(p,force_reference_sign=True,return_geometry=False)['signed_distance'];self.node_queries+=len(ids)
            if progress:progress(dict(completed_nodes=min(count,a+chunk),total_nodes=count,seconds=time.perf_counter()-started))
        self.seconds+=time.perf_counter()-started
        return self.values
    def save(self,folder,*,dtype='float32',complete=True,chunk=262144,progress=None):
        if dtype not in ['float32','float64']:raise ValueError('float32 or float64 cache required')
        if complete:self.complete(chunk=chunk,progress=progress)
        if np.isnan(self.values).any():raise ValueError('dense export requires all exact nodes')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);a=self.values.astype(dtype);error=float(np.max(np.abs(a.astype(float)-self.values)))+self.node_error_bound
        np.save(folder/'signed_D256.npy',a)
        meta=dict(schema_version=1,kind='signed_distance_to_immutable_D_nodes',shape=[256]*3,dtype=dtype,min_bound=[-1]*3,max_bound=[1]*3,spacing=self.h,axis_order='xyz',D_geometry_sha256=self.oracle.state.mesh_sha256,erosion_radius_calculation=self.oracle.re,floor_z=self.oracle.floor_z,array_sha256=hashlib.sha256(a.tobytes()).hexdigest(),node_error_bound_calculation=error,sign_source='CPU reference at every generated node',geometry_authority=False,query_enclosure='Q1(nodes) +/- h*sqrt(sum(t*(1-t))) +/- node_error_bound_calculation; floor max applied at exact query point')
        (folder/'cache.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n');return meta
    def load(self,folder):
        folder=Path(folder);meta=json.loads((folder/'cache.json').read_text());a=np.load(folder/'signed_D256.npy',allow_pickle=False)
        if meta['D_geometry_sha256']!=self.oracle.state.mesh_sha256 or a.shape!=(256,)*3 or not np.isfinite(a).all() or hashlib.sha256(a.tobytes()).hexdigest()!=meta['array_sha256']:raise ValueError('immutable D nodal cache provenance mismatch')
        if meta.get('kind')!='signed_distance_to_immutable_D_nodes' or meta.get('axis_order')!='xyz' or meta.get('spacing')!=self.h or meta.get('min_bound')!=[-1]*3 or meta.get('max_bound')!=[1]*3:raise ValueError('cache grid contract mismatch')
        self.values[:]=a;self.node_error_bound=float(meta['node_error_bound_calculation'])
        if not np.isfinite(self.node_error_bound) or self.node_error_bound<self.oracle.guard:raise ValueError('cache error enclosure missing')
        return meta
    def bounds(self,points):
        started=time.perf_counter();p=_points(points);lo=np.full(len(p),-np.inf);hi=-lo.copy()
        valid=np.all((p>=-1)&(p<=1),axis=1)
        if not valid.any():return lo,hi
        x=(p[valid]+1)/self.h;cell=np.minimum(np.floor(x).astype(int),254);t=x-cell
        bits=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)])
        inds=cell[:,None,:]+bits[None,:,:];flat=np.ravel_multi_index(inds.reshape(-1,3).T,self.values.shape)
        unique=np.unique(flat);missing=unique[np.isnan(self.values.ravel()[unique])]
        if len(missing):
            index=np.column_stack(np.unravel_index(missing,self.values.shape));node=-1+index*self.h
            self.values.ravel()[missing]=self.oracle._signed_D_exact(node,force_reference_sign=True,return_geometry=False)['signed_distance'];self.node_queries+=len(node)
        corner=self.values.ravel()[flat].reshape(-1,8)
        weights=np.prod(np.where(bits[None,:,:],t[:,None,:],1-t[:,None,:]),axis=2)
        mean=np.sum(weights*corner,axis=1);error=self.h*np.sqrt(np.maximum(0,np.sum(t*(1-t),axis=1)))+self.node_error_bound
        lo[valid]=mean-error;hi[valid]=mean+error;self.seconds+=time.perf_counter()-started
        return np.nextafter(lo,-np.inf),np.nextafter(hi,np.inf)

class ImplicitClosingOracle:
    def __init__(self,state,*,floor_z=None,use_cache=True,guard=None):
        self.state=state;self.re=float(state.Rclose);self.scale=float(state.scale);self.um_per_unit=1000/self.scale
        self.floor_z=None if floor_z is None else float(floor_z)
        self.guard=float(guard if guard is not None else max(getattr(state,'numeric_tolerance',0.),2e-12))
        if not np.isfinite(self.guard) or self.guard<0 or (self.floor_z is not None and not np.isfinite(self.floor_z)):raise ValueError('finite floor and nonnegative guard required')
        self.cache=ExactNodalEnvelope(self) if use_cache else None
        self.query_count=0;self.reference_sign_count=0;self.query_seconds=0.
        if hasattr(state,'V'):
            self.bbox=np.array([np.min(state.V,axis=0),np.max(state.V,axis=0)],float)
            if self.floor_z is not None:self.bbox[0,2]=max(self.bbox[0,2],self.floor_z)
        else:self.bbox=np.asarray(state.bbox,float)
    def _signed_D_exact(self,points,force_reference_sign=False,return_geometry=True):
        p=_points(points);started=time.perf_counter()
        if getattr(self.state,'_scene',None) is not None:
            q=self.state._scene.query(p) if return_geometry else dict(squared_distance=self.state._scene.query_squared_distance(p))
            d=np.sqrt(np.maximum(q['squared_distance'],0));inside=np.zeros(len(p),bool);unknown=np.ones(len(p),bool)
            if not force_reference_sign and self.cache is not None:
                lo,hi=self.cache.bounds(p);inside=hi<0;unknown=(lo<=0)&(hi>=0)
            if unknown.any():inside[unknown]=self.state._exact_sign(p[unknown],known_distance=d[unknown]);self.reference_sign_count+=int(unknown.sum())
            q['signed_distance']=np.where(inside,-d,d)
        elif hasattr(self.state,'_query'):
            q=self.state._query(p)
        else:
            q=dict(signed_distance=np.asarray(self.state.signed_D(p),float))
        self.query_count+=len(p);self.query_seconds+=time.perf_counter()-started
        return q
    def phi(self,points,*,return_query=False):
        p=_points(points);q=self._signed_D_exact(p,return_geometry=return_query);v=q['signed_distance']+self.re
        if self.floor_z is not None:v=np.maximum(v,self.floor_z-p[:,2])
        return (v,q) if return_query else v
    def phi_bounds(self,points):
        p=_points(points)
        if self.cache is None:
            v=self.phi(p);return v-self.guard,v+self.guard
        lo,hi=self.cache.bounds(p);lo+=self.re;hi+=self.re
        if self.floor_z is not None:
            floor=self.floor_z-p[:,2];lo=np.maximum(lo,floor-self.guard);hi=np.maximum(hi,floor+self.guard)
        return lo,hi
    def head(self,points,normals,*,radius=None,epsilon_um=0.,serialized_float32=False):
        epsilon_um=require_zero_physical_tolerance(epsilon_um)
        radius=self.re if radius is None else float(radius)
        if not np.isfinite(radius) or radius<=0:raise ValueError('positive finite head radius required')
        p=_points(points);n=_points(normals);length=np.linalg.norm(n,axis=1)
        if np.any(length==0):raise ValueError('nonzero normals required')
        if serialized_float32:
            pp=p.astype(np.float32);nn=n.astype(np.float32);nn=nn/np.linalg.norm(nn,axis=1)[:,None]
            c=(pp+np.float32(radius)*nn).astype(float);ideal=p+radius*n/length[:,None]
        else:c=p+radius*n/length[:,None];ideal=c
        placement_guard=16*np.finfo(np.float32).eps*max(1.,float(np.abs(p).max()),radius) if serialized_float32 else 0.
        v=self.phi(c);upper=(radius-v+self.guard+placement_guard)*self.um_per_unit;lower=(radius-v-self.guard-placement_guard)*self.um_per_unit
        return dict(epsilon_um=epsilon_um,clear=upper<=epsilon_um,bad=lower>epsilon_um,unknown=(lower<=epsilon_um)&(upper>epsilon_um),upper_um=upper,lower_um=lower,centres=c,placement_delta_um=np.linalg.norm(c-ideal,axis=1)*self.um_per_unit,placement_guard_um=placement_guard*self.um_per_unit,contact_phi_um=self.phi(p)*self.um_per_unit)
    def _ray_box(self,o,d):
        parallel=d==0;outside=np.any(parallel&((o<self.bbox[0])|(o>self.bbox[1])),axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):
            a=(self.bbox[0]-o)/d;b=(self.bbox[1]-o)/d
        low=np.where(parallel,-np.inf,np.minimum(a,b));high=np.where(parallel,np.inf,np.maximum(a,b))
        a=np.maximum(0.,np.max(low,axis=1));b=np.min(high,axis=1);valid=~outside&(b>=a)
        return a,b,valid
    def certify_segments(self,origins,directions,*,t_min=None,t_max=None,epsilon_um=0.,max_queries=2000000,max_depth=28,stop_groups=None):
        """Certified maximum true penetration over complete forward bbox rays.

        status: 0=clear, 1=penetration witness > epsilon, 2=unknown.
        Parameter directions need not be unit; interval radius uses |d|.
        A triangle distance convex upper bound additionally certifies long spans.
        """
        epsilon_um=require_zero_physical_tolerance(epsilon_um)
        started=time.perf_counter();o=_points(origins);d=_points(directions)
        if o.shape!=d.shape or np.any(np.linalg.norm(d,axis=1)==0):raise ValueError('matching nonzero ray directions required')
        n=len(o);a,b,valid=self._ray_box(o,d)
        groups=None if stop_groups is None else np.asarray(stop_groups)
        if groups is not None and groups.shape!=(n,):raise ValueError('one stop group per ray required')
        if t_min is not None:a=np.maximum(a,np.broadcast_to(t_min,(n,)))
        if t_max is not None:b=np.minimum(b,np.broadcast_to(t_max,(n,)))
        valid&=b>=a;status=np.zeros(n,np.uint8);status[valid]=2;lower=np.zeros(n);upper=np.zeros(n);upper[valid]=np.inf
        witness_point=np.full((n,3),np.nan);witness_lower=np.zeros(n)
        ids=np.flatnonzero(valid);aa=a[ids];bb=b[ids];depth=np.zeros(len(ids),int);eps=epsilon_um/self.um_per_unit;queries=0;rounds=0;triangle_cleared=0;max_pending=0
        unresolved_max=np.zeros(n);depth_unknown=np.zeros(n,bool)
        while len(ids) and queries<max_queries:
            max_pending=max(max_pending,len(ids));remaining=max_queries-queries
            if len(ids)>remaining:break
            rounds+=1;mid=(aa+bb)/2;xyz=o[ids]+mid[:,None]*d[ids];radius=(bb-aa)/2*np.linalg.norm(d[ids],axis=1)
            # Exact queries share the immutable scene. Cache gives sign proofs;
            # numerical sign ambiguity explicitly falls back to CPU reference.
            phi,q=self.phi(xyz,return_query=True);queries+=len(xyz)
            if not np.isfinite(phi).all():raise RuntimeError('nonfinite exact Phi cannot certify clearance')
            pl=np.maximum(0.,-phi-self.guard);pu=np.maximum(0.,-phi+self.guard)
            np.maximum.at(lower,ids,pl)
            bound=pu+radius
            if 'face' in q and hasattr(self.state,'F'):
                face=np.asarray(q['face'],int);tri=self.state.V[self.state.F[face]]
                left=o[ids]+aa[:,None]*d[ids];right=o[ids]+bb[:,None]*d[ids]
                cp_a=trimesh.triangles.closest_point(tri,left);cp_b=trimesh.triangles.closest_point(tri,right)
                ub=np.maximum(np.linalg.norm(left-cp_a,axis=1),np.linalg.norm(right-cp_b,axis=1))-self.re+self.guard
                ub=np.maximum(0.,ub)
                if self.floor_z is not None:ub=np.minimum(ub,np.maximum(0.,np.maximum(left[:,2],right[:,2])-self.floor_z+self.guard))
                ub=np.where(np.isfinite(ub),ub,np.inf)
                triangle_cleared+=int(np.sum((bound>eps)&(ub<=eps)));bound=np.minimum(bound,ub)
            np.maximum.at(unresolved_max,ids,bound)
            bad=pl>eps;status[ids[bad]]=1
            witness_point[ids[bad]]=xyz[bad];witness_lower[ids[bad]]=pl[bad]
            if groups is not None and bad.any():
                rejected=np.unique(groups[ids[bad]]);pruned=np.isin(groups,rejected)&(status==2);depth_unknown[pruned]=True
                group_alive=~np.isin(groups[ids],rejected)
            else:group_alive=np.ones(len(ids),bool)
            keep=(bound>eps)&~bad&(depth<max_depth)&(status[ids]!=1)&group_alive
            stopped=(bound>eps)&~bad&(depth>=max_depth)
            depth_unknown[ids[stopped]]=True
            split_ids=ids[keep];left_a=aa[keep];right_b=bb[keep];middle=mid[keep];dd=depth[keep]+1
            ids=np.r_[split_ids,split_ids];aa=np.r_[left_a,middle];bb=np.r_[middle,right_b];depth=np.r_[dd,dd]
            # Remove every sibling once a penetration witness rejects its ray.
            alive=status[ids]!=1;ids=ids[alive];aa=aa[alive];bb=bb[alive];depth=depth[alive]
        pending=np.zeros(n,bool);pending[ids]=True
        status[(status==2)&~pending&~depth_unknown]=0
        upper[status==0]=eps;upper[status!=0]=np.inf
        return dict(status=status,clear=status==0,bad=status!=0,penetrating=status==1,unknown=status==2,lower_um=lower*self.um_per_unit,upper_um=upper*self.um_per_unit,witness_point=witness_point,witness_penetration_lower_um=witness_lower*self.um_per_unit,queries=queries,rounds=rounds,triangle_cleared_intervals=triangle_cleared,max_pending_intervals=max_pending,seconds=time.perf_counter()-started,epsilon_um=epsilon_um,complete_bbox=True)

class LegacyCollisionEntryPointError(RuntimeError):
    """An old whole-ball/native-binary consumer cannot define the current tool."""


def _reject_legacy_entry_point():
    raise LegacyCollisionEntryPointError(
        'Legacy whole-ball/native-binary collision entry points are disabled in this runtime. '
        'Use observe.observe with ToolGeometry and GPURayOracle for the current R1, '
        '13 mm tool and horizontal-inclusive 401 directions. The production path '
        'samples tool centres on D and tests shaft/holder against current C, '
        'with zero physical penetration tolerance and UNKNOWN counted as bad.')


def export_native_rays(points,normals,*,direction_mask=None,directory=None):
    """Disabled legacy R2/L50 binary export; production uses ToolGeometry in memory."""
    _reject_legacy_entry_point()


def certify_native_records(oracle,raw,**kwargs):
    raw=np.asarray(raw)
    if raw.ndim!=2 or raw.shape[1]!=10:raise ValueError('native Nx10 records required')
    result=oracle.certify_segments(raw[:,4:7],raw[:,7:10],**kwargs)
    result['target']=raw[:,0].astype(int);result['direction']=raw[:,1].astype(int);result['component']=raw[:,2].astype(int);result['sample']=raw[:,3].astype(int)
    return result

def main():
    """Reject the obsolete standalone whole-ball CLI instead of silently using R2/L50."""
    _reject_legacy_entry_point()


def evaluate_contacts(oracle,points,normals,*,epsilon_um=0.,max_directions=401,
                      max_queries_per_direction_batch=2000000,target_batch=32,
                      directory=None,progress=None):
    """Disabled legacy evaluator with a surface-normal eligibility gate.

    The current observation implementation uses D centres, all upper closed
    hemisphere axes and ToolGeometry, without a normal hard veto.  Keeping a
    callable compatibility boundary gives a clear error to old scripts rather
    than applying an inconsistent tool, normal gate or head check.
    """
    require_zero_physical_tolerance(epsilon_um)
    _reject_legacy_entry_point()

if __name__=='__main__':main()
