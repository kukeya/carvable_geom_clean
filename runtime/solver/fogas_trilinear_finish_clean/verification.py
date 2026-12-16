"""Certified U0 burial and collision-driven local obstacle queries."""
import cg_native as _cg
import numpy as np
from time import perf_counter
from .field import H

BURY_MM=.002


def burial(field,points,rows):
    points=np.asarray(points,float).reshape(-1,3)
    feet,lo,hi,ok=field.closest_zero(points)
    inside=field.distance(points)<0
    floor=points[:,2]>field.z_min
    threshold=field.radius+BURY_MM
    ambiguous=(lo<threshold)&(hi>=threshold)
    if ambiguous.any():
        f,l,h,c=field.closest_zero(points[ambiguous],tolerance_mm=.00002)
        feet[ambiguous],lo[ambiguous],hi[ambiguous],ok[ambiguous]=f,l,h,c
    # The distance bracket, not a rounded nearest point estimate, decides.
    covered=inside&floor&np.isfinite(lo)&np.isfinite(hi)&(lo>=threshold)
    rows_out=[]
    def number(x):return float(x) if np.isfinite(x) else None
    for i,row in enumerate(rows):
        rows_out.append(dict(row=int(row),point_mm=points[i].tolist(),inside_D=bool(inside[i]),
                   above_floor=bool(floor[i]),nearest_certified=bool(ok[i]),covered=bool(covered[i]),
                   q_near_mm=feet[i].tolist() if ok[i] else None,
                   burial_lower_um=number((lo[i]-field.radius)*1000),burial_upper_um=number((hi[i]-field.radius)*1000)))
    return covered,rows_out


class LocalObstacle:
    def __init__(self,raw,controls,context,progress=None):
        self.raw,self.controls,self.context,self.progress=raw,controls,context,progress
        self.cache={}
        self.seconds=0.;self.batches=0;self.nodes=0
    def prepare(self,points):
        p=np.asarray(points,float).reshape(-1,3)
        if not len(p):return
        if all(tuple(q) in self.cache for q in p):return
        missing=np.array([q for q in np.unique(p,axis=0) if tuple(q) not in self.cache])
        if not len(missing):return
        start=perf_counter();prior=None
        if self.progress is not None:
            prior=self.progress.phase;self.progress('local_obstacle_attribution',query_points=len(missing))
        try:
            f=self.raw.snapshot()
            blocks=np.unique(np.floor(missing/(16*H)).astype(int),axis=0)
            res=self.context.reinitialize(f,self.controls.centers,self.controls.outer,selection=blocks,query_points=missing)
            self.cache.update(zip(map(tuple,missing),f.distance(missing)))
            self.batches+=1;self.nodes+=res.get('redistanced_nodes',0)
        finally:
            self.seconds+=perf_counter()-start
            if prior is not None:self.progress(prior)
    def __call__(self,points):
        self.prepare(points)
        return np.array([self.cache[tuple(p)] for p in points])

"""Joint-tolerance whole-tool tests on an implicit eroded workpiece, in millimetres.

The two guards below bound the solid directly. A clear box cannot contain a
strict joint witness. A blocked box must produce world coordinates that pass
both original predicates. Resource/precision exits are binary failures with
separate evidence and can never create a geometric mutual-collision record.
"""
from dataclasses import dataclass
from itertools import product
import json
import time
from pathlib import Path

import numpy as np

from . import TOL_MM as EPS
BITS = np.asarray(list(product((0, 1), repeat=3)), dtype=np.int64)
CATEGORIES = ('uncovered_u0_or_c0_seam', 'fairing_bulge_collision',
              'carving_hull_mutual_collision', 'other_residual')



def _host(data):
    return np.asarray(data.get() if hasattr(data, 'get') else data)


def _points(data):
    return np.asarray(data, dtype=np.float64).reshape(-1, 3)


def _call(fn, points):
    return _host(fn(points)).reshape(-1)


def _base(field, points):
    return _call(field.base_distance, points)




def _counts():
    return dict.fromkeys(CATEGORIES, 0)


@dataclass
class Verdict:
    failed: bool
    component: str = ''
    witness: object = None
    depth_um: float = 0.
    reason: str = ''


class IntervalScene:
    """Dyadic octree sharing world-grid boundaries and caching field brackets."""

    def __init__(self, field, bounds, *, budget=32000, leaf=1e-5):
        self.field = field
        self.h = float(field.h)
        self.radius = float(field.radius)
        self.z_min = float(field.z_min)
        self.bounds = np.asarray(bounds, dtype=float)
        if self.bounds.shape != (2, 3) or not np.isfinite(self.bounds).all() or np.any(np.diff(self.bounds,axis=0)<=0):
            raise ValueError('full workpiece bounds must be finite and ordered')
        defaults = _cg.defaults()
        self.length = defaults['tool_length_mm']
        self.holder = defaults['holder_outer_radius_mm']
        self.budget = budget
        self.leaf = leaf
        self.keys = _host(field.keys).astype(np.int64).reshape(-1, 3)
        changed = np.any(field.values != field.base_values, axis=(1,2,3))
        self.all_rows = {tuple(k):i for i,k in enumerate(self.keys)}
        self.slope_bounds = {}
        self.ids = {tuple(self.keys[i]): i for i in np.flatnonzero(changed)}
        self.keys = self.keys[changed]
        self.values = field.values
        self.bricks = {}
        self.brackets = {}
        self.root_level = max(4, int(np.ceil(np.log2(np.max(self.bounds[1]-self.bounds[0])/self.h))))
        width = 2.**self.root_level*self.h
        low, high = np.floor(self.bounds[0]/width).astype(int), np.ceil(self.bounds[1]/width).astype(int)
        self.roots = np.asarray(list(product(*(range(a,b) for a,b in zip(low,high)))), dtype=np.int64)
        self.aggregate = {}
        if len(self.keys):
            mins = _host(self.values[changed].min(axis=(1, 2, 3)))-np.sqrt(3)*self.h/2-2e-6
            maxs = _host(self.values[changed].max(axis=(1, 2, 3)))
            for level in range(4,self.root_level+1):
                parents = self.keys // (2**(level-4))
                unique, ids = np.unique(parents,axis=0,return_inverse=True)
                lower = np.full(len(unique),np.inf)
                upper = np.full(len(unique),-np.inf)
                np.minimum.at(lower,ids,mins)
                np.maximum.at(upper,ids,maxs)
                self.aggregate[level] = dict(zip(map(tuple,unique),zip(lower,upper)))
        self.stats = dict(poses=0, octree_nodes=0, ray_clears=0, edited_ray_clears=0, grazing_intervals=0, exhausted=0, min_leaf=0)

    def brick(self, index):
        if index not in self.bricks:
            self.bricks[index] = _host(self.values[index])
        return self.bricks[index]

    def intervals(self, level, keys):
        width = 2.**level*self.h
        keys = np.asarray(keys,np.int64).reshape(-1,3)
        cache = self.brackets.setdefault(level,{})
        result = np.empty((len(keys),2))
        pending = []
        positions = []
        for i,k in enumerate(keys):
            value = cache.get(tuple(k))
            if value is None:
                positions.append(i)
                pending.append(k)
            else:
                result[i] = value
        if not pending:
            return result
        new = np.asarray(pending)
        centers = (new+.5)*width
        base = _base(self.field, centers)
        r = width*np.sqrt(3.)/2
        limits = np.column_stack((base-r,base+r))
        for i,k in enumerate(new):
            if level>=4:
                bounds = self.aggregate.get(level,{}).get(tuple(k))
                if bounds is not None:
                    limits[i] = min(limits[i,0],bounds[0]), max(limits[i,1],bounds[1])
            else:
                block_div = 2**(4-level)
                index = self.ids.get(tuple(k//block_div))
                if index is not None:
                    brick = self.brick(index)
                    local = (k%block_div)*(2.**level)
                    node = np.floor(local).astype(int)
                    if level>=0:
                        side = 2**level
                        cells = brick[tuple(slice(x,x+side+1) for x in node)]
                        base_cells = self.field.base_values[index][tuple(slice(x,x+side+1) for x in node)]
                        if np.any(cells != base_cells):
                            delta=cells.astype(float)-base_cells
                            from .field import interval
                            limits[i]=interval(*limits[i],delta.min(),delta.max(),cells.min(),cells.max(),self.h)
                    else:
                        corner = brick[tuple((node+BITS).T)]
                        old=self.field.base_values[index][tuple((node+BITS).T)]
                        if np.array_equal(corner,old):continue
                        frac=(local-node)+BITS*(2.**level)
                        weights=np.prod(np.where(BITS[None],frac[:,None],1-frac[:,None]),axis=2)
                        values=weights@corner
                        delta=weights@(corner.astype(float)-old)
                        from .field import interval
                        limits[i]=interval(*limits[i],delta.min(),delta.max(),values.min(),values.max(),self.h)
        low = new*width
        limits[:,0] = np.maximum(limits[:,0]+self.radius, self.z_min-(low[:,2]+width))
        limits[:,1] = np.maximum(limits[:,1]+self.radius, self.z_min-low[:,2])
        # Outward round in millimetres, including coordinate reconstruction.
        guard = 128*np.finfo(float).eps*(1+np.abs(centers).max(axis=1)+np.abs(limits).max(axis=1))
        limits[:,0] -= guard
        limits[:,1] += guard
        for i,k,v in zip(positions,new,limits):
            cache[tuple(k)] = tuple(v)
            result[i] = v
        return result

    def tool(self, points, q, u):
        rel = points-q
        axial = rel@u
        radial = np.linalg.norm(rel-axial[:,None]*u,axis=1)
        return np.column_stack((np.linalg.norm(rel,axis=1)-self.radius,
                                np.maximum(radial-self.radius,-axial),
                                np.maximum(radial-self.holder,self.length-axial)))

    def _trilinear_ray_lower(self,q,u,start,stop):
        """Minimum of each cubic restricted to a world voxel of a ray.

        The piecewise trilinear extension includes unchanged node samples
        inside allocated bricks. The exact baseline is certified separately.
        Missing bricks invalidate this accelerator and trigger octree tests.
        """
        q,u=np.asarray(q,float),np.asarray(u,float)
        x0,x1=q+start*u,q+stop*u
        knots=[float(start),float(stop)]
        for axis in range(3):
            if abs(u[axis])<1e-15:
                continue
            lo=int(np.floor(min(x0[axis],x1[axis])/self.h))
            hi=int(np.ceil(max(x0[axis],x1[axis])/self.h))
            t=(np.arange(lo,hi+1)*self.h-q[axis])/u[axis]
            knots.extend(t[(t>start)&(t<stop)].tolist())
        knots=np.unique(knots)
        intervals=zip(knots[:-1],knots[1:]) if len(knots)>1 else [(start,stop)]
        minimum=np.inf
        for a,b in intervals:
            cell=np.floor((q+(a+b)*.5*u)/self.h).astype(int)
            idx=self.all_rows.get(tuple(cell//16))
            if idx is None:
                return -np.inf
            vals=self.brick(idx)[tuple((cell%16+BITS).T)].astype(float)
            frac=np.clip((q+a*u)/self.h-cell,0.,1.)
            frac_end=np.clip((q+b*u)/self.h-cell,0.,1.)
            # w_k(s) is affine for each Cartesian coordinate. Multiplication
            # gives the cubic coefficients exactly up to double arithmetic.
            start_w=np.where(BITS,frac,1.-frac)
            slope=np.where(BITS,frac_end-frac,frac-frac_end)
            c0=np.prod(start_w,axis=1)
            c1=np.zeros(8); c2=np.zeros(8)
            for k in range(3):
                j,l=(k+1)%3,(k+2)%3
                c1+=slope[:,k]*start_w[:,j]*start_w[:,l]
                c2+=start_w[:,k]*slope[:,j]*slope[:,l]
            polynomial=np.array([vals@c0,vals@c1,vals@c2,vals@np.prod(slope,axis=1)])
            derivative=np.array([3*polynomial[3],2*polynomial[2],polynomial[1]])
            critical=np.roots(np.trim_zeros(derivative,'f')) if derivative.any() else []
            ts=[0.,1.]+[float(t.real) for t in critical if abs(t.imag)<1e-9 and 0<t.real<1]
            values=np.polynomial.polynomial.polyval(ts,polynomial)
            guard=1e-10*(1+np.max(np.abs(vals))+np.linalg.norm(q))
            minimum=min(minimum,float(np.min(values)-guard))
        return minimum

    def _edited_ray_clear(self,q,u,stop):
        """Transfer the exact axis minimum to the finite shaft cross section.

        A local Lipschitz constant bounds the actual trilinear extension
        throughout the convex hull of the candidate cell and ray segment.
        This avoids relying on generic trilinear distances being unit speed.
        """
        low,high=self._material_bricks()
        if not len(low):
            return True
        mid=(low+high)*.5
        half=(high-low)*.5
        t=(mid-q)@u
        a=np.clip(t-np.abs(u)@half.T,0.,stop)
        b=np.clip(t+np.abs(u)@half.T,0.,stop)
        rc=np.linalg.norm((mid-q)-np.clip(t,0.,stop)[:,None]*u,axis=1)
        possible=np.flatnonzero(rc-np.linalg.norm(half,axis=1)<=self.radius-EPS+1e-11)
        # The legacy cubic slope certificate applies only to a trilinear ray.
        # A ray touching the edited neighbourhood goes to the interval solver.
        if len(possible) and not self.field.legacy_hard:
            return False
        for k in possible:
            begin,end=q+a[k]*u,q+b[k]*u
            lo=np.floor(np.minimum.reduce([low[k],begin,end])/(16*self.h)).astype(int)
            hi=np.floor(np.maximum.reduce([high[k],begin,end])/(16*self.h)).astype(int)
            lipschitz=0.
            for brick in product(*(range(j,l+1) for j,l in zip(lo,hi))):
                index=self.all_rows.get(brick)
                if index is None:
                    return False
                if index not in self.slope_bounds:
                    vol=self.brick(index).astype(float)
                    bound=[np.abs(np.diff(vol,axis=d)).max()/self.h for d in range(3)]
                    self.slope_bounds[index]=np.linalg.norm(bound)+1e-10
                lipschitz=max(lipschitz,self.slope_bounds[index])
            lower=self._trilinear_ray_lower(q,u,a[k],b[k])
            if lower-lipschitz*(self.radius-EPS)<-self.radius-EPS+1e-10:
                return False
        if len(possible):
            self.stats['edited_ray_clears']+=1
        return True

    def _base_ray(self,q,u):
        """Positive ray clearance in D0 by certified 1D interval subdivision.

        For a true D0 SDF the r-epsilon neighbourhood of a ray with d >=
        -2 epsilon cannot intersect d < -r-epsilon. This certifies the ball
        and shaft together. Edited brick AABBs must miss that neighbourhood.
        Otherwise the 3-D test takes over without assuming unit gradients.
        """
        extent = np.where(u>=0,self.bounds[1],self.bounds[0])-q
        stop = max(0.,float(extent@u))
        left, right = np.array([0.]),np.array([stop])
        for _ in range(20):
            center = (left+right)/2
            d = _base(self.field,q+center[:,None]*u)
            if np.any(d < -2*EPS) or len(center)>4096:
                return False
            pending = d-(right-left)/2 < -2*EPS+1e-11
            if not pending.any():
                return self._edited_ray_clear(q,u,stop)
            left,mid,right = left[pending],center[pending],right[pending]
            left,right = np.r_[left,mid],np.r_[mid,right]
        return False


    def _material_bricks(self):
        """Enclose all changed cells admitting strict workpiece penetration."""
        if hasattr(self, '_edit_boxes'):
            return self._edit_boxes
        lows, highs = [], []
        for key in self.keys:
            i = self.ids[tuple(key)]
            val, base = self.brick(i), self.field.base_values[i]
            changed = np.zeros((16,16,16), bool)
            low = np.full((16,16,16), np.inf)
            for a,b,c in BITS:
                sl = np.s_[a:a+16,b:b+16,c:c+16]
                changed |= val[sl] != base[sl]
                np.minimum(low,val[sl],out=low)
            ids = np.argwhere(changed & (low-np.sqrt(3)*self.h/2-2e-6+self.radius <= -EPS+1e-10))
            if len(ids):
                start = (key*16+ids.min(axis=0))*self.h
                stop = (key*16+ids.max(axis=0)+1)*self.h
                start[2] = max(start[2],self.z_min+EPS)
                if np.all(stop>=start):
                    lows.append(start); highs.append(stop)
        self._edit_boxes = _points(lows), _points(highs)
        return self._edit_boxes

    def edit_disjoint(self, q, u, *, shaft_part=True, holder_part=True, boxes=None):
        """Bound all edited -R cells against the ball, shaft AND holder."""
        lo, hi = self._material_bricks() if boxes is None else boxes
        q, u = _points(q),_points(u)
        result = np.ones(len(q),bool)
        # Conservative radial and axial half-widths for each voxel group.
        # Batch over poses and blocks so allocations are bounded.
        for start in range(0,len(q),512):
            centers, axes = q[start:start+512],u[start:start+512]
            clear = np.ones(len(centers),bool)
            for offset in range(0,len(lo),128):
                rows = np.flatnonzero(clear)
                if not len(rows):
                    break
                lower,upper = lo[offset:offset+128],hi[offset:offset+128]
                half = (upper-lower)*.5
                relative = ((lower+upper)*.5)[None] - centers[rows,None]
                axial = np.einsum('ijk,ik->ij',relative,axes[rows])
                sphere = np.linalg.norm(half,axis=1)
                radial = np.linalg.norm(relative-axial[:,:,None]*axes[rows,None],axis=2)
                axial_upper = axial+np.abs(axes[rows])@half.T
                ball = np.linalg.norm(relative,axis=2)-sphere <= self.radius-EPS+1e-10
                shaft = (radial-sphere <= self.radius-EPS+1e-10)&(axial_upper>=EPS-1e-10)
                holder = (radial-sphere <= self.holder-EPS+1e-10)&(axial_upper>=self.length+EPS-1e-10)
                clear[rows] &= ~(((ball|shaft)&shaft_part)|(holder&holder_part)).any(axis=1)
            result[start:start+len(clear)] = clear
        return result

    def _build_guard(self):
        """Build a conservative native-C volume, coalescing strictly solid nodes."""
        import cupy as cp
        packed,children,centers_phi=[],[],[]
        keys=self.roots
        offset=0
        for level in range(self.root_level,3,-1):
            width=self.h*2.**level
            limits=self.intervals(level,keys)
            potential=limits[:,0] <= -EPS
            split=potential & (limits[:,1]>=-EPS) & (level>4)
            links=np.full(len(keys),-1,np.int32)
            links[potential]=-2
            links[split]=offset+len(keys)+8*np.arange(split.sum())
            packed.append(np.column_stack(((keys+.5)*width,np.full(len(keys),width*.5))))
            centers_phi.append(_call(self.field.workpiece,(keys+.5)*width))
            children.append(links)
            offset+=len(keys)
            if not split.any():
                break
            keys=(keys[split,None,:]*2+BITS).reshape(-1,3)
        self.guard_centers=np.concatenate(packed)
        self.guard_field=np.concatenate(centers_phi)
        boxes=cp.asarray(self.guard_centers)
        indices=cp.asarray(np.concatenate(children))
        kernel=_cg.kernel('verify_guard', 'possible_components')
        self.stats['guard_volume_nodes']=len(boxes)
        self._guard_arrays=boxes,indices,kernel
        self._strict_kernel=_cg.kernel('verify_guard', 'strict_centers')
        self._guard_phi=cp.asarray(self.guard_field)

    def guard_components(self,q,u):
        if self.field.backend != 'cupy':
            return np.full(len(q),3,np.uint8)
        import cupy as cp
        if not hasattr(self,'_guard_arrays'):
            self._build_guard()
        boxes,indices,kernel=self._guard_arrays
        flags=cp.empty(len(q),cp.uint8)
        if len(q):
            kernel(((len(q)+127)//128,),(128,),
                   (cp.asarray(q,order="C"),cp.asarray(u,order="C"),np.int32(len(q)),
                    boxes,indices,np.int32(len(self.roots)),np.float64(self.radius),
                    np.float64(self.length),np.float64(self.holder),np.float64(EPS),flags))
        return flags.get()

    def strict_pose_batch(self,q,u):
        """Retrieve an interior witness for any cheaply certifiable blocked axis."""
        import cupy as cp
        if not hasattr(self,'_guard_arrays'):
            self._build_guard()
        boxes,indices,_=self._guard_arrays
        ids=cp.empty(len(q),cp.int32)
        self._strict_kernel(((len(q)+127)//128,),(128,),
                (cp.asarray(q,order='C'),cp.asarray(u,order='C'),np.int32(len(q)),boxes,indices,
                 self._guard_phi,np.int32(len(self.roots)),np.float64(self.radius),
                 np.float64(self.length),np.float64(self.holder),np.float64(EPS),ids))
        return ids.get()

    def guard_witness(self,q,u,node):
        w=self.guard_centers[node,:3]
        tool=self.tool(w[None],q,u)[0]
        part=int(np.argmin(tool))
        depth=-max(self.guard_field[node],tool[part])
        if depth<=EPS:
            return None
        return Verdict(True,('ball','shaft','holder')[part],w,float(depth*1000))

    def quick_batch(self,q,u):
        """GPU volume guard followed by continuous D0 ray proofs."""
        q,u = _points(q),_points(u)
        flags = self.guard_components(q,u)
        end = np.sum((np.where(u>=0,self.bounds[1],self.bounds[0])-q)*u,axis=1)
        done=[]
        for component,radius,begin in ((1,self.radius,0.),(2,self.holder,self.length+EPS)):
            proven = (flags&component)==0
            if component==2:
                proven |= end<begin-1e-10
            needed=np.flatnonzero(~proven)
            eligible=self.edit_disjoint(q[needed],u[needed],shaft_part=component==1,holder_part=component==2)
            rows=needed[eligible]
            for first in range(0,len(rows),8192):
                ids = rows[first:first+8192]
                pos = np.full(len(ids),begin)
                pending = np.ones(len(ids),bool)
                for _ in range(96):
                    k = np.flatnonzero(pending)
                    if not len(k):
                        break
                    sample = q[ids[k]]+pos[k,None]*u[ids[k]]
                    step = _base(self.field,sample) - (radius-self.radius-2*EPS) - 1e-10
                    proceed = step>1e-9
                    pos[k] += np.maximum(0,step)
                    reached = proceed & (pos[k]>=end[ids[k]])
                    proven[ids[k[reached]]] = True
                    pending[k] = proceed & ~reached
            done.append(proven)
        return done[0]&done[1]

    def pose(self, q, u, *, ball_only=False):
        q,u = np.asarray(q,dtype=float),np.asarray(u,dtype=float)
        if not np.isfinite(q).all() or abs(np.linalg.norm(u)-1.)>1e-7:
            raise ValueError('invalid center or axis')
        u = u/np.linalg.norm(u)
        self.stats['poses'] += 1
        mask = np.array([True,not ball_only,not ball_only])
        if self._base_ray(q,u):
            mask[:2] = False
            self.stats['ray_clears'] += 1
        far = np.where(u>=0,self.bounds[1],self.bounds[0])
        if (far-q)@u <= self.length+EPS-1e-11:
            mask[2] = False
        if not mask.any():
            return Verdict(False)
        level, keys, checked = self.root_level,self.roots,0
        while len(keys):
            width = self.h*2.**level
            centers = (keys+.5)*width
            tool = self.tool(centers,q,u)
            active = tool[:,mask].min(axis=1)-np.sqrt(3.)*width/2 <= -EPS+1e-11
            active &= np.all((centers+width/2 >= self.bounds[0]) & (centers-width/2 <= self.bounds[1]),axis=1)
            keys, centers, tool = keys[active],centers[active],tool[active]
            if not len(keys):
                return Verdict(False)
            lower = self.intervals(level,keys)[:,0]
            possible = lower < -EPS
            keys,centers,tool = keys[possible],centers[possible],tool[possible]
            if not len(keys):
                return Verdict(False)
            checked += len(keys)
            self.stats['octree_nodes'] += len(keys)
            strict = np.flatnonzero(tool[:,mask].min(axis=1)<-EPS)
            if len(strict):
                phi = _call(self.field.workpiece,centers[strict])
                joint = -np.maximum(phi,tool[strict][:,mask].min(axis=1))
                hit = int(np.argmax(joint))
                if joint[hit]>EPS:
                    index = strict[hit]
                    parts = np.flatnonzero(mask)
                    part = parts[np.argmin(tool[index,mask])]
                    return Verdict(True, ('ball','shaft','holder')[part],centers[index],float(joint[hit])*1000)
            if checked>=self.budget or width<=self.leaf:
                reason = 'exhausted' if checked>=self.budget else 'min_leaf'
                self.stats[reason] += 1
                return Verdict(True,reason=reason)
            level -= 1
            keys = (keys[:,None]*2+BITS).reshape(-1,3)
        return Verdict(False)


def _unit(field, points):
    grad = _host(field.gradient(points)).reshape(-1,3)
    norm = np.linalg.norm(grad,axis=1)
    return np.divide(grad,norm[:,None],out=np.zeros_like(grad),where=norm[:,None]>1e-10)








def classify(field, controls, obstacle_distance, p, q, verdict):
    """Classify at the physical witness in C; use D feet for support labels."""
    if verdict.witness is None:
        return 'other_residual', None
    w = np.asarray(verdict.witness,float)
    samples = np.stack((p,w))
    c0 = np.maximum(_base(field,samples)+field.radius,field.z_min-samples[:,2])
    # A strict witness in original platform material does not depend on
    # the obstacle cache or a reconstructed D-space direction.
    if c0[1]<=0.:
        return CATEGORIES[0], q
    obs_w=max(_call(obstacle_distance,w[None])[0]+field.radius,field.z_min-w[2])
    source_alpha=float(controls.alpha(q[None])[0])
    if hasattr(field,'closest_zero'):
        feet,_,_,valid=field.closest_zero(w[None])
        foot=feet[0] if valid[0] else None
    else:
        foot=None
    if obs_w>=0. and _call(field.workpiece,w[None])[0]<-EPS:
        return CATEGORIES[1], foot
    if foot is not None and source_alpha>.99 and controls.alpha(foot[None])[0]>.99 and c0[0]>0. and c0[1]>0. and obs_w<0. and max(_call(obstacle_distance,p[None])[0]+field.radius,field.z_min-p[2])<=EPS:
        return CATEGORIES[2], foot
    return CATEGORIES[3], foot


def _empty_suite():
    return dict(passed=0,failed=0,counts=_counts(),max_mutual_depth_um=0.,
                binary_collapsed=0,geometric_failures=0,ball_contact_errors=0,
                ball_penetrations=0, ball_unresolved=0, center_inside_D=0,
                unresolved_axis_searches=0, tested_poses=0)


def _pose_brackets(scene,axes,rows,stats):

    q,u,only,lower,clear,targets=[],[],[],[],[],[]
    def add(rec,axis,ball,lb,passed,target):
        q.append(rec['center_mm']);u.append(axis);only.append(ball);lower.append(lb or 0.)
        clear.append(passed);targets.append(target)
    for r in rows:
        r['mechanical_brackets']=[]
        if r['center_mm'] is None:
            r['undefined_ball_center']=True
            continue
        full=[a for a in r['axis_witnesses'] if a['axis_index']>=0]
        for a in full:
            item=dict(scope='whole_tool',axis_index=a['axis_index'])
            r['mechanical_brackets'].append(item)
            add(r,a['axis'],False,a['penetration_um'],False,item)
        ball=r['independent_ball']
        lb=max((a['penetration_um'] for a in full if a['component']=='ball' and a['witness_mm'] is not None),default=0.)
        if ball and ball['joint_depth_um'] is not None:
            lb=max(lb,ball['joint_depth_um'])
        item=dict(scope='ball_only',axis_index=None)
        r['mechanical_brackets'].append(item)
        add(r,[0.,0.,1.],True,lb,bool(ball and not ball['failed']),item)
    if q:
        b=joint_penetration_brackets(scene,q,u,only,lower,clear)
        for j,item in enumerate(targets):
            part=int(b['lower_component_index'][j])
            raw=b['lower_witness_mm'][j]
            item.update(lower_um=float(b['lower_um'][j]),upper_um=float(b['upper_um'][j]),
                        lower_source=str(b['lower_source'][j]),upper_source=str(b['upper_source'][j]),
                        lower_witness_mm=raw.tolist() if np.isfinite(raw).all() else None,
                        lower_witness_component=('ball','shaft','holder')[part] if 0<=part<3 else None)
        stats['penetration_bracket_diagnostics']=b['diagnostics']
    _summarize_brackets(rows,stats)


def _summarize_brackets(rows,stats):
    for scope,key in [('whole_tool','whole_tool_max_joint_depth_bracket_um'),('ball_only','ball_max_joint_depth_bracket_um')]:
        lows=[0.] if stats['passed'] else []
        highs=[EPS*1000] if stats['passed'] else []
        missing=0
        for r in rows:
            items=[item for item in r['mechanical_brackets'] if item['scope']==scope]
            if not items:
                missing+=1
            lows.extend(x['lower_um'] for x in items)
            highs.extend(x['upper_um'] for x in items)
        lower=max(lows,default=None)
        measured=max(highs,default=None)
        upper=None if missing else measured
        status=('proved_exceeds_tolerance' if lower is not None and lower>EPS*1000 else
                'all_assessed_and_proved_within_tolerance' if upper is not None and upper<=EPS*1000 else
                'some_poses_unassessed' if missing else 'interval_straddles_tolerance' if upper is not None else 'no_sites')
        stats[key]=dict(lower_um=lower,tested_upper_um=measured,upper_um=upper,unassessed_sites=missing,
                        scope=scope,threshold_verdict=status)
    stats['certified_max_penetration_upper_um']=stats['whole_tool_max_joint_depth_bracket_um']['upper_um']
    stats['ball_joint_penetration_upper_um']=stats['ball_max_joint_depth_bracket_um']['upper_um']


def _run_sites(scene, axes, p, q, axes_for, *, label, controls, obstacle, actions, records, output=None, preferred=None, no_center=None, invalid_registration=None, feedback_mask=None):
    """A clear search may exit at its first certified axis. Failures test all."""
    stats=_empty_suite()
    chosen=np.full(len(p),-1,int)
    no_center=np.zeros(len(p),bool) if no_center is None else np.asarray(no_center,bool)
    invalid_registration=np.zeros(len(p),bool) if invalid_registration is None else np.asarray(invalid_registration,bool)
    feedback_mask=np.ones(len(p),bool) if feedback_mask is None else np.asarray(feedback_mask,bool)
    if len(p):
        f=_call(scene.field.workpiece,p)
        d=_call(scene.field.distance,q)
        native_contact=(p[:,2]<scene.field.z_min)|(scene.field.distance(p)>=0) if label=='B' else np.abs(f)>EPS
        center_tol=.001 if label=='B' else EPS
        contact_bad=invalid_registration|no_center|native_contact|(np.abs(d)>center_tol)|(np.abs(np.linalg.norm(q-p,axis=1)-scene.radius)>EPS)
    quick_axis = np.full(len(p),-1,int)
    batch_failures=None
    batch_balls={}
    if len(p) and scene.field.backend=='cupy':


        if not hasattr(scene,'wave'):
            owner=getattr(scene.field.base,'__self__',None)
            native=getattr(owner,'query',None)
            if not (hasattr(native,'module') and hasattr(native,'arrays')):
                native=None
            scene.wave=Wave(scene,native)
        wave=scene.wave
        prev_boxes,prev_poses=wave.boxes,wave.queries
        chosen,batch_failures,batch_balls,measure=batch_sites(
            wave,axes,p,q,axes_for,contact_bad,preferred=preferred,label=label,no_center=no_center)
        scene.stats['octree_nodes']+=wave.boxes-prev_boxes
        scene.stats['poses']+=wave.queries-prev_poses
        scene.stats['wave_unique_field_evaluations']=wave.field_evaluations
        scene.stats['wave_robust_base_fallbacks']=wave.fallbacks
        quick_axis=chosen
        stats.update(measure)
        stats['passed']=int(np.sum(chosen>=0))
        pass
    if len(p) and label=='B':stats['max_native_surface_residual_um']=float(np.max(np.abs(f))*1000)
    live_ids=np.flatnonzero(quick_axis<0)
    platform_witnesses=set()
    if len(live_ids) and batch_failures is not None:
        # Retired A0 rows are provenance only and must not trigger attribution.
        pairs=[]
        for i in live_ids[feedback_mask[live_ids]]:
            hits=[v.witness for _,v in batch_failures[i] if v.witness is not None]
            ball=batch_balls.get(i)
            if ball is not None and ball.witness is not None:hits.append(ball.witness)
            pairs.extend((i,w) for w in hits)
        if pairs:
            ws=np.array([w for _,w in pairs])
            need=np.maximum(_base(scene.field,ws)+scene.radius,scene.z_min-ws[:,2])>0
            platform_witnesses=set(map(tuple,ws[~need]))
            if need.any() and hasattr(obstacle,'prepare'):
                source=np.array([i for i,_ in pairs])[need]
                core=np.unique(source)
                core=core[controls.alpha(q[core])>.99]
                obstacle.prepare(np.vstack((ws[need],p[core])))
    last=time.monotonic()
    for i in live_ids:
        point,center=p[i],q[i]
        if time.monotonic()-last>=4.:
            pass
            last=time.monotonic()
        if quick_axis[i]>=0:
            continue
        directions=axes_for(i)
        failures=[] if batch_failures is None else batch_failures[i]
        if contact_bad[i]:
            stats['ball_contact_errors']+=1
            stats['center_inside_D']+=int(not no_center[i] and d[i]<-EPS)
            if batch_failures is None:
                failures.append((-1,Verdict(True,reason='closest_zero_unresolved' if no_center[i] else 'ball_contact_residual')))
        elif batch_failures is None:
            for ax in directions:
                ax=int(ax)
                v=scene.pose(center,axes[ax])
                stats['tested_poses']+=1
                if not v.failed:
                    chosen[i]=ax
                    break
                failures.append((ax,v))
        if chosen[i]>=0:
            stats['passed']+=1
            continue
        stats['failed']+=1
        # A geometric all-axis failure needs a strict witness for every axis.
        # Keep every axis even when the site falls into one exclusive account.
        group=[]
        classified={}
        def classify_one(hit):
            if not feedback_mask[i] or hit.witness is None:return CATEGORIES[3],None
            key=tuple(hit.witness)
            if key in platform_witnesses:return CATEGORIES[0],center
            if key not in classified:classified[key]=classify(scene.field,controls,obstacle,point,center,hit)
            return classified[key]
        for ax,v in failures:
            category,foot=classify_one(v)
            row=dict(axis_index=ax,axis=(axes[ax].tolist() if ax>=0 else None),
                     category=category,witness_mm=(None if v.witness is None else v.witness.tolist()),
                     penetration_um=(None if v.witness is None else v.depth_um),
                     component=(v.component or None),reason=(v.reason or None),
                     d_foot_mm=(None if foot is None else foot.tolist()))
            group.append(row)
        collapsed=any(row['witness_mm'] is None for row in group)
        stats['geometric_failures']+=int(not collapsed)
        stats['binary_collapsed']+=int(collapsed)
        if not contact_bad[i] and collapsed:
            stats['unresolved_axis_searches']+=1
        if any(v.component=='ball' for _,v in failures):
            stats['ball_penetrations']+=1
            ball_witness=None
        else:
            # A center inside D can still fit a ball in the complement of C.
            # Measure its actual overlap on C independently of the contact residual.
            ball_result=(batch_balls[i] if batch_failures is not None else Verdict(True,reason='closest_zero_unresolved')
                         if no_center[i] else scene.pose(center,axes[0],ball_only=True))
            if ball_result.witness is not None:
                stats['ball_penetrations']+=1
            elif ball_result.failed:
                stats['ball_unresolved']+=1
            ball_witness=dict(witness_mm=ball_result.witness.tolist() if ball_result.witness is not None else None,
                              joint_depth_um=ball_result.depth_um if ball_result.witness is not None else None,
                              failed=ball_result.failed, reason=ball_result.reason)
        physical=[r for r in group if r['witness_mm'] is not None]
        if ball_witness is not None and ball_witness['witness_mm'] is not None:
            kind,foot=classify_one(ball_result)
            br=dict(axis_index=None,axis=None,category=kind,witness_mm=ball_witness['witness_mm'],
                    penetration_um=ball_witness['joint_depth_um'],component='ball',reason=None,
                    d_foot_mm=foot.tolist() if foot is not None else None)
            ball_witness.update(category=kind,d_foot_mm=br['d_foot_mm'])
            physical.append(br)
        # A strict ball witness is independent of the axis. A contact
        # residual alongside a strict fixed-pose witness cannot erase it.
        balls=[r for r in physical if r['component']=='ball']
        candidates=balls or (physical if not collapsed else [])
        kinds={r['category'] for r in candidates}
        if CATEGORIES[0] in kinds:
            group_category=CATEGORIES[0]
        elif CATEGORIES[1] in kinds:
            group_category=CATEGORIES[1]
        elif kinds=={CATEGORIES[2]}:
            group_category=CATEGORIES[2]
        else:
            group_category=CATEGORIES[3]
        if label=='B_frozen_U0':
            group_category=CATEGORIES[0]
        stats['counts'][group_category]+=1
        measured=max((r['penetration_um'] for r in physical),default=None)
        if group_category==CATEGORIES[2]:
            stats['max_mutual_depth_um']=max(stats['max_mutual_depth_um'],max(r['penetration_um'] for r in candidates if r['category']==CATEGORIES[2]))
        if physical and feedback_mask[i]:
            a=float(controls.alpha(center[None])[0])
            if label=='B' and not contact_bad[i] and a<1.-1e-10:
                actions.setdefault('failed_delta_centers',[]).append(center.tolist())
                if any(tuple(row['witness_mm']) in platform_witnesses for row in physical):
                    actions.setdefault('c0_deficit_centers',[]).append(center.tolist())
            if any(row['category']==CATEGORIES[0] for row in physical):
                actions['seam_centers' if 0.<a<=.99 else 'platform_centers'].append(center.tolist())
            actions['fairing_centers'].extend(row['d_foot_mm'] for row in physical
                    if row['category']==CATEGORIES[1] and row['d_foot_mm'] is not None)
        strict_parts=sorted({r['component'] for r in physical})
        primary=('strict_ball_overlap' if 'ball' in strict_parts else 'strict_rod_or_holder' if strict_parts
                 else 'closest_zero_unresolved' if no_center[i] else 'contact_residual_only' if contact_bad[i]
                 else 'budget_or_numeric_unresolved')
        record=dict(suite=label,site=int(i),primary_reason=primary,strict_components=strict_parts,
                    contact_gate_failed=bool(contact_bad[i]),whole_tool_tested=(not contact_bad[i]),
                    contact_mm=point.tolist(),center_mm=None if no_center[i] else center.tolist(),
                    category=group_category,axis_witnesses=group,independent_ball=ball_witness,
                    contact_field_um=float(f[i]*1000.),center_field_um=None if no_center[i] else float(d[i]*1000.),
                    strict_witness_lower_um=measured,certified_max_penetration_upper_um=None)
        records.append(record)
    suite_records=[r for r in records if r['suite']==label]
    _pose_brackets(scene,axes,suite_records,stats)
    stats['max_observed_joint_penetration_lower_um']=max(
        (r['strict_witness_lower_um'] for r in records if r['suite']==label and r['strict_witness_lower_um'] is not None),default=None)
    stats['certified_max_penetration_upper_um']=stats['whole_tool_max_joint_depth_bracket_um']['upper_um']

    return stats,chosen


def _ball_domain_audit(field,p,q,no_center,output,label):
    """Check the complete closed ball and registered contact on final hybrid D."""
    p,q=_points(p),_points(q)
    absent=np.asarray(no_center,bool)
    protected=np.zeros(len(q),bool)
    seam=np.zeros(len(q),bool)
    mode=np.full(len(q),'unresolved',dtype='U32')
    hits=np.zeros(len(q),np.int64)
    lift=np.zeros(len(q))
    valid=np.flatnonzero(~absent)
    for first in range(0,len(valid),16384):
        ids=valid[first:first+16384]
        result=field.ball_domain(q[ids],contacts=p[ids])
        protected[ids]=np.asarray(result['protected'],bool)
        seam[ids]=np.asarray(result['nonzero_seam_intersections'],bool)
        mode[ids]=np.asarray(result['mode']).astype(str)
        hits[ids]=np.asarray(result['critical_cell_hits'])
        lift[ids]=np.asarray(result['maximum_nodal_lift_um'])
    passing=protected&~seam
    names,counts=np.unique(mode,return_counts=True)
    report=dict(sites=len(q),protected=int(passing.sum()),unsafe=int((~passing).sum()),
                uncertified_centers=int(absent.sum()),nonzero_seam_intersections=int(seam.sum()),
                maximum_critical_nodal_lift_um=float(lift.max(initial=0.)),critical_cell_hits=int(hits.sum()),
                mode_counts=dict(zip(names.tolist(),counts.tolist())),unsafe_rows=np.flatnonzero(~passing).tolist(),
                seam_rows=np.flatnonzero(seam).tolist(),verified=bool(passing.all()))
    return report


def _reregister_retained(field,kept_p,kept_q,original_rows,contact_phi,eligible,initial_axes):
    """Keep p; replace a stale registered center only with a proved closest D foot."""
    old_center_distance=_call(field.distance,kept_q) if len(kept_q) else np.empty(0)
    rebind=eligible&(np.abs(contact_phi)<=.005)&(np.abs(old_center_distance)>.005)
    candidate=np.flatnonzero(rebind)
    original_q=kept_q
    kept_q=kept_q.copy()
    no_bound=np.zeros(len(kept_p),bool)
    registration_bad=np.zeros(len(kept_p),bool)
    rebind_data={}
    if len(candidate):
        inputs=kept_p[candidate]
        feet,lo,hi,cert=field.closest_zero(inputs)
        cert=np.asarray(cert,bool)&np.isfinite(feet).all(axis=1)&np.isfinite(lo)&np.isfinite(hi)
        signed=np.full(len(candidate),np.nan)
        if cert.any():signed[cert]=_call(field.distance,feet[cert])
        radial=np.linalg.norm(feet-inputs,axis=1)-field.radius
        valid=cert&(np.abs(signed)<=.001)&(np.abs(radial)<=.010)
        no_bound[candidate]=~cert
        registration_bad[candidate]=~valid
        kept_q[candidate]=np.where(cert[:,None],feet,inputs)
        for j,pos in enumerate(candidate):
            rebind_data[int(original_rows[pos])]=dict(baseline_row=int(original_rows[pos]),p_mm=inputs[j].tolist(),
                q_old_mm=original_q[pos].tolist(),q_new_mm=feet[j].tolist() if cert[j] else None,
                old_center_D_um=float(1000*old_center_distance[pos]),contact_C_um=float(1000*contact_phi[pos]),
                closest_certified=bool(cert[j]),radius_residual_um=float(radial[j]*1000) if cert[j] else None,
                new_center_D_um=float(signed[j]*1000) if cert[j] else None,
                distance_bracket_mm=[float(lo[j]) if np.isfinite(lo[j]) else None,float(hi[j]) if np.isfinite(hi[j]) else None],
                geometric_registration_valid=bool(valid[j]),original_axis=int(initial_axes[pos]))
    return kept_q,rebind,no_bound,registration_bad,rebind_data


def verify(field, *, axes,bounds,material_points,baseline_p,baseline_q,baseline_axis,u0,
           controls,obstacle_distance,density,output=None,
           seed=401,surface_samples=None,archived_clear_tolerance_mm=None,base_mesh=None,generating_axis=None,timer=None,sampler=None,audit_cache=None):
    axes=_points(axes)
    if len(axes)!=401 or not np.isfinite(axes).all() or not np.allclose(np.linalg.norm(axes,axis=1),1,rtol=0,atol=1e-7):
        raise ValueError('a full unit 401-axis table is required')
    axes=axes/np.linalg.norm(axes,axis=1)[:,None]
    started=time.monotonic()
    stages={}
    def progress(name):
        stages[name] = time.monotonic()-started
    progress('start')
    scene=IntervalScene(field,bounds)
    if base_mesh is not None and field.backend=='cupy':

        scene.certificate=D0Certificate(base_mesh,axes,scene)
    progress('verification_setup')
    records=[]
    actions=dict(grow_indices=[],seam_centers=[],fairing_centers=[],platform_centers=[])
    base_p,base_q=_points(baseline_p),_points(baseline_q)
    old_axes=np.asarray(baseline_axis,int).reshape(-1)
    u0=np.asarray(u0)
    if u0.dtype!=bool:
        mask=np.zeros(len(base_p),bool)
        mask[u0.astype(int)]=True
        u0=mask
    if len(base_p)!=len(base_q) or len(base_p)!=len(u0) or len(base_p)!=len(old_axes):
        raise ValueError('unaligned baseline registrations')
    if not np.isfinite(base_p).all() or not np.isfinite(base_q).all():
        raise ValueError('nonfinite baseline registrations require explicit source audit')
    if np.any((old_axes<-1)|(old_axes>=401)):
        raise ValueError('invalid original axis index')
    progress('baseline_input_validation')
    g=_call(field.workpiece,base_p) if len(base_p) else np.array([])
    buried=g < -EPS
    progress('baseline_exposure')

    urows=np.flatnonzero(u0)
    if audit_cache is None:
        buried[urows],burial_rows=burial(field,base_p[urows],urows)
        reused_u0=0
    else:
        buried[urows],burial_rows,reused_u0=audit_cache.burial(field,base_p[urows],urows)
    actions['grow_indices']=np.flatnonzero(u0&~buried).tolist()
    actions['nearest_centers']=[row['q_near_mm'] for row in burial_rows if not row['covered'] and row['q_near_mm'] is not None]
    actions['failed_delta_centers']=[]
    progress('u0_burial')
    mat=_points(material_points) if audit_cache is None else np.empty((0,3))
    phi=_call(field.workpiece,mat) if len(mat) else np.empty(0)
    limits=[r['burial_lower_um'] for r in burial_rows if r['burial_lower_um'] is not None]
    highs=[r['burial_upper_um'] for r in burial_rows if r['burial_upper_um'] is not None]
    basic=dict(material_checked=audit_cache is None,u0_reused=reused_u0,burial_guard_mm=BURY_MM,minimum_burial_lower_um=min(limits) if len(limits)==len(urows) and limits else None,
               minimum_burial_upper_um=min(highs) if len(highs)==len(urows) and highs else None,
               burial_unresolved=sum(not r['nearest_certified'] for r in burial_rows),
               material_violations=int(np.count_nonzero(phi>EPS)) if audit_cache is None else None,material_samples=len(phi),
               material_max_outside_um=float(np.maximum(phi,0).max(initial=0)*1000),
               u0_count=int(u0.sum()),u0_covered=int((buried&u0).sum()),
               u0_coverage=float((buried&u0).sum()/max(1,u0.sum())) if u0.any() else 1.)
    progress('material_and_burial')
    from .sampling import LIFT
    old_phi=np.maximum(_base(field,base_p)+field.radius,field.z_min-base_p[:,2]) if len(base_p) else np.empty(0)
    old_keep=(old_phi-g<=LIFT) & ~(u0&buried)
    original_rows=np.flatnonzero(~u0&old_keep)
    def order(q,n,fixed=None,neighbor=None):
        ranked=np.argsort(-(axes@n+.65*axes[:,2]),kind='stable')
        lead=[]
        for axis in (fixed,neighbor):
            if axis is not None and axis>=0 and axis not in lead:lead.append(int(axis))
        return np.r_[np.asarray(lead,int),ranked[~np.isin(ranked,lead)]] if lead else ranked
    def run(label,p,q,axis_fn,preferred=None,no_center=None,invalid_registration=None,feedback_mask=None):
        return _run_sites(scene,axes,p,q,axis_fn,label=label,controls=controls,
                          obstacle=obstacle_distance,actions=actions,records=records,output=output,preferred=preferred,no_center=no_center,invalid_registration=invalid_registration,feedback_mask=feedback_mask)
    kept_p,kept_q=base_p[original_rows],base_q[original_rows]
    initial_axes=old_axes[original_rows]
    kept_q,rebind,no_bound,registration_bad,rebind_data=_reregister_retained(
        field,kept_p,kept_q,original_rows,g[original_rows],old_keep[original_rows],initial_axes)
    candidate=np.flatnonzero(rebind)
    effective_q=base_q.copy()
    effective_q[original_rows[candidate]]=np.where(no_bound[candidate,None],np.nan,kept_q[candidate])
    released = np.zeros(len(kept_p),bool)
    if archived_clear_tolerance_mm is not None:
        if not 0<=archived_clear_tolerance_mm<=EPS:
            raise ValueError('archived binary clear must be at least as strict as the target tolerance')
        good = ~rebind&(initial_axes>=0)&(np.abs(g[original_rows])<=EPS)
        check = np.flatnonzero(good)
        if len(check):
            check = check[(np.abs(_call(field.distance,kept_q[check]))<=EPS)
                        &(np.abs(np.linalg.norm(kept_p[check]-kept_q[check],axis=1)-field.radius)<=EPS)]
            if hasattr(scene,'certificate'):
                released[check] = scene.certificate.edit_flags(kept_q[check],axes[initial_axes[check]])==0
            else:
                released[check] = scene.edit_disjoint(kept_q[check],axes[initial_axes[check]])
    prior_axes=initial_axes.copy()
    if audit_cache is not None and sampler is not None and sampler.boxes is not None:
        ids=np.flatnonzero(~released & ~registration_bad & ~no_bound)
        prior=np.array([audit_cache.old_poses.get(int(row),(-1,None))[0] for row in original_rows[ids]],int)
        hits=np.flatnonzero(prior>=0)
        ids,prior=ids[hits],prior[hits]
        same=np.array([np.array_equal(kept_q[i],audit_cache.old_poses[int(original_rows[i])][1]) for i in ids],bool)
        ids,prior=ids[same],prior[same]
        prior_axes[ids]=prior
        safe=scene.edit_disjoint(kept_q[ids],axes[prior],boxes=sampler.boxes)
        released[ids[safe]]=True
    pending = np.flatnonzero(~released)
    progress('baseline_clear_certificates')
    nearest_old=np.full(len(pending),-1,int)
    certified=np.flatnonzero(released)
    if len(certified) and len(pending):
        from scipy.spatial import cKDTree
        nearest_old=prior_axes[certified[cKDTree(kept_p[certified]).query(kept_p[pending])[1]]]
    old,pending_axis=run('A0',kept_p[pending],kept_q[pending],
            lambda j:order(kept_q[pending[j]],kept_q[pending[j]]-kept_p[pending[j]],prior_axes[pending[j]],nearest_old[j]),
            no_center=no_bound[pending],invalid_registration=registration_bad[pending],feedback_mask=old_keep[original_rows[pending]])
    for entry in records:
        entry['baseline_row'] = int(original_rows[pending[entry['site']]])
        entry['baseline_relation']='retained_A0' if old_keep[entry['baseline_row']] else 'replaced_A0'
        entry['center_reregistered']=entry['baseline_row'] in rebind_data
    chosen = prior_axes.copy()
    chosen[pending] = pending_axis
    if audit_cache is not None:
        audit_cache.old_poses={int(row):(int(axis),q.copy()) for row,q,axis in zip(original_rows,kept_q,chosen) if axis>=0 and old_keep[row]}
    old['passed']+=int(released.sum())
    old['archived_clear_releases']=int(released.sum())
    old['baseline_axis_missing']=int((initial_axes<0).sum())
    old['recovered_missing_axis']=int(np.sum((initial_axes<0)&(chosen>=0)))
    failed_rows={r['baseline_row']:r for r in records}
    for pos in candidate:
        row=int(original_rows[pos]);details=rebind_data[row];new=int(chosen[pos]);prev=int(initial_axes[pos])
        record=failed_rows.get(row)
        if new>=0:
            disposition='original_axis_pass' if prev==new else 'alternate_axis_pass' if prev>=0 else 'missing_axis_recovered'
        elif no_bound[pos]:
            disposition='closest_zero_unresolved'
        elif registration_bad[pos]:
            disposition='registration_residual'
        else:
            group=(record or {}).get('axis_witnesses',[])
            exact={w['axis_index'] for w in group if w['axis_index'] is not None and w['axis_index']>=0 and w['witness_mm'] is not None}
            disposition='all_401_blocked' if len(exact)==401 else 'unresolved'
        details.update(winning_axis=None if new<0 else new,disposition=disposition,
                       account=record['category'] if record else None,
                       strict_witness_lower_um=record['strict_witness_lower_um'] if record else None,
                       fresh_whole_tool_tested=bool(not registration_bad[pos]))
    categories=('original_axis_pass','alternate_axis_pass','missing_axis_recovered','closest_zero_unresolved',
                'registration_residual','all_401_blocked','unresolved')
    rebound=dict(total=len(candidate),**{key:sum(d['disposition']==key for d in rebind_data.values()) for key in categories},
                 passed=int((chosen[candidate]>=0).sum()),failed=int((chosen[candidate]<0).sum()),
                 reused_archived_pose=0,unchanged_contact_points=True,records=list(rebind_data.values()))
    rebound.update(original_axis_retained=rebound['original_axis_pass'],
                   changed_axis_retained=rebound['alternate_axis_pass'],
                   confirmed_all_axis_conflicts=rebound['all_401_blocked'],
                   physical_or_unresolved_conflict_count=rebound['failed'])
    def partition(mask):
        sites=np.flatnonzero(mask)
        idx=mask[original_rows]
        err=[r for r in records if mask[r['baseline_row']]]
        return dict(total=len(sites),tested=int(idx.sum()),passed=int(np.count_nonzero((chosen>=0)&idx)),
                    failed=int(np.count_nonzero((chosen<0)&idx)),covered_A0=int((mask&buried).sum()),
                    retired_without_pose_audit=len(sites)-int(idx.sum()),source_rows=sites,
                    center_reregistrations=int(np.count_nonzero(idx&rebind)),
                    original_axis_pass=int(np.sum(idx&(chosen>=0)&(chosen==initial_axes))),
                    alternate_axis_pass=int(np.sum(idx&(chosen>=0)&(initial_axes>=0)&(chosen!=initial_axes))),
                    strict_ball_overlaps=sum(bool(r['independent_ball'] and r['independent_ball']['witness_mm'] is not None) or
                                             any(v['component']=='ball' for v in r['axis_witnesses']) for r in err),
                    counts={kind:sum(r['category']==kind for r in err) for kind in CATEGORIES})
    retained_a0=partition(~u0&old_keep)
    replaced_a0=partition(~u0&~old_keep)
    retained_rows=retained_a0.pop('source_rows')
    replaced_rows=replaced_a0.pop('source_rows')
    progress('baseline_audit')
    old.update(covered_A0=int((~u0&buried).sum()),
               original_axis_retained=int(np.sum((initial_axes>=0)&(chosen==initial_axes))),
               same_original_pose_retained=int(np.sum(~rebind&(initial_axes>=0)&(chosen==initial_axes))),
               changed_axis_retained=int(np.sum((chosen>=0)&(initial_axes>=0)&(chosen!=initial_axes))),
               all_axes_blocked=int(old['geometric_failures']),
               invalid_contact=old['ball_contact_errors'], source_a0_count=int((~u0).sum()))


    if timer:timer('t_incremental_sampling')
    if surface_samples is None:
        from .sampling import sample_delta,LIFT
        bp,bq,sampling=(sampler.sample if sampler is not None else sample_delta)(field,controls,density,seed)
    else:
        from .sampling import LIFT
        bp,bq=map(_points,surface_samples)
        sampling=dict(area_uniform_count=0,supplemental_count=len(bp),fixture_override=True)
    # Old p is retired only at the same independently measured lift boundary
    # as the replacement sampler. Its original identity and axis survive.
    frozen_rows=np.flatnonzero(old_keep)
    reused_a0=old_keep[original_rows]
    frozen_axes=np.full(len(base_p),-1,int)
    frozen_axes[original_rows]=chosen
    # All failed U0 registrations still on the surface get a full fresh B
    # search; a failure cannot vanish when constructing this denominator.
    unresolved_u0=np.flatnonzero(old_keep&u0)
    u0p,u0q=base_p[unresolved_u0],base_q[unresolved_u0]
    u0q,ub,unbound,ubad,udata=_reregister_retained(field,u0p,u0q,unresolved_u0,g[unresolved_u0],
                np.ones(len(u0p),bool),np.full(len(u0p),-1,int))
    effective_q[unresolved_u0[ub]]=np.where(unbound[ub,None],np.nan,u0q[ub])
    if timer:timer('t_set_b_verification')
    progress('sampling_and_partition')
    bu,ua=run('B_frozen_U0',u0p,u0q,lambda i:order(u0q[i],u0q[i]-u0p[i]),no_center=unbound,
              invalid_registration=ubad)
    for j in np.flatnonzero(ub):
        udata[int(unresolved_u0[j])].update(winning_axis=int(ua[j]) if ua[j]>=0 else None,
                    fresh_whole_tool_tested=bool(not ubad[j]),preferred_axis=None)
    rebound_u0=dict(total=int(ub.sum()),passed=int(np.count_nonzero(ub&(ua>=0))),failed=int(np.count_nonzero(ub&(ua<0))),
                    unchanged_burial_test=True,records=list(udata.values()))
    frozen_axes[unresolved_u0]=ua
    sampling.update(frozen_count=int(old_keep.sum()),retired_for_local_replacement=int((~old_keep).sum()),
                    added_count=len(bp),full_denominator=len(frozen_rows)+len(bp))
    progress('surface_sampling')
    pref=np.full(len(bp),-1,int)
    if len(bp) and generating_axis is not None:
        pref=np.asarray(generating_axis(bq),int).reshape(-1)
        if len(pref)!=len(bp) or np.any((pref< -1)|(pref>=len(axes))):
            raise ValueError('invalid CH generating axes')
    neighbors=np.full(len(bp),-1,int)
    def border_order(i):
        return order(bq[i],bq[i]-bp[i],pref[i],neighbors[i])
    no_center=~np.asarray(sampling.get('closest_zero_certified',np.ones(len(bp),bool)),bool)
    choices=sampler.reusable_axes(scene,bp,bq,axes) if sampler is not None else np.full(len(bp),-1,int)
    choices[no_center]=-1
    pending=np.flatnonzero(choices<0)
    known=np.flatnonzero(choices>=0)
    old_good=np.flatnonzero(frozen_axes[frozen_rows]>=0)
    locations=np.vstack((bp[known],base_p[frozen_rows[old_good]]))
    winners=np.r_[choices[known],frozen_axes[frozen_rows[old_good]]]
    if len(locations) and len(pending):
        from scipy.spatial import cKDTree
        neighbors[pending]=winners[cKDTree(locations).query(bp[pending])[1]]
    projected_invalid=np.zeros(len(bp),bool)
    if 'closest_zero_lower_mm' in sampling:
        lower=np.asarray(sampling['closest_zero_lower_mm'],float)
        upper=np.asarray(sampling['closest_zero_upper_mm'],float)
        projected_invalid=(lower-np.maximum(upper-field.radius,0.) < field.radius-EPS)
        # A cached certified pose also carries its registration.
        if np.any(projected_invalid & (choices>=0)):raise ValueError('stale projected pose certificate')
    sb_new,checked=run('B',bp[pending],bq[pending],lambda i:border_order(pending[i]),preferred=pref[pending,None],no_center=no_center[pending],invalid_registration=projected_invalid[pending])
    for rec in records:
        if rec['suite']=='B':rec['site']=int(pending[rec['site']])
    choices[pending]=checked
    sb_new['cached_passing_poses']=len(bp)-len(pending)
    sb_new['passed']+=sb_new['cached_passing_poses']
    if sampler is not None:
        sampler.poses={(p.tobytes(),q.tobytes()):int(ax) for p,q,ax in zip(bp,bq,choices) if ax>=0}
    progress('suite_b')
    al=controls.alpha(bq)
    sb_new.update(core_count=int((al>.99).sum()),seam_count=int(((al>0)&(al<=.99)).sum()),outside_count=int((al<=0).sum()))
    sb_old=_empty_suite()
    frozen_witnesses=[]
    sb_old.update(passed=int((frozen_axes[frozen_rows]>=0).sum()),failed=int((frozen_axes[frozen_rows]<0).sum()))
    for r in records:
        if (r['suite']=='A0' and old_keep[r['baseline_row']]) or r['suite'] in ('B_frozen_U0','B_frozen_other'):
            frozen_witnesses.append(r)
            sb_old['counts'][r['category']]+=1
            if r['category']==CATEGORIES[2]:
                mutual=[w['penetration_um'] for w in r['axis_witnesses'] if w['witness_mm'] is not None and w['category']==CATEGORIES[2]]
                wb=r['independent_ball']
                if wb and wb.get('category')==CATEGORIES[2]:
                    mutual.append(wb['joint_depth_um'])
                sb_old['max_mutual_depth_um']=max([sb_old['max_mutual_depth_um'],*mutual])
            has_contact=any(w['reason'] in ('ball_contact_residual','closest_zero_unresolved') for w in r['axis_witnesses'])
            sb_old['center_inside_D']+=int(r['center_field_um'] is not None and r['center_field_um'] < -EPS*1000)
            collapsed=any(w['witness_mm'] is None for w in r['axis_witnesses'])
            sb_old['ball_contact_errors']+=int(has_contact)
            sb_old['binary_collapsed']+=int(collapsed)
            sb_old['geometric_failures']+=int(not collapsed)
            ball=r['independent_ball']
            sb_old['ball_unresolved']+=int(ball is not None and ball['failed'] and ball['witness_mm'] is None)
            sb_old['unresolved_axis_searches']+=int(collapsed and not has_contact)
            sb_old['ball_penetrations']+=int(any(w['component']=='ball' for w in r['axis_witnesses']) or (ball is not None and ball['witness_mm'] is not None))
    sb_old['max_observed_joint_penetration_lower_um']=max((r['strict_witness_lower_um'] for r in frozen_witnesses if r['strict_witness_lower_um'] is not None),default=None)
    sb_old['certified_max_penetration_upper_um']=1000*EPS if sb_old['passed'] and not sb_old['failed'] else None
    sb_old.update(reused_A0_rows=int(reused_a0.sum()),retested_U0=len(u0p),full_source_rows=len(frozen_rows))
    sb=sb_new.copy()
    for k in ('passed','failed','ball_contact_errors','ball_penetrations','ball_unresolved','center_inside_D','unresolved_axis_searches','binary_collapsed','geometric_failures'):
        sb[k]+=sb_old[k]
    sb['counts']={k:sb_new['counts'][k]+sb_old['counts'][k] for k in CATEGORIES}
    sb['max_mutual_depth_um']=max(sb_new['max_mutual_depth_um'],sb_old['max_mutual_depth_um'])
    sb['denominator']=len(frozen_rows)+len(bp)
    sb['max_observed_joint_penetration_lower_um']=max(
        (v for v in (sb_new['max_observed_joint_penetration_lower_um'],sb_old['max_observed_joint_penetration_lower_um']) if v is not None),default=None)
    sb['certified_max_penetration_upper_um']=1000*EPS if sb['denominator'] and not sb['failed'] else None
    sb['ball_joint_penetration_lower_um']=max(
        (dep for r in frozen_witnesses+[r for r in records if r['suite']=='B']
         for dep in ([w['penetration_um'] for w in r['axis_witnesses'] if w['component']=='ball' and w['penetration_um'] is not None]+
                     ([r['independent_ball']['joint_depth_um']] if r['independent_ball'] and r['independent_ball']['witness_mm'] is not None else []))),default=None)
    sb['ball_joint_penetration_upper_um']=1000*EPS if sb['denominator'] and not sb['ball_penetrations'] and not sb['ball_unresolved'] else None
    if sb['passed']+sb['failed']!=sb['denominator'] or sum(sb['counts'].values())!=sb['failed']:
        raise RuntimeError('incomplete incremental B ledger')
    progress('result_ledger')
    domain=_ball_domain_audit(field,np.concatenate((base_p[frozen_rows],bp)),np.concatenate((effective_q[frozen_rows],bq)),
                              np.r_[~np.isfinite(effective_q[frozen_rows]).all(axis=1),no_center],output,'B')
    sb['ball_domain']=domain
    progress('ball_domain_audit')
    sb['numeric_guard_failures']=domain['unsafe']
    _summarize_brackets(frozen_witnesses,sb_old)
    _summarize_brackets(frozen_witnesses+[r for r in records if r['suite']=='B'],sb)
    inv=dict(**basic,ball_contact_errors=sb['ball_contact_errors'],
             ball_penetrations=sb['ball_penetrations'],
             unverified_ball_overlap=sb['ball_unresolved'],
             center_inside_D=sb['center_inside_D'])
    inv['ball_domain_guard_failures']=sb['numeric_guard_failures']
    counts={k:sb['counts'][k] for k in CATEGORIES}
    # An uncovered U0 which also failed the frozen-site check is one identity.
    counts[CATEGORIES[0]]+=len(actions['grow_indices'])-sum(r['suite']=='B_frozen_U0' for r in records)
    sampling_ok=(sb['denominator']>0 and not sampling.get('missing_core_controls') and not sampling.get('missing_seam_controls'))
    converged=bool(sampling_ok and not inv['ball_domain_guard_failures'] and not inv['material_violations'] and not inv['unverified_ball_overlap'] and not inv['ball_penetrations'] and not inv['ball_contact_errors']
                 and not any(counts[k] for k in (CATEGORIES[0],CATEGORIES[1],CATEGORIES[3])))
    for key in ('seam_centers','fairing_centers','platform_centers'):
        actions[key]=np.unique(_points(actions[key]),axis=0).tolist()
    progress('invariants')
    report=dict(u0_burial=burial_rows,milestones_s=stages,suite_b=sb,suite_b_frozen=sb_old,suite_b_added=sb_new,a0=old,retained_A0=retained_a0,replaced_A0=replaced_a0,re_registered_ball_center_A0=rebound,re_registered_ball_center_U0=rebound_u0,invariants=inv,actions=actions,sampling=sampling,
                eligible_for_terminal=bool(surface_samples is None),
                accepted=bool(audit_cache is None and converged and basic["u0_covered"]==basic["u0_count"] and not inv['ball_contact_errors'] and not inv['ball_penetrations'] and surface_samples is None),
                
                converged=converged,counts=counts,witnesses=records,kernel_stats=scene.stats,tolerance_mm=EPS)
    report['other_residual_examples']=[r for r in records if r['category']==CATEGORIES[3] and
                        (r['suite']!='A0' or old_keep[r['baseline_row']])][:5]
    report['samples']=dict(p=np.concatenate((base_p[frozen_rows],bp)),q=np.concatenate((effective_q[frozen_rows],np.where(no_center[:,None],np.nan,bq))),axis=np.r_[frozen_axes[frozen_rows],choices],baseline_row=np.r_[frozen_rows,np.full(len(bp),-1,int)],registered_rows=original_rows[candidate])
    progress('terminal_sample_assembly')
    return report

"""Breadth-first batches, with assured point witnesses and per-pose box budgets."""
from pathlib import Path
import time
import numpy as np
import cupy as cp
from .field import _pack


class Wave:
    def __init__(self,scene,native=None):
        self.scene=scene; self.native=native
        self.mod=_cg.module('wave_bnb')
        self.mesh=scene.field._arrays(cp)
        self.coarse={}
        for lev,m in scene.aggregate.items():
            ks=np.array(list(m),np.int64); codes=_pack(ks); order=np.argsort(codes)
            self.coarse[lev]=(cp.asarray(codes[order]),cp.asarray([m[tuple(k)][0] for k in ks[order]],dtype=float))
        self.empty=(cp.empty(0,cp.int64),cp.empty(0,cp.float64))
        self.cache={}
        self.queries=0
        self.field_evaluations=0
        self.boxes=0
        self.fallbacks=0
        self.cbits=cp.asarray(BITS)
        self.bound=cp.asarray(scene.bounds)
        self.time_queries=0.

    def _eval(self,k,lev):
        if not len(k):return cp.empty((0,2),cp.float64)
        t=time.perf_counter()
        p=(k+.5)*(self.scene.h*2.**lev)
        n=len(k)
        if self.native is None:
            d0=cp.asarray(self.scene.field.base_distance(p.get()))
        else:
            d0=cp.empty(n,cp.float64);bad=cp.empty(n,cp.uint8)
            kernel=self.native.module.get_function('d_space_nearest_signed_only')
            kernel(((n+127)//128,),(128,),(p,np.int32(n),*self.native.arrays,d0,bad))
            ambiguous=cp.flatnonzero((bad!=0)|~cp.isfinite(d0))
            if len(ambiguous):
                self.fallbacks+=len(ambiguous)
                d0[ambiguous]=cp.asarray(self.scene.field.base_distance(p[ambiguous].get()))
        ck,cv=self.coarse.get(lev,self.empty)
        bk,idx,v,bv=self.mesh
        out=cp.empty((n,2))
        self.mod.get_function('field_bounds')(((n+127)//128,),(128,),(k,np.int32(n),np.int32(lev),
            np.float64(self.scene.h),np.float64(self.scene.radius),np.float64(self.scene.z_min),d0,
            bk,idx,np.int32(len(bk)),v,bv,ck,np.int32(len(ck)),cv,out))
        self.field_evaluations+=n
        self.time_queries+=time.perf_counter()-t
        return out

    def lookup(self,k,lev):
        width=self.scene.h*2.**lev
        lo=np.floor(self.scene.bounds[0]/width).astype(np.int64)-3
        hi=np.ceil(self.scene.bounds[1]/width).astype(np.int64)+3
        shape=hi-lo
        if int(shape[0])*int(shape[1])*int(shape[2])>=2**62:
            return self._eval(k,lev)
        a=k-cp.asarray(lo)
        raw=(a[:,0]*int(shape[1])+a[:,1])*int(shape[2])+a[:,2]
        unique,keep,restore=cp.unique(raw,return_index=True,return_inverse=True)
        keys=k[keep]
        if lev not in self.cache:
            vals=self._eval(keys,lev);self.cache[lev]=(unique,vals)
        else:
            c,old=self.cache[lev]
            loc=cp.minimum(cp.searchsorted(c,unique),len(c)-1)
            missing=c[loc]!=unique
            vals=old[loc]
            if bool(cp.any(missing)):
                extra=self._eval(keys[missing],lev)
                vals[missing]=extra
                joined=cp.concatenate((c,unique[missing]));order=cp.argsort(joined)
                self.cache[lev]=(joined[order],cp.concatenate((old,extra))[order])
        return vals[restore]

    def run(self,q,u,mask,chunk=32):
        q=np.ascontiguousarray(q,float);u=np.ascontiguousarray(u,float);mask=np.asarray(mask,np.uint8)
        n=len(q);codes=np.zeros(n,np.uint8);depth=np.zeros(n);w=np.full((n,3),np.nan);part=np.full(n,-1,int)
        for first in range(0,n,chunk):
            sl=slice(first,min(n,first+chunk))
            codes[sl],depth[sl],w[sl],part[sl]=self._chunk(q[sl],u[sl],mask[sl])
        return codes,depth,w,part

    def _chunk(self,q,u,mask):
        s=self.scene;n=len(q)
        q,u,mask=cp.asarray(q),cp.asarray(u),cp.asarray(mask)
        code=cp.zeros(n,cp.uint8);depth=cp.zeros(n);w=cp.full((n,3),cp.nan);part=cp.full(n,-1,cp.int32)
        keys=cp.tile(cp.asarray(s.roots),(n,1));rows=cp.repeat(cp.arange(n,dtype=cp.int32),len(s.roots))
        count=cp.zeros(n,cp.int64);level=s.root_level
        args=(np.float64(s.radius),np.float64(s.length),np.float64(s.holder))
        while len(keys):
            width=np.float64(s.h*2.**level)
            N=len(keys);ok=cp.empty(N,cp.uint8);tool=cp.empty(N);component=cp.empty(N,cp.uint8)
            self.mod.get_function('box_tool')(((N+127)//128,),(128,),(keys,rows,np.int32(N),q,u,mask,width,*args,self.bound,np.float64(EPS),ok,tool,component))
            ii=cp.flatnonzero(ok)
            if not len(ii):break
            keys,rows,tool,component=keys[ii],rows[ii],tool[ii],component[ii]
            limits=self.lookup(keys,level)
            ii=cp.flatnonzero(limits[:,0]<-EPS)
            if not len(ii):break
            keys,rows,tool,component=keys[ii],rows[ii],tool[ii],component[ii]
            joint=-cp.maximum(limits[ii,1],tool)
            self.boxes+=len(keys)
            count+=cp.bincount(rows,minlength=n)
            ii=cp.flatnonzero(joint>EPS)
            if len(ii):
                rr=rows[ii]
                # Segmented maximum, stable first winner at equal depth.
                order=cp.lexsort(cp.stack((ii,-joint[ii],rr)))
                ordered=ii[order];rr=rows[ordered]
                distinct=cp.concatenate((cp.ones(1,cp.bool_),rr[1:]!=rr[:-1]))
                won=ordered[distinct];owner=rows[won]
                code[owner]=1;depth[owner]=joint[won];part[owner]=component[won]
                w[owner]=(keys[won]+.5)*width
            code[(code==0)&(count>=s.budget)]=2
            if width<=s.leaf:
                live=cp.unique(rows[code[rows]==0]);code[live]=3
            stay=cp.flatnonzero(code[rows]==0)
            if not len(stay):break
            keys=(keys[stay,None,:]*2+self.cbits).reshape(-1,3)
            rows=cp.repeat(rows[stay],8)
            level-=1
        self.queries+=n
        return tuple(v.get() for v in (code,depth,w,part))

    def masks(self,q,u,ball_only):
        """Conservative native volume and 1-D SDF proofs for an entire batch."""
        s=self.scene;q=np.asarray(q);u=np.asarray(u);ball_only=np.asarray(ball_only,bool)
        if not len(q):return np.empty(0,np.uint8)
        flags=s.guard_components(q,u)
        edit=(s.certificate.edit_flags(q,u) if hasattr(s,'certificate')
              else (~s.edit_disjoint(q,u)).astype(np.uint8)*3)
        masks=np.zeros(len(q),np.uint8)
        inside=s.field.base_distance(q)<-2*EPS+1e-10
        need_ball=((flags&1)!=0)&(((edit&1)!=0)|inside)
        masks[need_ball]|=1
        end=np.sum((np.where(u>=0,s.bounds[1],s.bounds[0])-q)*u,axis=1)
        for comp,submask,radius,start in ((1,2,s.radius,0.),(2,4,s.holder,s.length+EPS)):
            needed=((flags&comp)!=0)&~ball_only
            if comp==2:needed&=end>=start-1e-10
            ids=np.flatnonzero(needed&((edit&comp)==0))
            pos=np.full(len(ids),start)
            pending=np.ones(len(ids),bool)
            for _ in range(96):
                k=np.flatnonzero(pending)
                if not len(k):break
                probe=q[ids[k]]+pos[k,None]*u[ids[k]]
                step=s.field.base_distance(probe)-(radius-s.radius-2*EPS)-1e-10
                advance=step>1e-9
                pos[k]+=np.maximum(step,0.)
                done=advance&(pos[k]>=end[ids[k]])
                needed[ids[k[done]]]=False
                pending[k]=advance&~done
            masks[needed]|=submask
        return masks

    def solve(self,q,u,ball_only=None):
        if ball_only is None:ball_only=np.zeros(len(q),bool)
        return self.run(q,u,self.masks(q,u,ball_only),chunk=128)

"""Batch sufficient clearance certificates for D0 and changed trilinear voxels.

A joint interior workpiece witness w satisfies B_(R+eps)(w) within D0 if
it is in an unchanged cell. The top of the D0 ray being below q+2eps*u
excludes a ball/shaft witness on this ray. For the holder, w+(R+eps)*u
must be in D0, above the holder start+R+2eps, inside its transverse disk.
Ambiguous leaves always defer to the full final-field solver.
"""
from pathlib import Path
import time
import numpy as np
import cupy as cp
from fogas_field_carving import stop_heights
from fogas_field_carving.stop_heights import _ProjectedBVH,axis_frame


def altered_cells(scene):
    """All changed trilinear voxels which might admit >eps penetration in C."""
    vox=[]
    for k in scene.keys:
        i=scene.ids[tuple(k)]
        v,base=scene.field.values[i],scene.field.base_values[i]
        active=np.zeros((16,16,16),bool)
        low=np.full(active.shape,np.inf)
        for a,b,c in BITS:
            sl=np.s_[a:a+16,b:b+16,c:c+16]
            active |= v[sl]!=base[sl]
            np.minimum(low,v[sl],out=low)
        ix=np.argwhere(active&(low-np.sqrt(3)*scene.h/2-2e-6+scene.radius<=-EPS+1e-9))+k*16
        vox.append(ix[(ix[:,2]+1)*scene.h>=scene.z_min+EPS-1e-9])
    fine=np.concatenate(vox) if vox else np.empty((0,3),int)
    if not len(fine):
        return np.empty((0,4)),np.empty(0,np.int32),0
    lev=0
    occupied=[fine]
    while len(occupied[-1])>8:
        occupied.append(np.unique(occupied[-1]//2,axis=0));lev+=1
    keys=occupied[-1]
    roots=len(keys)
    boxes,children=[],[]
    offset=0
    for level in range(lev,-1,-1):
        width=2**level*scene.h
        if level==lev:
            active=np.ones(len(keys),bool)
        else:
            # Structured keys avoid bit-budget and negative coordinate issues.
            present=set(map(tuple,occupied[level]))
            active=np.fromiter((tuple(k) in present for k in keys),bool,count=len(keys))
        link=np.full(len(keys),-1,np.int32)
        link[active]=-2 if level==0 else offset+len(keys)+8*np.arange(active.sum())
        boxes.append(np.column_stack(((keys+.5)*width,np.full(len(keys),width*.5))))
        children.append(link)
        offset+=len(keys)
        keys=(keys[active,None]*2+BITS).reshape(-1,3)
    return np.concatenate(boxes),np.concatenate(children),roots

class D0Certificate:
    def __init__(self,base_mesh,axes,scene):
        self.axes,self.scene=axes,scene
        self.module=_cg.module('d0_certificate')
        self.tree=_ProjectedBVH(*base_mesh)
        boxes,links,self.roots=altered_cells(scene)
        self.boxes=cp.asarray(boxes)
        self.links=cp.asarray(links)
        self.change_kernel=_cg.kernel('verify_guard', 'possible_components')
        self.stats=dict(axes_prepared=0,poses_attempted=0,edit_nodes=len(boxes),D0_s=0.,final_guard_s=0.)

    def release(self,q,axis):
        t=time.perf_counter()
        scene=self.scene
        direction=self.axes[axis]
        frame=axis_frame(direction)
        tree=self.tree
        tree.orient(self.module,cp.asarray(frame))
        self.stats['axes_prepared']+=1
        projected=cp.asarray(q@frame.T,order='C')
        n=len(q)
        flags=cp.empty(n,cp.uint8)
        self.module.get_function('d0_flags')(((n+127)//128,),(128,),
            (projected,np.int32(n),tree.projected,tree.faces,tree.nodes,tree.bounds,np.float64(scene.radius),
             np.float64(scene.length),np.float64(scene.holder),np.float64(EPS),flags))
        world=cp.asarray(q,order='C')
        dirs=cp.broadcast_to(cp.asarray(direction),world.shape).copy(order='C')
        if self.roots:
            edits=cp.empty(n,cp.uint8)
            self.change_kernel(((n+127)//128,),(128,),(world,dirs,np.int32(n),self.boxes,self.links,
                np.int32(self.roots),np.float64(scene.radius),np.float64(scene.length),
                np.float64(scene.holder),np.float64(EPS),edits))
            flags|=edits
        possible=flags.get()
        self.stats['D0_s']+=time.perf_counter()-t
        # The native final C0+edit volume may independently clear one part,
        # even when a D0 projected support upper was too conservative.
        t=time.perf_counter()
        unresolved=np.flatnonzero(possible!=0)
        if len(unresolved):
            possible[unresolved]&=scene.guard_components(q[unresolved],np.broadcast_to(direction,(len(unresolved),3)))
        self.stats['final_guard_s']+=time.perf_counter()-t
        self.stats['poses_attempted']+=n
        return possible==0

    def edit_flags(self,q,u):
        n=len(q)
        if not n or not self.roots:
            return np.zeros(n,np.uint8)
        scene=self.scene
        edits=cp.empty(n,cp.uint8)
        self.change_kernel(((n+127)//128,),(128,),(cp.asarray(q,order='C'),cp.asarray(u,order='C'),np.int32(n),self.boxes,self.links,
                np.int32(self.roots),np.float64(scene.radius),np.float64(scene.length),
                np.float64(scene.holder),np.float64(EPS),edits))
        return edits.get()

"""Interval bounds for max_w [min(-phi_C(w),-T(w))]_+ after the binary audit.

The workpiece domain covers the declared entire D0 solid and every changed
native brick. Tool union and the joint metric match IntervalScene.tool.
A coarse cell kept at a budget cutoff still participates in the maximum.
"""
from itertools import product
from time import perf_counter

import numpy as np


_CHILDREN=np.asarray(list(product((0,1),repeat=3)),dtype=np.int64)


def _tools(centers,half,q,u,ball_only,r,l,h):
    """Return signed tool-depth upper in each AABB and exact depth at center."""
    rel=centers-q
    axial=np.einsum('ij,ij->i',rel,u)
    off=rel-axial[:,None]*u
    radial=np.linalg.norm(off,axis=1)
    ball_upper=r-np.linalg.norm(np.maximum(np.abs(rel)-half,0.),axis=1)
    # Unit radial direction at the box center gives a supporting plane for
    # the convex distance to the tool axis, including the degenerate axis.
    direction=off/np.maximum(radial[:,None],1.e-200)
    # Match the stored floating unit vector exactly. For A=I-u u^T the
    # gradient of ||A rel|| is A^T direction, also for tiny unit roundoff.
    radial_gradient=direction-u*np.einsum('ij,ij->i',direction,u)[:,None]
    radial_lo=np.maximum(0.,radial-np.sum(half*np.abs(radial_gradient),axis=1))
    axial_hi=axial+np.sum(half*np.abs(u),axis=1)
    shaft_upper=np.minimum(r-radial_lo,axial_hi)
    holder_upper=np.minimum(h-radial_lo,axial_hi-l)
    tool_upper=np.where(ball_only,ball_upper,np.maximum.reduce([ball_upper,shaft_upper,holder_upper]))
    components=np.column_stack((r-np.linalg.norm(rel,axis=1),np.minimum(r-radial,axial),np.minimum(h-radial,axial-l)))
    components[ball_only,1:]=-np.inf
    part=np.argmax(components,axis=1)
    return tool_upper,components[np.arange(len(part)),part],part


def joint_penetration_brackets(scene,q,u,ball_only,lower_um=None,clear=None,*,pair_budget=16384,target_gap_um=10.):
    """Bound defined fixed poses; supplied lower_um is a verified joint witness.

    q,u have shape (N,3). A ball-only row requires no orientation. For all
    other rows u is the actual tested unit axis. The optional clear mask is
    a positive clearance certificate for that pose's exact component scope.
    """

    started=perf_counter()
    q=np.asarray(q,dtype=float).reshape(-1,3);u=np.asarray(u,dtype=float).reshape(-1,3).copy()
    n=len(q);ball=np.broadcast_to(np.asarray(ball_only,dtype=bool),(n,))
    clear=np.zeros(n,bool) if clear is None else np.broadcast_to(np.asarray(clear,dtype=bool),(n,))
    lower=np.zeros(n) if lower_um is None else np.broadcast_to(np.asarray(lower_um,dtype=float),(n,)).copy()*.001
    if len(u)!=n or not np.isfinite(q).all() or not np.isfinite(lower).all() or np.any(lower<0):
        raise ValueError('finite pose centers and nonnegative verified lower bounds required')
    u[ball]=[0.,0.,1.]
    if not np.isfinite(u).all() or np.any(np.abs(np.linalg.norm(u,axis=1)-1)>1.e-8):
        raise ValueError('unit orientation required for each full-tool pose')
    if pair_budget<0 or target_gap_um<0 or np.any(lower[clear]>EPS+1.e-10):
        raise ValueError('invalid bracket budget, target, or conflicting clearance certificate')
    r,l,h=scene.radius,scene.length,scene.holder
    result_source=np.full(n,'native_root_and_global_tool',dtype=object)
    lower_source=np.where(lower>0,'supplied_strict_witness','nonnegative_depth').astype(object)
    lower_world=np.full((n,3),np.nan);lower_component=np.full(n,-1,dtype=np.int8)
    bounds=scene.bounds.copy()
    level=scene.root_level
    roots=scene.roots
    if len(scene.keys):
        bounds[0]=np.minimum(bounds[0],scene.keys.min(0)*16*scene.h)
        bounds[1]=np.maximum(bounds[1],(scene.keys.max(0)+1)*16*scene.h)
        extra=np.unique(scene.keys//(1<<(level-4)),axis=0)
        roots=np.unique(np.concatenate((roots,extra)),axis=0)
    guard=1.e-9*(1.+max(np.max(np.abs(bounds)),np.max(np.abs(q),initial=0.)))
    span=(bounds[1]-bounds[0])*.5;mid=(bounds[1]+bounds[0])*.5
    toolcap=np.where(ball,r,max(r,h))
    # Outside D0's declared bounds and the edit bricks, phi_C cannot be
    # negative. This global bound remains valid without any per-pose boxes.
    hi_tool,_,_=_tools(mid[None],span,q,u,ball,r,l,h)
    allclear=not np.any(~clear)
    root_depth=0. if allclear else max(0.,float(-scene.intervals(level,roots)[:,0].min()))
    upper=np.maximum(0.,np.minimum.reduce((np.full(n,root_depth+guard),hi_tool+guard,toolcap+guard)))
    upper[clear]=EPS;result_source[clear]='binary_pose_certificate'
    if np.any(lower>upper+guard):raise ValueError('supplied witness exceeds full-domain bracket')
    upper=np.maximum(upper,lower)
    remaining=int(pair_budget);used=0;rounds=0;unique_boxes=0
    rows=np.flatnonzero((~clear)&(upper>lower+target_gap_um*.001))
    eligible=len(rows)
    # Only select a pose if the full root cover can be visited. All other
    # poses keep their global conservative field/tool bound.
    count=min(len(rows),remaining//max(1,len(roots)))
    if count<len(rows):
        rows=rows[np.argsort(-lower[rows],kind='stable')[:count]]
    keys=np.tile(roots,(len(rows),1));owner=np.repeat(rows,len(roots))
    parent_upper=upper[owner];held=np.zeros(n)
    while len(owner):
        remaining-=len(owner);used+=len(owner);rounds+=1
        distinct,inverse=np.unique(keys,axis=0,return_inverse=True)
        unique_boxes+=len(distinct)
        width=scene.h*2.**level;centers=(distinct+.5)*width
        phi_lo=scene.intervals(level,distinct)[:,0]
        phi=np.asarray(scene.field.workpiece(centers),dtype=float)
        xyz=centers[inverse]
        t_upper,t_at,part=_tools(xyz,width/2,q[owner],u[owner],ball[owner],r,l,h)
        node_upper=np.minimum(parent_upper,np.maximum(0.,np.minimum(-phi_lo[inverse],t_upper+guard)))
        at=np.maximum(0.,np.minimum(-phi[inverse],t_at)-guard)
        # Store the actual winning center, not a box bound used as a witness.
        best=np.zeros(n);np.maximum.at(best,owner,at)
        win=(at==best[owner]) & (at>lower[owner]);win_rows=owner[win]
        lower_world[win_rows]=xyz[win];lower_component[win_rows]=part[win]
        lower[win_rows]=at[win];lower_source[win_rows]='native_cell_center_witness'
        bound=held.copy();np.maximum.at(bound,owner,node_upper)
        active=np.unique(owner)
        upper[active]=np.maximum(lower[active],np.minimum(upper[active],bound[active]))
        result_source[active]='native_dyadic_interval'
        split=np.flatnonzero(node_upper>lower[owner]+target_gap_um*.001)
        limit=remaining//8
        if not len(split) or not limit or level<=-15:break
        if len(split)>limit:
            # Leave all unrefined/pruned boxes in held as a live upper bound.
            priority=node_upper[split]-lower[owner[split]]
            split=split[np.argpartition(-priority,limit-1)[:limit]]
        retain=np.ones(len(owner),bool);retain[split]=False
        np.maximum.at(held,owner[retain],node_upper[retain])
        keys=(2*keys[split,None,:]+_CHILDREN).reshape(-1,3)
        parent_upper=np.repeat(node_upper[split],8);owner=np.repeat(owner[split],8)
        level-=1
    diag=dict(scope='entire declared D0 and all edited native bricks; indicated fixed poses only',
              metric='max over workpiece of positive min(workpiece field depth, tool component depth)',
              pose_count=n,ball_only_poses=int(ball.sum()),binary_certificate_poses=int(clear.sum()),
              eligible_interval_poses=eligible,root_refined_poses=len(rows),root_boxes=len(roots),
              pair_budget=int(pair_budget),box_pose_evaluations=int(used),distinct_boxes_visited_by_level=int(unique_boxes),
              refinement_levels=int(rounds),target_gap_um=float(target_gap_um),
              unresolved_precision_poses=int(np.count_nonzero((~clear)&((upper-lower)*1000>target_gap_um))),
              wall_s=perf_counter()-started)
    return dict(lower_um=lower*1000,upper_um=upper*1000,gap_um=(upper-lower)*1000,
                upper_source=result_source,lower_source=lower_source,lower_witness_mm=lower_world,
                lower_component_index=lower_component,diagnostics=diag)

"""Ranked field queries in pose batches; serial work is confined to evidence formatting."""
import numpy as np


def decoded(code,w,depth,part):
    if code==0:return Verdict(False)
    if code==1:return Verdict(True,('ball','shaft','holder')[part],w,float(1000*depth))
    return Verdict(True,reason='exhausted' if code==2 else 'min_leaf')

def evaluated(wave,q,u,ball=False,known_nodes=None):
    s=wave.scene;n=len(q)
    code=np.full(n,255,np.uint8);depth=np.zeros(n);w=np.full((n,3),np.nan);part=np.full(n,-1,int)
    if not n:return code,depth,w,part
    strict=np.full(n,-1,int) if ball else (s.strict_pose_batch(q,u) if known_nodes is None else known_nodes)
    rows=np.flatnonzero(strict>=0)
    if len(rows):
        hits=s.guard_centers[strict[rows],:3]
        rel=hits-q[rows];d=u[rows];ax=(rel*d).sum(axis=1)
        radial=np.linalg.norm(rel-ax[:,None]*d,axis=1)
        tool=np.column_stack((np.linalg.norm(rel,axis=1)-s.radius,np.maximum(radial-s.radius,-ax),
                              np.maximum(radial-s.holder,s.length-ax)))
        aa=tool.argmin(axis=1);joint=-np.maximum(s.guard_field[strict[rows]],tool[np.arange(len(rows)),aa])
        ok=joint>EPS
        hit=rows[ok];code[hit]=1;depth[hit]=joint[ok];w[hit]=hits[ok];part[hit]=aa[ok]
    rem=np.flatnonzero(code==255)
    if len(rem):
        c,d,h,pt=wave.solve(q[rem],u[rem],np.full(len(rem),ball,bool))
        code[rem]=c;depth[rem]=d;w[rem]=h;part[rem]=pt
    return code,depth,w,part

def batch_sites(wave,axes,p,q,axes_for,contact_bad,preferred=None,label='B',no_center=None):
    s=wave.scene;n=len(q)
    no_center=np.zeros(n,bool) if no_center is None else np.asarray(no_center,bool)
    stats=dict(tested_poses=0,first_axis_checked=0,first_axis_passed=0,gpu_witnesses_used=0,
               first_axis_gpu_witnesses=0,batch_ray_releases=0)
    chosen=np.full(n,-1,int);failures=[[] for _ in range(n)];balls={}
    for start in range(0,n,128):
        ids=np.arange(start,min(start+128,n));m=len(ids)
        directions=np.array([axes_for(i) for i in ids],int)
        if preferred is not None:
            lead=np.asarray(preferred).reshape(n,-1)[ids,0]
            change=np.flatnonzero((lead>=0)&(lead!=directions[:,0]))
            for r in change:
                j=np.flatnonzero(directions[r]==lead[r])
                if not len(j):raise ValueError('preferred axis outside tested set')
                directions[r]=np.r_[lead[r],np.delete(directions[r],j[0])]
        shape=directions.shape
        codes=np.full(shape,255,np.uint8);depth=np.zeros(shape);w=np.full((*shape,3),np.nan);part=np.full(shape,-1,int)
        fixed=np.flatnonzero(~contact_bad[ids])
        if len(fixed):
            at=(fixed,np.zeros(len(fixed),int))
            codes[at],depth[at],w[at],part[at]=evaluated(wave,q[ids[fixed]],axes[directions[at]])
            yes=fixed[codes[at]==0]
            chosen[ids[yes[~contact_bad[ids[yes]]]]]=directions[yes[~contact_bad[ids[yes]]],0]
        stats['tested_poses']+=len(fixed)
        stats['first_axis_checked']+=len(fixed)
        stats['first_axis_passed']+=int((chosen[ids]>=0).sum())
        pending=np.flatnonzero((chosen[ids]<0)&~contact_bad[ids])
        if shape[1]>1 and len(pending):
            at=(pending,np.ones(len(pending),int))
            codes[at],depth[at],w[at],part[at]=evaluated(wave,q[ids[pending]],axes[directions[at]])
            yes=pending[codes[at]==0];chosen[ids[yes]]=directions[yes,1]
            stats['tested_poses']+=len(pending)
            pending=pending[codes[at]!=0]
        if shape[1]>2 and len(pending):
            rr=np.repeat(pending,shape[1]-2);cc=np.tile(np.arange(2,shape[1]),len(pending))
            ax=directions[rr,cc]
            nodes=s.strict_pose_batch(q[ids[rr]],axes[ax])
            stats['tested_poses']+=len(rr)
            hit=nodes>=0
            if hit.any():
                pos=rr[hit],cc[hit]
                codes[pos],depth[pos],w[pos],part[pos]=evaluated(wave,q[ids[rr[hit]]],axes[ax[hit]],known_nodes=nodes[hit])
                stats['gpu_witnesses_used']+=int((codes[pos]==1).sum())
            unknown=np.where(codes[pending]==255,np.arange(shape[1]),shape[1])
            gray=np.sort(unknown,axis=1)
            for off in range(0,shape[1],4):
                r,k=np.nonzero((gray[:,off:off+4]<shape[1])&(chosen[ids[pending],None]<0))
                if not len(r):break
                row=pending[r];col=gray[r,off+k];index=row,col
                codes[index],depth[index],w[index],part[index]=evaluated(wave,q[ids[row]],axes[directions[index]],known_nodes=np.full(len(row),-1))
                yes=codes[index]==0
                if yes.any():
                    won,first=np.unique(row[yes],return_index=True)
                    chosen[ids[won]]=directions[row[yes][first],col[yes][first]]
        for r in np.flatnonzero(chosen[ids]<0):
            i=ids[r]
            if contact_bad[i]:
                failures[i].append((-1,Verdict(True,reason='closest_zero_unresolved' if no_center[i] else 'ball_contact_residual')))
            for j in np.flatnonzero((codes[r]!=255)&(codes[r]!=0)):
                failures[i].append((int(directions[r,j]),decoded(codes[r,j],w[r,j],depth[r,j],part[r,j])))
    failed=np.flatnonzero(chosen<0)
    balltest=np.array([i for i in failed if not no_center[i] and not any(v.component=='ball' for _,v in failures[i])],int)
    if len(balltest):
        c,d,h,pt=evaluated(wave,q[balltest],np.broadcast_to(axes[0],(len(balltest),3)),ball=True)
        balls={i:decoded(c[j],h[j],d[j],pt[j]) for j,i in enumerate(balltest)}
    balls.update({int(i):Verdict(True,reason='closest_zero_unresolved') for i in np.flatnonzero(no_center)})
    stats['batch_ray_releases']=int((chosen>=0).sum())
    return chosen,failures,balls,stats

class RoundAudit:
    def __init__(self):
        self.covered={}
        self.old_poses={}

    def burial(self,field,points,rows):
        boxes=getattr(field,'retreat_zero',getattr(field,'dirty_zero',None))
        pending=[];records=[None]*len(rows)
        for i,(p,row) in enumerate(zip(points,rows)):
            if boxes is not None and int(row) in self.covered:
                delta=np.maximum(np.maximum(boxes[:,0]-p,p-boxes[:,1]),0.)
                if np.all(np.linalg.norm(delta,axis=1)>field.radius+BURY_MM+1e-8):
                    records[i]=dict(self.covered[int(row)],burial_lower_um=BURY_MM*1000,burial_upper_um=None,
                                    nearest_certified=False,q_near_mm=None,frozen_coverage=True)
                    continue
            pending.append(i)
        ids=np.asarray(pending,int)
        if len(ids):
            _,computed=burial(field,points[ids],rows[ids])
            for i,r in zip(ids,computed):records[i]=r
        self.covered={int(r['row']):r for r in records if r['covered']}
        return np.array([r['covered'] for r in records],bool),records,len(rows)-len(ids)


def terminal_invariants(field,case,verdict):
    inv=verdict['invariants']
    phi=_call(field.workpiece,case.raw_material)
    ids=np.flatnonzero(case.u0_mask)
    covered,rows=burial(field,case.p[ids],ids)
    inv.update(material_checked=True,material_samples=len(phi),material_violations=int((phi>EPS).sum()),
               material_max_outside_um=float(np.maximum(phi,0.).max(initial=0)*1000),
               u0_covered=int(covered.sum()),u0_coverage=float(covered.mean()) if len(ids) else 1.,
               minimum_burial_lower_um=min((r['burial_lower_um'] for r in rows if r['burial_lower_um'] is not None),default=None),
               minimum_burial_upper_um=min((r['burial_upper_um'] for r in rows if r['burial_upper_um'] is not None),default=None),
               burial_unresolved=sum(not r['nearest_certified'] for r in rows))
    verdict['u0_burial']=rows
    verdict['accepted']=bool(verdict.get('converged',verdict['accepted']) and verdict.get('eligible_for_terminal',True) and not inv['material_violations'] and covered.all())
