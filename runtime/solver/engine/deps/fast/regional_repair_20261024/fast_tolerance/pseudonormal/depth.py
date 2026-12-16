"""Deepest geometric intrusion along the original sampled withdrawal rays.

All-hit intervals distinguish material from air. Inside an interval the
unsigned distance to the closed mesh is the penetration depth. Adaptive bounds
use its 1-Lipschitz property and convex distance to one fixed triangle.
This evaluator preserves the original interval and acceptance policy; only
immutable signed-distance preprocessing is cached across queries.
"""
import time
import numpy as np
import igl
import trimesh
from .cached_pseudo import CachedPseudoDistance


def classify_tolerance(strict_mask,lower,upper,epsilon):
    """Keep the original zero-tolerance contract and conservatively relax it."""
    strict=np.asarray(strict_mask,bool);lower=np.asarray(lower,float);upper=np.asarray(upper,float)
    if strict.shape!=lower.shape or strict.shape!=upper.shape or not np.isfinite(epsilon) or epsilon<0:
        raise ValueError('same shapes and a nonnegative finite geometric tolerance required')
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower>upper):
        raise ValueError('invalid depth intervals must not imply accessibility')
    accepted=(strict&(upper<=epsilon)) if epsilon>0 else np.zeros_like(strict)
    uncertain=(strict&(lower<=epsilon)&(upper>epsilon)) if epsilon>0 else np.zeros_like(strict)
    return strict&~accepted,accepted,uncertain


class DepthQuery:
    def __init__(self,mesh):
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            raise ValueError('closed oriented mesh required')
        self.V=np.ascontiguousarray(mesh.vertices,dtype='float64')
        self.F=np.ascontiguousarray(mesh.faces,dtype='int64')
        self.tree=igl.AABB();self.tree.init(self.V,self.F)
        self.roundoff=8*np.finfo('float32').eps*max(1.,float(np.linalg.norm(mesh.extents)))
        self.distance_queries=0
        if mesh.volume<=0 or mesh.body_count!=1:
            # General multi-component/inverted surfaces keep the original winding
            # convention; the fast path targets current single-body MC proxies.
            from ..cached_signed import CachedSignedDistance
            self.signed_distance=CachedSignedDistance(self.V,self.F)
            self.sign_backend='exact_winding_fallback_nonpositive_or_multibody'
        else:
            self.signed_distance=CachedPseudoDistance(self.V,self.F)
            self.sign_backend='cached_feature_pseudonormal'

    def bounds(self,rays,group_targets,resolution,progress=None,target_count=None, threshold=None):
        """rays: [group,origin3,direction3], groups have contiguous integer ids."""
        started=time.perf_counter();rays=np.asarray(rays,float)
        groups=rays[:,0].astype(int);orig=rays[:,1:4];direction=rays[:,4:7]
        group_targets=np.asarray(group_targets,int);ng=len(group_targets)
        nt=int(target_count) if target_count is not None else (int(group_targets.max())+1 if ng else 0)
        if ng==0:
            return dict(lower=np.full(nt,np.inf),upper=np.full(nt,np.inf),best_group=np.full(nt,-1),
                reconstructed_strict=np.ones(nt,bool),roundoff=self.roundoff,
                info=dict(no_eligible_direction=True,seconds=time.perf_counter()-started))
        hits=self.tree.intersect_ray(self.V,self.F,np.ascontiguousarray(orig),np.ascontiguousarray(direction))
        blocked=np.zeros(ng,bool);ray_intersected=np.zeros(len(rays),bool);a=[];b=[];ray_ids=[]
        for i,values in enumerate(hits):
            t=sorted(set(float(v[1]) for v in values if v[1]>=0.))
            ray_intersected[i]=bool(t)
            blocked[groups[i]] |= bool(t)
            t=[0.]+t
            for left,right in zip(t,t[1:]):
                if right>left:a.append(left);b.append(right);ray_ids.append(i)
        a=np.asarray(a);b=np.asarray(b);ray_ids=np.asarray(ray_ids,int)
        if len(a):
            mids=orig[ray_ids]+((a+b)/2)[:,None]*direction[ray_ids]
            signed=self.signed_distance(mids)
            keep=signed<=self.roundoff
            a,b,ray_ids=a[keep],b[keep],ray_ids[keep]
            status=np.where(signed[keep]<-self.roundoff,1,-1).astype(int)
        else:status=np.empty(0,int)
        initial_intervals=len(a);lower=np.zeros(ng)
        empty_upper=np.where(blocked,self.roundoff,0.)

        def evaluate(left,right,ri,status):
            mid=(left+right)/2;xyz=orig[ri]+mid[:,None]*direction[ri]
            dist2,face,_=self.tree.squared_distance(self.V,self.F,np.ascontiguousarray(xyz))
            dm=np.sqrt(np.maximum(dist2,0.));self.distance_queries+=len(dm)
            unknown=status<0
            if np.any(unknown):
                s=self.signed_distance(xyz[unknown])
                status=status.copy();status[unknown]=np.where(s<-self.roundoff,1,np.where(s>self.roundoff,0,-1))
            triangles=self.V[self.F[face]]
            pa=orig[ri]+left[:,None]*direction[ri];pb=orig[ri]+right[:,None]*direction[ri]
            ca=trimesh.triangles.closest_point(triangles,pa);cb=trimesh.triangles.closest_point(triangles,pb)
            triangle_upper=np.maximum(np.linalg.norm(pa-ca,axis=1),np.linalg.norm(pb-cb,axis=1))
            lip_upper=dm+.5*(right-left)*np.linalg.norm(direction[ri],axis=1)
            upper=np.minimum(triangle_upper,lip_upper)+self.roundoff
            lo=np.where(status==1,np.maximum(dm-self.roundoff,0.),0.)
            upper=np.where(status==0,0.,upper)
            return lo,upper,status

        lo,upper,status=evaluate(a,b,ray_ids,status)
        np.maximum.at(lower,groups[ray_ids],lo)
        active=np.ones(len(a),bool);iterations=0;frozen=False
        while True:
            gu=empty_upper.copy()
            np.maximum.at(gu,groups[ray_ids[active]],upper[active]);gu=np.maximum(gu,lower)
            tl=np.full(nt,np.inf);tu=np.full(nt,np.inf)
            np.minimum.at(tl,group_targets,lower);np.minimum.at(tu,group_targets,gu)
            difference=np.zeros(nt);np.subtract(tu,tl,out=difference,where=np.isfinite(tl)&np.isfinite(tu))
            unfinished=difference>resolution
            if threshold is not None:unfinished &= (tl<=threshold)&(tu>threshold)
            if not np.any(unfinished):break
            potential=unfinished[group_targets]&(lower<=tu[group_targets])&(gu>tl[group_targets]+resolution)
            chosen=[]
            for g in np.flatnonzero(potential):
                candidates=np.flatnonzero(active&(groups[ray_ids]==g))
                if len(candidates):chosen.append(int(candidates[np.argmax(upper[candidates])]))
            if not chosen:frozen=True;break
            chosen=np.asarray(chosen,int);mid=(a[chosen]+b[chosen])/2
            if np.any((mid==a[chosen])|(mid==b[chosen])):frozen=True;break
            active[chosen]=False
            left=np.r_[a[chosen],mid];right=np.r_[mid,b[chosen]];rr=np.tile(ray_ids[chosen],2);ss=np.tile(status[chosen],2)
            cl,cu,cs=evaluate(left,right,rr,ss);np.maximum.at(lower,groups[rr],cl)
            a=np.r_[a,left];b=np.r_[b,right];ray_ids=np.r_[ray_ids,rr];upper=np.r_[upper,cu];status=np.r_[status,cs];active=np.r_[active,np.ones(len(left),bool)]
            iterations+=1
            if progress is not None and iterations%20==0:
                progress(dict(iteration=iterations,unfinished=int(unfinished.sum()),maximum_width=float(np.max(tu-tl)),distance_queries=self.distance_queries))
        best=np.array([np.flatnonzero(group_targets==i)[np.argmin(gu[group_targets==i])] if np.any(group_targets==i) else -1 for i in range(nt)])
        strict=np.ones(nt,bool)
        for i in range(nt):strict[i]=bool(np.all(blocked[group_targets==i]))
        return dict(lower=tl,upper=tu,best_group=best,group_lower=lower,group_upper=gu,
            reconstructed_strict=strict,ray_hit_groups=blocked,ray_intersected=ray_intersected,roundoff=self.roundoff,
            info=dict(seconds=time.perf_counter()-started,inside_intervals=initial_intervals,
                distance_queries=self.distance_queries,refinement_iterations=iterations,
                machine_stagnation=frozen,target_resolution=resolution))
