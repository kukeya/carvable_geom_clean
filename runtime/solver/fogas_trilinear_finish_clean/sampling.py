"""Exclude impossible labels using conservative spatial bounds, before computing certified feet."""
import numpy as np
from scipy.spatial import cKDTree
from .field import box_range
from .field import _CORNERS, _pack


def possible_foot_boxes(field,controls,which,region,levels=3):
    h=field.h
    # Only positive-alpha strata have a compact domain. An outside stratum
    # is only a diagnostic label, it is never a required core/seam gate.
    centers,radii,widths=controls.centers[which],controls.radii[which],controls.widths[which]
    groups=[]
    for c,r,w in zip(centers,radii,widths):
        low=np.floor((c-r-w)/h).astype(int)
        high=np.ceil((c+r+w)/h).astype(int)
        groups.append(np.indices(high-low+1).reshape(3,-1).T+low)
    if not groups:return np.empty((0,3)),h
    ij=np.unique(np.vstack(groups),axis=0)
    x=ij*h;size=h
    for level in range(levels):
        mid=x+.5*size
        upper_product=np.ones(len(mid));lower_product=upper_product.copy()
        for c,r,w in zip(centers,radii,widths):
            dist=np.abs(mid-c)
            close=np.linalg.norm(np.maximum(dist-.5*size,0.),axis=1)
            far=np.linalg.norm(dist+.5*size,axis=1)
            for product,d in ((upper_product,close),(lower_product,far)):
                t=np.clip((r+w-d)/w,0,1)
                product*=1.-t**3*(10+t*(-15+6*t))
        possible=(upper_product<=.01+1e-12) if region==2 else (upper_product<1)&(lower_product>=.01-1e-12)
        x,mid=x[possible],mid[possible]
        if not len(mid):break
        cell=np.floor(mid/h).astype(int);block=cell//16
        code=_pack(block);pos=np.minimum(np.searchsorted(field._sorted,code),max(0,len(field._sorted)-1))
        inside=field._sorted[pos]==code if len(field.keys) else np.zeros(len(x),bool)
        base=field.base_distance(mid)
        lo=base-size*np.sqrt(3)/2-1.e-9;hi=base+size*np.sqrt(3)/2+1.e-9
        ids=np.flatnonzero(inside)
        if len(ids):
            loc=cell[ids,None,:]%16+_CORNERS
            idx=(field._order[pos[ids],None],*loc.transpose(2,0,1))
            v,b=field.values[idx],field.base_values[idx]
            lo[ids],hi[ids]=box_range(field,x[ids],size,v,b,mid_base=base[ids])
        x=x[(lo<=0)&(hi>=0)]
        if level+1==levels or not len(x):break
        size*=.5;x=(x[:,None]+_CORNERS*size).reshape(-1,3)
    return x+size*.5,size


def prune_pool(field,controls,which,region,points,upper,levels=3):
    if not region or not len(points):return np.ones(len(points),bool)
    cells,size=possible_foot_boxes(field,controls,which,region,levels)
    if not len(cells):return np.zeros(len(points),bool)
    # Every target foot is within half a cell diagonal of one such center.
    return cKDTree(cells).query(points)[0]<=upper+size*np.sqrt(3)/2+1.e-8

"""Native added-surface area quadrature and sampling on edited -R voxels."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from itertools import product

BITS=np.array(list(product((0,1),repeat=3)))
LIFT=.001  # mm, the sampling boundary; independent of the collision tolerance


def crossing_cells(field):
    """Choose only changed trilinear cells which contain the erosion isolevel."""
    from .field import surface_cells
    cells,values,_=surface_cells(field,-field.radius)
    visible=(cells[:,2]+1)*field.h>field.z_min
    return cells[visible],values[visible]


def _labels(controls,q):
    centers=getattr(controls,'centers',None)
    if centers is None or not len(centers):
        return np.zeros(len(q),int)
    tree=cKDTree(centers)
    outer=controls.radii+controls.widths
    a,b=tree.query_pairs(2*outer.max(),output_type='ndarray').T
    overlap=np.linalg.norm(centers[a]-centers[b],axis=1)<=outer[a]+outer[b]
    graph=coo_matrix((np.ones(overlap.sum()),(a[overlap],b[overlap])),shape=(len(centers),len(centers)))
    _,component=connected_components(graph,directed=False)
    nearest=tree.query(q,k=1)[1]
    label=component[nearest].copy()
    # At a positive-weight foot, ownership is the *covering* component;
    # the nearest center alone can belong to a smaller disjoint support.
    queries=cKDTree(q)
    for i,(center,r) in enumerate(zip(centers,outer)):
        rows=queries.query_ball_point(center,r-1.e-12)
        if len(rows):label[rows]=component[i]
    return label


def erosion_feet(field, p):
    """Use the reconstruction BVH directly where D0 certifies its closest root.

    A clipped raw zero cell need not coincide with the final mixed zero.
    Unproved candidates go to the native boundary oracle.
    """
    local=getattr(field,'local_boundary',None)
    stats=field.__dict__.setdefault('projection_queries',dict(direct=0,refined=0))
    if local is None or field.base_closest is None or not len(p):
        stats['refined']+=len(p)
        return field.closest_zero(p)
    old=field.base_closest(p)
    d0=field.base_distance(p)
    q=old.copy()
    dist=np.linalg.norm(q-p,axis=1)
    valid=(d0<0)&~field.active_cells(q)&(np.abs(field.distance(q))<1e-9)&(np.abs(dist+d0)<1e-8)
    rows=np.flatnonzero(~valid)
    if len(rows):
        z,original=local
        ds,trial=z.distance(p[rows],tolerance_mm=.0002,return_closest=True)
        if original is not None:
            od,of=original.query(p[rows])
            take=od<ds
            trial[take]=of[take]
        from .field import roots
        trial,root_ok=roots(field,trial)
        rr=np.linalg.norm(trial-p[rows],axis=1)
        ok=root_ok&(d0[rows]<0)&(rr+d0[rows]<=.00039)&(rr>=-d0[rows]-1e-8)
        q[rows[ok]]=trial[ok];dist[rows[ok]]=rr[ok];valid[rows[ok]]=True
    lower=np.maximum(0.,-d0-1e-8);upper=dist+1e-7
    rows=np.flatnonzero(~valid)
    stats['direct']+=len(p)-len(rows);stats['refined']+=len(rows)
    if len(rows):
        q[rows],lower[rows],upper[rows],valid[rows]=field.closest_zero(p[rows])
    return q,lower,upper,valid


def project_erosion(points,feet,valid,radius):
    gap=points-feet
    length=np.linalg.norm(gap,axis=1)
    result=points.copy()
    move=valid & (length>radius)
    result[move]=feet[move]+gap[move]*(radius/length[move,None])
    return result


def sample_delta(field,controls,density,seed=401,*,interface=None,partition=None):
    """Same area intensity as global sampling; stratify seam/core per component.

    Each axis chart intersects a trilinear voxel on lines affine in that
    coordinate. For normal n, all three charts count projected mass sum|n_i|.
    Weighting individual hits by its reciprocal yields native surface area.
    Four jittered equal-area strata per voxel/chart estimate the integral.
    The actual saved positions are evaluated on the native field itself.
    """
    if not np.isfinite(density) or density<=0:
        raise ValueError('expected finite positive sites per square millimetre')
    ii,values=crossing_cells(field) if interface is None else interface
    p_all=[];q_all=[];w_all=[]
    rng=np.random.default_rng(seed)
    strata=np.array(list(product((0,1),repeat=2)))
    for start in range(0,len(ii),8192):
        cells,vals=ii[start:start+8192],values[start:start+8192]
        for axis in range(3):
            other=np.flatnonzero(np.arange(3)!=axis)
            frac=np.zeros((len(cells),4,3))
            uv=(strata+rng.random((len(cells),4,2)))/2
            frac[:,:,other]=uv
            from .field import ray_hits
            starts=((cells[:,None,:]+frac)*field.h).reshape(-1,3)
            ends=starts.copy();ends[:,axis]+=field.h
            p=ray_hits(field,starts,ends,-field.radius)
            mask=p[:,2]>field.z_min+1.e-7
            p=p[mask]
            if not len(p):
                continue
            final_phi=np.asarray(field.workpiece(p))
            old_phi=np.maximum(field.base_distance(p)+field.radius,field.z_min-p[:,2])
            keep=(old_phi-final_phi>LIFT)&(np.abs(final_phi)<2.e-6)
            p=p[keep]
            if not len(p):
                continue
            gradient=np.asarray(field.gradient(p))
            lengths=np.linalg.norm(gradient,axis=1)
            if np.any(lengths<1e-10):
                raise ValueError('singular -R level in modified surface quadrature')
            normal=gradient/lengths[:,None]
            q_all.append(p+field.radius*normal)
            p_all.append(p)
            w_all.append(field.h**2/4/np.abs(normal).sum(axis=1))
    audit=dict(scheme='frozen native registrations plus changed-voxel native area sampling',
               seed=seed,density_per_mm2=float(density),actual_lift_threshold_mm=LIFT,
               changed_surface_cells=len(ii),fixture='machining cap excluded',chart_strata=4,
               missing_core_controls=[],missing_seam_controls=[],area_quadrature_candidates=0,
               measured_added_area_mm2=0.,area_uniform_count=0,supplemental_count=0,strata=[])
    if not p_all:
        return np.empty((0,3)),np.empty((0,3)),audit
    p,q,w=np.concatenate(p_all),np.concatenate(q_all),np.concatenate(w_all)
    # Area quadrature uses the native level-set normal. Use its extrapolation
    # only for provisional strata, never as a final tool center.
    alpha=controls.alpha(q)
    region=np.where(alpha>.99,2,np.where(alpha>0,1,0))
    strata_ids=3*_labels(controls,q)+region
    groups,inv=np.unique(strata_ids,return_inverse=True)
    area=np.bincount(inv,weights=w)
    target=int(np.floor(area.sum()*density+.5))
    goal=max(target,len(groups))
    # Allocate by largest deficit, preserving every sampled closure stratum.
    quota=np.maximum(1,np.floor(area*density).astype(int))
    while quota.sum()<goal:
        quota[np.argmax(area*density-quota)]+=1
    while quota.sum()>goal:
        deficit=np.where(quota>1,quota-area*density,-np.inf)
        quota[np.argmax(deficit)]-=1
    chosen=[]
    for g,count in enumerate(quota):
        ids=np.flatnonzero(inv==g)
        if len(ids)<count:
            raise ValueError('requested density exceeds native quadrature')
        weights=w[ids]
        keep=rng.choice(ids,int(count),p=weights/weights.sum(),replace=False)
        chosen.append(keep)
        audit['strata'].append(dict(component=int(groups[g]//3),region=('outside_control_foot','seam','core')[groups[g]%3],
                                    area_mm2=float(area[g]),count=int(count)))
    ids=np.concatenate(chosen)
    audit.update(area_quadrature_candidates=len(w),measured_added_area_mm2=float(area.sum()),
                 area_uniform_count=target,supplemental_count=goal-target,requested_total=goal,
                 measured_density_per_mm2=float(goal/area.sum()))
    # Conditions for certification follow the final field, including any
    # exact D0 branch competing with a changed trilinear zero cell.
    feet,lower,upper,valid=erosion_feet(field,p[ids])
    feet,lower,upper,valid=(np.asarray(v) for v in (feet,lower,upper,valid))
    valid=valid.astype(bool)&np.isfinite(feet).all(axis=1)&np.isfinite(lower)&np.isfinite(upper)
    if np.any(valid & ((upper<lower)|(lower<0))):
        raise ValueError('invalid closest-zero distance interval')
    safe=feet.copy()
    safe[~valid]=p[ids][~valid]  # numerical placeholder, never a tested ball
    # Reconcile provisional strata with true feet; when a small seam edge
    # has moved, a certified replacement from the same stratum is required.
    def actual_labels(ff):
        a=controls.alpha(ff)
        return 3*_labels(controls,ff)+np.where(a>.99,2,np.where(a>0,1,0))
    actual=actual_labels(safe)
    extra=[]
    remaining_groups=set(groups.tolist())-set(actual[valid & (project_erosion(p[ids],safe,valid,field.radius)[:,2]>=field.z_min)].tolist())
    empty_after_exact=[]
    control_components=_labels(controls,controls.centers) if remaining_groups else []
    for group in sorted(g for g in remaining_groups if g%3):
        # Normal-extrapolated chart labels are only a proposal. A real core
        # can be in another provisional stratum (and vice versa). Search the
        # complete finite quadrature footprint before declaring it absent.
        known=valid & np.isfinite(safe).all(axis=1)
        if not known.any():continue
        upper_to_zero=cKDTree(safe[known]).query(p)[0]+.001
        relevant=np.zeros(len(p),bool)
        for center,r in zip(controls.centers[control_components==group//3],controls.outer[control_components==group//3]):
            relevant |= np.linalg.norm(p-center,axis=1)<=upper_to_zero+r+1e-8
        pool=np.setdiff1d(np.flatnonzero(relevant),ids)
        from .field import roots

        approximated,feasible=roots(field,q[pool])
        pool_upper=upper_to_zero[pool]
        pool_upper[feasible]=np.minimum(pool_upper[feasible],np.linalg.norm(p[pool[feasible]]-approximated[feasible],axis=1)+1e-6)
        possible=prune_pool(field,controls,control_components==group//3,group%3,p[pool],pool_upper)
        pool=pool[possible];approximated=approximated[possible];feasible=feasible[possible]
        # Cheap feasible competitors tighten the upper sphere before an
        # expensive closest-point certificate is requested for a label.
        if len(pool) and field.backend=='cupy' and field.base_closest is not None:
            sf=field._oracle().surface
            if sf is not None:
                _,candidate=sf.distance(p[pool],return_closest=True)
                projected,confirmed=roots(field,candidate)
                better=confirmed & (np.linalg.norm(p[pool]-projected,axis=1)+1e-6<pool_upper[possible])
                current_upper=pool_upper[possible].copy()
                current_upper[better]=np.linalg.norm(p[pool[better]]-projected[better],axis=1)+1e-6
                approximated[better]=projected[better];feasible[better]=True
                old=field.base_closest(p[pool])
                pure=~field._oracle().cell_mask(np.floor(old/field.h).astype(int))
                pure &= np.abs(field.base_distance(old))<=1e-7
                current_upper[pure]=np.minimum(current_upper[pure],np.linalg.norm(p[pool[pure]]-old[pure],axis=1)+1e-6)
                possible2=prune_pool(field,controls,control_components==group//3,group%3,p[pool],current_upper,levels=5)
                pool=pool[possible2];approximated=approximated[possible2];feasible=feasible[possible2]
        approx=np.full(len(pool),-1)
        if feasible.any():approx[feasible]=actual_labels(approximated[feasible])
        order=np.lexsort((strata_ids[pool]!=group,approx!=group))
        unresolved=int((~valid & relevant[ids]).sum())
        found=False
        for first in range(0,len(pool),64):
            selected=pool[order[first:first+64]]
            ef,el,eu,ev=erosion_feet(field,p[selected])
            ef,el,eu,ev=map(np.asarray,(ef,el,eu,ev))
            ok=ev.astype(bool)&np.isfinite(ef).all(axis=1)&np.isfinite(el)&np.isfinite(eu)
            unresolved+=int((~ok).sum())
            ok &= project_erosion(p[selected],ef,ok,field.radius)[:,2]>=field.z_min
            labels=np.full(len(ef),-1,int)
            if ok.any():labels[ok]=actual_labels(ef[ok])
            good=np.flatnonzero(ok&(labels==group))
            if len(good):
                k=good[0];extra.append((selected[k],ef[k],float(el[k]),float(eu[k]),group))
                found=True;break
        if not found and unresolved==0:empty_after_exact.append(group)
    audit['empty_quadrature_strata_after_exact_foot_search']=empty_after_exact
    if extra:
        ids=np.r_[ids,[e[0] for e in extra]].astype(int)
        safe=np.concatenate((safe,[e[1] for e in extra]))
        lower=np.r_[lower,[e[2] for e in extra]]
        upper=np.r_[upper,[e[3] for e in extra]]
        valid=np.r_[valid,np.ones(len(extra),bool)]
        actual=np.r_[actual,[e[4] for e in extra]]
        audit['supplemental_count']+=len(extra)
    projected=project_erosion(p[ids],safe,valid,field.radius)
    above=projected[:,2]>=field.z_min
    audit['floor_clipped']=int((~above).sum())
    ids,safe,lower,upper,valid,actual,projected=(x[above] for x in (ids,safe,lower,upper,valid,actual,projected))
    absent=set(groups.tolist())-set(actual[valid].tolist())-set(empty_after_exact)
    audit['missing_core_controls']=[g//3 for g in sorted(absent) if g%3==2]
    audit['missing_seam_controls']=[g//3 for g in sorted(absent) if g%3==1]
    observed,nobs=np.unique(actual[valid],return_counts=True)
    audit['certified_foot_strata']=[dict(component=int(g//3),region=('outside_control_foot','seam','core')[g%3],count=int(n)) for g,n in zip(observed,nobs)]
    audit['closest_zero_certified']=valid.tolist()
    audit['closest_zero_lower_mm']=[float(v) if np.isfinite(v) else None for v in lower]
    audit['closest_zero_upper_mm']=[float(v) if np.isfinite(v) else None for v in upper]
    audit['closest_zero_unresolved']=int((~valid).sum())
    audit['max_certified_gap_um']=float(1000*np.max((upper-lower)[valid])) if valid.any() else None
    audit['chart_strata_basis']='provisional extrapolated normals; actual coverage checked using certified zero feet'
    audit['measured_density_per_mm2']=len(ids)/float(area.sum())
    audit['certificate_radius_mm']=float(cKDTree(safe[valid]).query(p)[0].max())+.001 if valid.any() else None
    audit['requested_total']=len(ids)
    if partition is not None:
        chart_upper=cKDTree(safe[valid]).query(p)[0]+.001 if valid.any() else np.zeros(len(p))
        cell_groups,partitioned=partition
        owners=cell_groups[cKDTree((ii+.5)*field.h).query(p)[1]]
        sample_owners=owners[ids]
        def groups_of(labels):
            order=np.argsort(labels,kind='stable')
            return np.split(order,np.cumsum(np.bincount(labels,minlength=int(cell_groups.max())+1))[:-1])
        charts=groups_of(owners);samples=groups_of(sample_owners)
        cell_counts=np.bincount(cell_groups)
        for group in np.unique(cell_groups):
            rows=samples[group];chart=charts[group]
            local={**audit}
            local['certificate_radius_mm']=float(chart_upper[chart].max(initial=0.))
            local['measured_added_area_mm2']=float(w[chart].sum())
            local['changed_surface_cells']=int(cell_counts[group])
            local['area_quadrature_candidates']=len(chart)
            local['area_uniform_count']=min(len(rows),int(np.floor(w[chart].sum()*density+.5)))
            local['supplemental_count']=len(rows)-local['area_uniform_count']
            local['closest_zero_unresolved']=int(np.sum(~valid[rows]))
            for key in ('closest_zero_lower_mm','closest_zero_upper_mm','closest_zero_certified'):
                local[key]=[audit[key][j] for j in rows]
            owned=set(strata_ids[chart]//3)
            for key in ('strata','certified_foot_strata'):
                local[key]=[item for item in audit[key] if item['component'] in owned]
            for key in ('missing_core_controls','missing_seam_controls'):
                local[key]=[k for k in audit[key] if k in owned]
            partitioned[int(group)]=(projected[rows],safe[rows],local)
    return projected,safe,audit

"""Incremental area sampling on disjoint support dilations, in world millimetres."""
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from .field import surface_cells

from .reconstruction import blocks_for_spheres
from .reference import Controls


class RoundSampler:
    def __init__(self):
        self.parts = {}
        self.poses = {}

    def sample(self,field,controls,density,seed=401):
        start=perf_counter()
        dirty=getattr(field,'changed_bricks',None)
        width=16*field.h
        self.boxes=None if dirty is None else (dirty*width,(dirty+1)*width)
        centers=controls.centers
        reach=controls.outer+field.radius+np.sqrt(3)*field.h
        keys=blocks_for_spheres(centers,reach)
        keys=[tuple(k) for k in keys if tuple(k) in field._rows]
        parts={};results=[];reused=0;pending=[];frozen_samples=0
        surface=getattr(field,'dirty_surface',None)
        zero=getattr(field,'dirty_zero',None)
        material=getattr(field,'dirty_material',None)
        if material is not None:self.boxes=(material[:,0],material[:,1])
        retreat=getattr(field,'retreat_zero',zero)
        dirty_slabs=set()
        def meets(lo,hi,boxes,margin):
            if not len(boxes):return False
            gap=np.maximum(np.maximum(boxes[:,0]-hi,lo-boxes[:,1]),0.)
            return bool(np.any(np.sum(gap**2,axis=1)<=(margin+1e-7)**2))
        for brick in keys:
            for off in BITS:
                key=tuple(2*np.asarray(brick)+off)
                entry=self.parts.get(key)
                if entry is not None and surface is not None and key not in surface:
                    lo=np.asarray(key)*width/2;hi=lo+width/2
                    part,r=entry
                    safe=not meets(lo,hi,retreat,r)
                    if safe and len(part[1]):
                        # On an expanding obstacle an old minimizing foot
                        # remains valid unless its own zero cell was edited.
                        q=part[1]
                        safe=not meets(q.min(0),q.max(0),zero,0.)
                    elif safe:
                        safe=not meets(lo,hi,zero,r)
                    if safe and not part[2].get('closest_zero_unresolved') and not part[2].get('missing_core_controls') and not part[2].get('missing_seam_controls'):
                        parts[key]=entry;results.append(part);reused+=1
                        frozen_samples+=len(part[0]);continue
                if surface is None or key in surface or entry is not None or brick not in getattr(self,'previous_bricks',set()):
                    pending.append(key);dirty_slabs.add(brick)
        self.previous_bricks=set(keys)
        if pending:
            brick_ids=sorted(field._rows[key] for key in dirty_slabs)
            cells,vals,base=surface_cells(field,-field.radius,brick_ids)
            mid=(cells+.5)*field.h
            inside=np.zeros(len(mid),bool)
            tree=cKDTree(mid)
            for center,r in zip(centers,reach):
                inside[tree.query_ball_point(center,r)]=True
            from .field import _pack
            inside &= np.isin(_pack(cells//8),_pack(np.asarray(pending)))
            keep=inside & ((cells[:,2]+1)*field.h>field.z_min) & (base.max(1)+field.radius+np.sqrt(3)*field.h>=0)
            cells,vals=cells[keep],vals[keep]
            if len(cells):
                unique,owners=np.unique(cells//8,axis=0,return_inverse=True)
                partitioned={}
                res=sample_delta(field,controls,density,seed,interface=(cells,vals),partition=(owners,partitioned))
                results.append(res)
                for g,part in partitioned.items():
                    parts[tuple(unique[g])]=(part,part[2].get('certificate_radius_mm') or 0.)
        count=len(parts)
        self.parts=parts
        p=np.concatenate([x[0] for x in results]) if results else np.empty((0,3))
        q=np.concatenate([x[1] for x in results]) if results else p.copy()
        audit=dict(scheme='component-wise native added-area quadrature',density_per_mm2=density,seed=seed)
        for key in ('area_uniform_count','supplemental_count','changed_surface_cells','area_quadrature_candidates','measured_added_area_mm2','closest_zero_unresolved'):
            audit[key]=sum(r[2].get(key,0) for r in results)
        for key in ('closest_zero_lower_mm','closest_zero_upper_mm','closest_zero_certified','missing_core_controls','missing_seam_controls','strata','certified_foot_strata'):
            audit[key]=[item for r in results for item in r[2].get(key,[])]
        audit.update(reused_samples=frozen_samples,requested_total=len(p),components=count,reused_components=reused,sampling_s=perf_counter()-start,
                     measured_density_per_mm2=len(p)/audit['measured_added_area_mm2'] if len(p) else 0.)
        return p,q,audit

    def reusable_axes(self,scene,p,q,axes):
        found=np.array([self.poses.get((a.tobytes(),b.tobytes()),-1) for a,b in zip(p,q)],int)
        ids=np.flatnonzero(found>=0)
        if self.boxes is None:found[:]=-1
        elif len(ids):
            clear=scene.edit_disjoint(q[ids],axes[found[ids]],boxes=self.boxes)
            found[ids[~clear]]=-1
        return found
