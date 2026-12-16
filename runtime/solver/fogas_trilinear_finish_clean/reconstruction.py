import cg_native as _cg
from itertools import product
"""World-grid invalidation and immutable source-facet selection."""
import numpy as np
from scipy.spatial import cKDTree
from .field import H,BLOCK,_pack,_OFFSETS

WIDTH=H*BLOCK


def blocks_for_spheres(centers,radii):
    parts=[]
    for c,r in zip(np.asarray(centers,float),radii):
        lo=np.floor((c-r)/WIDTH-1e-9).astype(int)
        hi=np.floor((c+r)/WIDTH+1e-9).astype(int)
        keys=np.indices(hi-lo+1,dtype=int).reshape(3,-1).T+lo
        gap=np.maximum(np.maximum(keys*WIDTH-c,c-(keys+1)*WIDTH),0.)
        parts.append(keys[(gap*gap).sum(1)<=r*r+1.e-10])
    return np.unique(np.vstack(parts),axis=0) if parts else np.empty((0,3),int)


from numba import njit

@njit
def _in_bricks(x, origin, grid):
    hit=np.zeros(len(x),np.bool_)
    for i in range(len(x)):
        a,b,c=x[i,0]//BLOCK-origin[0],x[i,1]//BLOCK-origin[1],x[i,2]//BLOCK-origin[2]
        for aa in range(a-int(x[i,0]%BLOCK==0),a+1):
            if aa<0 or aa>=grid.shape[0]:continue
            for bb in range(b-int(x[i,1]%BLOCK==0),b+1):
                if bb<0 or bb>=grid.shape[1]:continue
                for cc in range(c-int(x[i,2]%BLOCK==0),c+1):
                    if 0<=cc<grid.shape[2] and grid[aa,bb,cc]:hit[i]=True
    return hit

def node_membership(x,keys):
    """Closed brick union, including low-side owners of shared faces and edges."""
    if len(keys) and len(x)>65536:
        origin=keys.min(0);shape=keys.max(0)-origin+1
        if np.prod(shape.astype(float))<16_000_000:
            occupancy=np.zeros(tuple(shape),bool)
            occupancy[tuple((keys-origin).T)]=True
            return _in_bricks(x,origin,occupancy)
    code=np.sort(_pack(keys))
    if not len(code):return np.zeros(len(x),bool)
    owner=x//BLOCK; rem=x%BLOCK
    hit=np.zeros(len(x),bool)
    for step in np.ndindex(2,2,2):
        rows=np.flatnonzero(~hit&np.all((rem==0)|(np.array(step)==0),axis=1))
        k=_pack(owner[rows]-step)
        hit[rows]=code[np.minimum(np.searchsorted(code,k),len(code)-1)]==k
    return hit


def state(controls):
    return {tuple(c):(float(r),float(w),float(f)) for c,r,w,f in zip(controls.centers,controls.radii,controls.widths,controls.factors)}


def dirty_blocks(old,new,halo):
    coords=[];radii=[]
    for c in old.keys()|new.keys():
        if old.get(c)==new.get(c):continue
        for version in (old,new):
            if c in version:
                r,w,_=version[c]
                coords.append(c);radii.append(r+w+halo)
    return blocks_for_spheres(coords,radii)


class FacetIndex:
    """Only original mesh AABBs intersecting a padded query brick go into the local GPU BVH."""
    def __init__(self,mesh):
        v,f=mesh
        self.tri=np.asarray(v)[np.asarray(f,dtype=int)]
        self.lo=self.tri.min(1);self.hi=self.tri.max(1)
        self.mid=(self.lo+self.hi)/2
        half=np.max((self.hi-self.lo)/2,axis=1)
        level=np.floor(np.log2(np.maximum(half,WIDTH)/WIDTH))
        self.groups=[]
        for l in np.unique(level):
            ix=np.flatnonzero(level==l)
            self.groups.append((ix,cKDTree(self.mid[ix]),half[ix].max()))
        self.cached={}
    def query(self,keys,pad):
        # A tight union of boxes: combine only consecutive z bricks in the same column.
        k=np.unique(np.asarray(keys,int),axis=0);seen=[]
        runs=np.split(k,np.flatnonzero(np.any(np.diff(k,axis=0)!=[0,0,1],axis=1))+1)
        for group in runs:
            if not len(group):continue
            token=(tuple(group[0]),tuple(group[-1]),float(pad))
            if token not in self.cached:
                lo=group[0]*WIDTH-pad;hi=(group[-1]+1)*WIDTH+pad
                middle=(lo+hi)/2; rad=np.max(hi-lo)/2
                candidates=[]
                for ids,tree,r in self.groups:
                    ix=ids[tree.query_ball_point(middle,rad+r+1e-9,p=np.inf)]
                    candidates.append(ix[np.all(self.hi[ix]>=lo-1e-9,axis=1)&np.all(self.lo[ix]<=hi+1e-9,axis=1)])
                self.cached[token]=np.concatenate(candidates)
            seen.append(self.cached[token])
        return self.tri[np.unique(np.concatenate(seen))] if seen else self.tri[:0]


def changed_interfaces(previous, current, keys):
    """Conservative cell bounds for surface charts, zero feet and tool sweeps."""
    surface = set()
    zero, retreat, material = [], [], []
    bits = list(np.ndindex(2, 2, 2))
    for key in map(tuple, keys):
        i, j = previous._rows.get(key), current._rows.get(key)
        if i is None and j is None:
            continue
        base = previous.base_values[i] if i is not None else current.base_values[j]
        old = previous.values[i] if i is not None else base
        new = current.values[j] if j is not None else base
        if np.array_equal(old, new):
            continue
        mask = old != new
        slices = [np.s_[a:a+16,b:b+16,c:c+16] for a,b,c in bits]
        changed = np.logical_or.reduce([mask[sl] for sl in slices])
        lower = np.minimum(old, new)
        upper = np.maximum(old, new)
        pad = H*np.sqrt(3)/2 + 2e-6
        lo = np.minimum.reduce([lower[sl] for sl in slices]) - pad
        hi = np.maximum.reduce([upper[sl] for sl in slices]) + pad
        if np.any(changed & (lo<=-current.radius) & (hi>=-current.radius)):
            surface.update(map(tuple,(np.argwhere(changed & (lo<=-current.radius) & (hi>=-current.radius))+np.asarray(key)*BLOCK)//8))
        incr=np.logical_or.reduce([(new[sl]>old[sl]) for sl in slices])
        for boxes, subset in ((zero, (lo<=0)&(hi>=0)),(retreat,incr&(lo<=0)&(hi>=0)),(material,lo<=-current.radius)):
            cells = np.argwhere(changed & subset)
            if len(cells):
                origin = np.asarray(key)*BLOCK
                boxes.append([(origin+cells.min(0))*H,(origin+cells.max(0)+1)*H])
    return surface,*[np.asarray(group).reshape(-1,2,3) for group in (zero,retreat,material)]


def merge(field,previous,local,dirty):
    keep=~node_membership(previous.native_ijk,dirty)
    x=np.concatenate((previous.native_ijk[keep],local.native_ijk))
    d=np.concatenate((previous.native_distances[keep],local.native_distances))
    keys=np.unique(np.concatenate((previous.keys,local.keys)),axis=0)
    old={tuple(k):i for i,k in enumerate(previous.keys)}
    new={tuple(k):i for i,k in enumerate(local.keys)}
    base=np.stack([local.base_values[new[tuple(k)]] if tuple(k) in new else previous.base_values[old[tuple(k)]] for k in keys])
    field.keys=keys;field.base_values=base;field._refresh()
    # Clean slabs already contain exactly the previous authoritative nodes.
    # Copy only dirty slabs and their closed shared faces, edges and corners.
    touched=set(map(tuple,dirty))
    values=base.copy()
    steps=[np.asarray(t) for t in product((-1,0,1),repeat=3) if any(t)]
    for i,k in enumerate(keys):
        key=tuple(k);old_i=old.get(key);new_i=new.get(key)
        updated=local.values[new_i] if new_i is not None else base[i]
        if key in touched:
            values[i]=updated
        elif old_i is not None:
            values[i]=previous.values[old_i]
            for step in steps:
                if tuple(k+step) in touched:
                    face=tuple(0 if v<0 else BLOCK if v>0 else slice(None) for v in step)
                    values[i][face]=updated[face]
        elif new_i is not None:
            values[i]=updated
    field.set_values(values);field.complete_incident_cells()
    field.native_ijk,field.native_distances=x,d
    return int(keep.sum())

"""Immutable world-grid samples and exact nearest-cell screening for one D0 provider."""
import numpy as np
from .field import H, BLOCK as B, _OFFSETS, _pack, _morton
LOW, HIGH = -1.50, 1.20

def _sample_bricks(field,keys):
    result=np.empty((len(keys),17,17,17),np.float32)
    existing=np.array([field._rows.get(tuple(k),-1) for k in keys],int)
    have=existing>=0
    result[have]=field.base_values[existing[have]]
    missing=np.flatnonzero(~have)
    for start in range(0,len(missing),24):
        ids=missing[start:start+24]
        xyz=(keys[ids,None,None,None,:]*B+_OFFSETS)*H
        result[ids]=field.base_distance(xyz.reshape(-1,3)).reshape(-1,17,17,17)
    return result,existing






def near_cells(xyz,cells,radii_mm):
    if not len(cells):
        return np.zeros(len(xyz),bool)
    import cupy as cp
    order=_morton(cells.astype(np.int64))
    pts=2*cells[order]+1
    m=1<<(len(pts)-1).bit_length()
    tree=np.empty((2*m,6),np.int32)
    tree[:,:3]=np.iinfo(np.int32).max;tree[:,3:]=np.iinfo(np.int32).min
    tree[m:m+len(pts),:3]=pts;tree[m:m+len(pts),3:]=pts
    j=m//2
    while j:
        tree[j:2*j,:3]=np.minimum(tree[2*j:4*j:2,:3],tree[2*j+1:4*j:2,:3])
        tree[j:2*j,3:]=np.maximum(tree[2*j:4*j:2,3:],tree[2*j+1:4*j:2,3:])
        j//=2
    d=cp.asarray(np.ascontiguousarray(xyz,dtype=np.int32))
    r=cp.asarray(np.ascontiguousarray(2*radii_mm/H,dtype=float))
    buf=cp.empty(len(xyz),cp.uint8)
    fn=_cg.kernel('near_changed', 'near_changed')
    fn(((len(xyz)+127)//128,),(128,),(d,r,np.int32(len(d)),cp.asarray(tree),np.int32(m),buf))
    return buf.get().astype(bool)


def local_ball_mask(key,centers,radii):
    h=H
    result=np.zeros((17,17,17),bool)
    world=h*(key[:,None]*B +np.arange(17))
    for c,r in zip(centers,radii):
        dx,dy,dz=(world-c[:,None])**2
        result|=(dx[:,None,None]+dy[None,:,None]+dz[None,None,:]) <= (r+1e-10)**2
    return result.ravel()


class ImmutableD0Cache:
    def __init__(self):
        self.block_data={}
        self.mid={}
        self.spheres={}
        self.clips={}
        self.foot_keys=np.empty(0,np.int64)
        self.foot_xyz=np.empty((0,3),float)
        self.foot_valid=np.empty(0,bool)

    def blocks(self,raw,c,r):
        groups=[]
        for center,radius in zip(c,r):
            key=(center.tobytes(),float(radius))
            if key not in self.spheres:
                size=B*H
                lo=np.floor((center-radius)/size).astype(int)
                hi=np.floor((center+radius)/size).astype(int)
                lo-=np.isclose((center-radius)/size,lo,rtol=0,atol=1e-10)
                grid=np.stack(np.meshgrid(*(np.arange(a,b+1) for a,b in zip(lo,hi)),indexing='ij'),-1).reshape(-1,3)
                outside=np.maximum(np.maximum(grid*size-center,center-(grid+1)*size),0.)
                self.spheres[key]=grid[np.sum(outside**2,axis=1)<=radius*radius+1e-12]
            groups.append(self.spheres[key])
        keys=np.vstack([raw.keys,*groups])
        code=_pack(keys)
        order=np.unique(code,return_index=True)[1]
        return keys[order]

    def midpoint(self,raw,keys):
        items=list(map(tuple,keys))
        missing=[k for k in items if k not in self.mid]
        if missing:
            self.mid.update(zip(missing,raw.base_distance((np.asarray(missing)+.5)*B*H)))
        return np.array([self.mid[k] for k in items])

    def geometry(self,raw,c,r,radius,halo,selection=None,query_points=None):
        diag=B*H*np.sqrt(3)/2
        seed=self.blocks(raw,c,r+halo) if query_points is None else raw.keys
        keep=np.abs(self.midpoint(raw,seed))<=diag+1e-6
        keep |= np.array([tuple(k) in raw._rows for k in seed])
        seed=seed[keep]
        inner=radius+2*np.sqrt(3)*H
        outer=2*radius+4*H
        ev=self.blocks(raw,c,r+outer) if query_points is None else selection
        if selection is not None:
            from scipy.spatial import cKDTree
            tree=cKDTree(selection)
            ev=ev[tree.query(ev,p=np.inf)[0]==0]
            if query_points is None:
                seed=seed[tree.query(seed,p=np.inf)[0]<=1+halo/(B*H)]
            else:
                sites=cKDTree(query_points)
                seed=seed[sites.query((seed+.5)*B*H)[0]<=1.5+diag+1e-8]
        union=np.unique(np.concatenate((seed,ev)),axis=0)
        missing=[tuple(k) for k in union if tuple(k) not in self.block_data]
        if missing:
            data,_=_sample_bricks(raw,np.array(missing))
            # Detached per-brick arrays allow independent lifetime decisions.
            self.block_data.update((k,slab.copy()) for k,slab in zip(missing,data))
        def gather(kk):
            return (np.asarray([self.block_data[tuple(k)] for k in kk]),
                    np.array([raw._rows.get(tuple(k),-1) for k in kk],int))
        sb,si=gather(seed);eb,ei=gather(ev)
        selected=[]; protected=[];found=0
        for j,k in enumerate(ev):
            with_centers=np.linalg.norm(c-(k+.5)*B*H,axis=1)<=r+outer+diag
            if not with_centers.any():continue
            cc,rr=c[with_centers],r[with_centers]
            key=(tuple(k),cc.tobytes(),rr.tobytes(),radius)
            if key not in self.clips:
                mandatory=local_ball_mask(k,cc,rr+inner)
                base=eb[j].ravel()
                extended=local_ball_mask(k,cc,rr+outer)
                extended &= base>=LOW-1e-6
                extended &= (base<=HIGH+1e-6) | local_ball_mask(k,cc,rr+HIGH+np.sqrt(3)*H)
                ix=np.flatnonzero(mandatory|extended).astype(np.int32)
                self.clips[key]=ix,mandatory[ix]
            else:found+=1
            ix,must=self.clips[key]
            if len(ix):
                selected.append(j*17**3+ix.astype(np.int64))
                protected.append(must)
        flat=np.concatenate(selected) if selected else np.empty(0,np.int64)
        protected=np.concatenate(protected) if protected else np.empty(0,bool)
        bid,loc=divmod(flat,17**3)
        xyz=ev[bid]*B+_OFFSETS.reshape(-1,3)[loc]
        if query_points is not None:
            qnodes=np.floor(query_points/H).astype(np.int64)[:,None,:]+np.array(list(np.ndindex(2,2,2)))
            take=np.isin(_pack(xyz),np.unique(_pack(qnodes)))
            flat,xyz,protected=flat[take],xyz[take],protected[take]
        return (seed,si,sb,ev,ei,eb,flat,xyz.astype(np.int32),protected),dict(
            all_required=len(union),new_or_initial_bricks=len(missing),immutable_bricks_hit=len(union)-len(missing),
            cached_domain_blocks=found,geometry_domain_bricks=len(ev))

    def feet(self,raw,x,ids,d0):
        code=_pack(x[ids].astype(np.int64))
        if len(self.foot_keys):
            idx=np.minimum(np.searchsorted(self.foot_keys,code),len(self.foot_keys)-1)
            hit=self.foot_keys[idx]==code
        else:
            idx=np.zeros(len(code),int);hit=np.zeros(len(code),bool)
        feet=np.empty((len(ids),3),float)
        feet[hit]=self.foot_xyz[idx[hit]]
        valid=np.empty(len(ids),bool)
        valid[hit]=self.foot_valid[idx[hit]]
        missing=~hit
        if np.any(missing):
            p=x[ids[missing]]*H
            if raw.base_closest is not None:
                feet[missing]=raw.base_closest(p)
                valid[missing]=True
            elif hasattr(raw.base,'signed_distance_and_closest'):
                _,feet[missing],_=raw.base.signed_distance_and_closest(p)
                valid[missing]=True
            else:
                feet[missing]=p-d0[ids[missing],None]*raw._base_grad(p)
                valid[missing]=np.abs(raw.base_distance(feet[missing]))<1e-5
            new=np.concatenate((self.foot_keys,code[missing]))
            order=np.argsort(new)
            self.foot_keys=new[order]
            self.foot_xyz=np.vstack((self.foot_xyz,feet[missing]))[order]
            self.foot_valid=np.concatenate((self.foot_valid,valid[missing]))[order]
        cells=np.floor(feet/H).astype(np.int64)
        blockcode=_pack(cells//B)
        slots=np.minimum(np.searchsorted(raw._sorted,blockcode),len(raw._sorted)-1)
        present=raw._sorted[slots]==blockcode
        active=np.zeros(len(cells),bool)
        diff=raw.values!=raw.base_values
        flags=np.logical_or.reduce([diff[:,a:a+B,b:b+B,c:c+B] for a,b,c in np.ndindex(2,2,2)])
        local=cells[present]%B
        active[present]=flags[raw._order[slots[present]],local[:,0],local[:,1],local[:,2]]
        # An invalid estimated baseline foot never certifies a skip.
        return active|~valid,int(hit.sum())

"""Transient fVDB seed mesh distance with a per-query implicit-surface certificate."""
from pathlib import Path

import numpy as np




class MeshRedistance:
    def __init__(self, vertices, faces, zero_cells, h):
        import cupy as cp
        from fogas_field_carving.platform_distance import _bvh
        self.h=h
        self.zero=zero_cells
        self.guard_eps_mm=.00085
        self.faces=len(faces)
        if self.faces:
            tri=np.asarray(vertices,dtype=np.float64)[faces]/h
            order,tree,depth=_bvh(tri,8)
            if depth>=60:
                raise ValueError('seed mesh BVH depth exceeds traversal capacity')
            self.mesh_args=tuple(cp.asarray(np.ascontiguousarray(a)) for a in (tri[order],order,*tree.values()))
            root=Path(__file__).resolve().parents[1]
            self.dist=_cg.kernel('seed_mesh', 'seed_mesh_nearest')
        self.zero_args=tuple(cp.asarray(a) for a in (zero_cells.tree,zero_cells.cells,zero_cells.corners))
        self.check=_cg.kernel('mesh_distance_guard', 'validate_mesh')
        self.kept=self.corrected=self.upper_fail=self.lower_fail=0
        self.maximum_correction_mm=0.

    def distance(self, xyz, tolerance_mm):
        import cupy as cp
        if not self.faces:
            self.corrected+=len(xyz)
            return self.zero.distance(xyz,tolerance_mm=tolerance_mm)
        p=cp.asarray(np.ascontiguousarray(xyz/self.h,dtype=float))
        n=len(p)
        d=cp.empty(n,dtype=cp.float64)
        feet=cp.empty_like(p)
        blocks=((n+127)//128,)
        self.dist(blocks,(128,),(p,np.int32(n),*self.mesh_args,d,feet))
        tree,cells,corners=self.zero_args
        ok=cp.empty(n,dtype=cp.uint8)
        self.check(blocks,(128,),(p,feet,d,np.int32(n),tree,np.int32(self.zero.nleaf),
                                  cells,corners,np.float64(self.guard_eps_mm/self.h),ok))
        result=d.get()*self.h
        cert=ok.get()
        ambiguous=cert!=1
        self.lower_fail+=int(np.sum(cert==0))
        self.upper_fail+=int(np.sum(cert==2))
        self.kept+=n-int(ambiguous.sum())
        self.corrected+=int(ambiguous.sum())
        if np.any(ambiguous):
            exact=self.zero.distance(xyz[ambiguous],tolerance_mm=tolerance_mm)
            self.maximum_correction_mm=max(self.maximum_correction_mm,float(np.max(np.abs(exact-result[ambiguous]))))
            result[ambiguous]=exact
        return result

"""Clip exact source facets to the complement of edited grid cells (millimetres)."""
import numpy as np
from .field import _pack, H, _CORNERS


def source_mesh(field):
    owner=getattr(field.base,'__self__',None)
    if field.base_mesh is not None:return field.base_mesh
    for v,f in [('V','F'),('v','f')]:
        if hasattr(owner,v) and hasattr(owner,f):return getattr(owner,v),getattr(owner,f)
    return None


def complement(field, edited, triangles=None):
    """Partition intersecting triangles by grid planes; unaffected faces remain exact."""
    mesh=source_mesh(field)
    if mesh is None:return None
    v,f=mesh
    tri=np.ascontiguousarray(np.asarray(v,float)[np.asarray(f,int)] if triangles is None else triangles)
    if not len(edited):return tri
    # Only triangles close to the changed cells compete with the local zero set.
    lower=(edited.min(0)-1)*H;upper=(edited.max(0)+2)*H
    outside=np.any((tri.max(1)<lower)|(tri.min(1)>upper),axis=1)
    kept=[tri[outside]];tri=tri[~outside]
    if not len(tri):return kept[0]
    origin=np.minimum(edited.min(0),np.floor(tri.min(axis=(0,1))/H)).astype(int)-2
    size=int(np.max(np.maximum(edited.max(0),np.ceil(tri.max(axis=(0,1))/H))-origin))+3
    level=(size-1).bit_length()
    local=edited-origin
    for lev in range(level,-1,-1):
        if not len(tri):break
        side=1<<lev
        codes,counts=np.unique(_pack(local//side),return_counts=True)
        parent=np.floor((tri.mean(1)/H-origin)/side).astype(int)
        keys=_pack(parent)
        slot=np.minimum(np.searchsorted(codes,keys),len(codes)-1)
        hit=codes[slot]==keys
        kept.append(tri[~hit])
        if lev==0 and hit.any():
            # A D0 facet exactly on a cell face survives if that face has
            # zero interpolated displacement (its adjacent cell may be edited).
            from .field import tri as interpolate
            mid=tri[hit].mean(1)/H
            cell=np.floor(mid).astype(int)
            rows=np.array([field._rows[tuple(k)] for k in cell//16])
            loc=cell[:,None]%16+_CORNERS
            ix=(rows[:,None],*loc.transpose(2,0,1))
            delta=field.values[ix].astype(float)-field.base_values[ix]
            keep=interpolate(delta,mid-cell)>=-1.e-14
            kept.append(tri[hit][keep])
        tri=tri[hit];parent=parent[hit]
        if not lev or not len(tri):break
        cuts=(origin+parent*side+side//2)*H
        for axis in range(3):
            x=tri[:,:,axis]
            cross=(x.min(1)<cuts[:,axis]-1e-13)&(x.max(1)>cuts[:,axis]+1e-13)
            if not cross.any():continue
            chunk=tri[cross];plane=cuts[cross]
            positive=chunk[:,:,axis]>plane[:,axis,None]
            single=np.where(positive.sum(1)[:,None]==1,positive,~positive)
            i=single.argmax(1);idx=np.arange(len(i))
            a,b,c=chunk[idx,i],chunk[idx,(i+1)%3],chunk[idx,(i+2)%3]
            def intersect(b):
                t=(plane[:,axis]-a[:,axis])/(b[:,axis]-a[:,axis])
                return a+np.clip(t,0,1)[:,None]*(b-a)
            u,w=intersect(b),intersect(c)
            tri=np.concatenate([tri[~cross],np.stack((a,u,w),1),np.stack((u,b,c),1),np.stack((u,c,w),1)])
            cuts=np.concatenate([cuts[~cross],plane,plane,plane])
    result=np.concatenate(kept)
    area=np.linalg.norm(np.cross(result[:,1]-result[:,0],result[:,2]-result[:,0]),axis=1)
    return np.ascontiguousarray(result[area>1e-20])


class OriginalFacets:
    def __init__(self,triangles):
        from fogas_field_carving.platform_distance import _bvh

        from pathlib import Path
        import cupy as cp
        order,tree,depth=_bvh(triangles,8)
        if depth>=60:raise ValueError('original-facet BVH exceeds stack')
        self.args=tuple(cp.asarray(np.ascontiguousarray(a)) for a in (triangles[order],order,*tree.values()))
        self.kernel=_cg.kernel('seed_mesh', 'seed_mesh_nearest')
    def query(self,p):
        import cupy as cp
        pts=cp.asarray(p,order='C',dtype=float);n=len(p);d=cp.empty(n);q=cp.empty_like(pts)
        if n:self.kernel(((n+127)//128,),(128,),(pts,np.int32(n),*self.args,d,q))
        return d.get(),q.get()


def edited_cells(field, threshold=1.e-6):
    cells=[]
    for k,v,b in zip(field.keys,field.values,field.base_values):
        edit=(b.astype(float)-v)>threshold
        mask=np.logical_or.reduce([edit[x:x+16,y:y+16,z:z+16] for x,y,z in _CORNERS])
        cells.append(np.argwhere(mask)+16*k)
    return np.concatenate(cells) if cells else np.empty((0,3),int)


def dominated(points,abs_d,centers,radii,h):
    # Union of the compact supports. A strict gap automatically implies alpha=0.
    # First apply the one-cell safety moat. For its undecided shell, the
    # declared supports are actual balls, so their exact point-to-union
    # distance supplies the stronger disjoint-sphere certificate.
    if len(points)>4096:
        import cupy as cp
        fn=_cg.kernel('disjoint', 'disjoint')
        out=cp.empty(len(points),cp.uint8)
        vals=[cp.asarray(v,dtype=cp.float64,order='C') for v in (points,abs_d,centers,radii)]
        fn(((len(points)+127)//128,),(128,),(vals[0],vals[1],np.int32(len(points)),vals[2],vals[3],np.int32(len(centers)),out))
        return out.get().astype(bool)
    gap=np.full(len(points),np.inf)
    for c,r in zip(centers,radii):
        gap=np.minimum(gap,np.linalg.norm(points-c,axis=1)-r)
    padding=2.e-7*np.maximum(1.,abs_d)
    strict=abs_d+padding < gap-h
    return strict | ((gap>0.) & (abs_d+padding<gap))

"""Local fVDB topology with compact, certified trilinear-distance updates (mm)."""
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter

import numpy as np

from .worker import receive, send

from .field import H, _controls, ZeroCells


import sys
_WORKER = sys.executable


class FastFieldContext:
    def __init__(self,workdir, *, backend='fvdb', python=None):
        if backend!='fvdb':
            raise ValueError('fast topology requires the fVDB worker')
        self.workdir=Path(workdir).resolve()
        self.workdir.mkdir(parents=True,exist_ok=True)
        self._saved=None
        start=perf_counter()
        current,child=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        self._sock=current
        self._err=(self.workdir/'fvdb-worker.log').open('a')
        env=os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE']='1'
        env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
        cache=Path(env.get('FOGAS_FVDB_CACHE_DIR',str(self.workdir/'cache'))).resolve()
        (cache/'cuda').mkdir(parents=True,exist_ok=True)
        (cache/'torch').mkdir(exist_ok=True)
        env['XDG_CACHE_HOME']=str(cache)
        env['TORCH_EXTENSIONS_DIR']=str(cache/'torch')
        env['CUDA_CACHE_PATH']=str(cache/'cuda')
        self._proc=subprocess.Popen([python or _WORKER,'-u','-m',
                                      'fogas_trilinear_finish_clean.worker',str(child.fileno())],
                                     env=env,cwd=Path(__file__).resolve().parents[1],pass_fds=(child.fileno(),),stderr=self._err)
        child.close()
        try:
            self.info,_=receive(current)
        except Exception:
            self.close()
            raise
        self.info['cold_worker_s']=perf_counter()-start

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def reset_case(self):
        """Discard per-model geometry while retaining the device subprocess."""
        self._round=None
        self._saved=None
        self._base_owner=None
        self._base_id=None
        self._geometry_cache=None
        self._facets_owner=None
        self._facet_index=None

    def close(self):
        if getattr(self,'_sock',None) is not None:
            try:
                send(self._sock,dict(op='close'),{})
            except OSError:
                pass
            self._sock.close()
            self._sock=None
            try:
                self._proc.wait(timeout=4.)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                self._proc.wait()
            self._err.close()

    def request(self,op,arrays,params=None):
        t=perf_counter()
        send(self._sock,dict(op=op,params=params or {}),arrays)
        meta,out=receive(self._sock)
        if not meta['ok']:
            raise RuntimeError(meta['error'])
        info=meta['details']
        info.update(ipc_roundtrip_s=perf_counter()-t,
                    memfd_sent_bytes=sum(np.asarray(a).nbytes for a in arrays.values()),
                    memfd_received_bytes=sum(a.nbytes for a in out.values()))
        return out,info

    def incremental(self,field,controls):

        start=perf_counter()
        c,r=controls.centers,controls.outer
        signature=state(controls)
        prior=getattr(self,'_round',None)
        raw=field.snapshot()
        if prior is None:
            report=self.reinitialize(field,c,r)
            report.update(full_rebuild=True,reused_native_nodes=0,dirty_eval_bricks=len(field.keys))
        else:
            old_signature,old_raw,old_field=prior
            halo=2*field.radius+4*H
            dirty=dirty_blocks(old_signature,signature,halo)
            # PSOR and overlap weighting can modify a neighbouring cluster even
            # if its own control is unchanged. Check raw coefficients as well.
            expected=set(map(tuple,dirty));unexpected=[]
            for key in old_raw._rows.keys()|raw._rows.keys():
                if key in expected:continue
                i,j=old_raw._rows.get(key),raw._rows.get(key)
                va=old_raw.values[i]-old_raw.base_values[i] if i is not None else 0.
                vb=raw.values[j]-raw.base_values[j] if j is not None else 0.
                if np.any(va!=vb):unexpected.append(key)
            if unexpected:
                extra=blocks_for_spheres((np.asarray(unexpected)+.5)*16*H,
                            np.full(len(unexpected),halo+8*H*np.sqrt(3)))
                dirty=np.unique(np.concatenate((dirty,extra)),axis=0)
            field.changed_bricks=dirty
            if len(dirty):
                local=field.snapshot()
                report=self.reinitialize(local,c,r,selection=dirty)
                reused=merge(field,old_field,local,dirty)
                field.local_boundary=getattr(local,"local_boundary",None)
            else:
                field.keys,field.base_values,field.values=old_field.keys,old_field.base_values,old_field.values
                field._refresh()
                field.native_ijk,field.native_distances=old_field.native_ijk,old_field.native_distances
                reused=len(field.native_ijk);report=dict(redistanced_nodes=0,timings_s={})
            report.update(full_rebuild=False,reused_native_nodes=reused,dirty_eval_bricks=len(dirty),
                          unexpected_raw_dirty_bricks=len(unexpected))
        if prior is not None:
            field.dirty_surface,field.dirty_zero,field.retreat_zero,field.dirty_material=changed_interfaces(old_field,field,dirty)
        self._round=signature,raw,field.snapshot()
        report.update(wall_s=perf_counter()-start,active_nodes=len(field.native_ijk))
        return report

    def reinitialize(self,field,centers,radii, *, tolerance_mm=.00035,halo_source=None,selection=None,query_points=None):
        del halo_source  # Reuse immutable D0 samples through the resident context.
        t=perf_counter()
        log=getattr(self,'detail',lambda *args,**kw:None)
        c,r=_controls(centers,radii)

        field.legacy_hard=False
        raw=field.snapshot()
        exact_source=source_mesh(raw) is not None
        if np.any(raw.values>raw.base_values):
            raise ValueError("one-sided addition required")
        if not np.any(raw.values!=raw.base_values):
            field.native_ijk=np.empty((0,3),np.int32)
            field.native_distances=np.empty(0,np.float32)
            return dict(redistanced_nodes=0,halo_mm=2*field.radius+4*H,wall_s=perf_counter()-t)
        base_id=(id(getattr(field.base,'__self__',field.base)),getattr(field.base,'__func__',None))
        key=(base_id, c.tobytes(),r.tobytes(),raw.keys.tobytes(),None if selection is None else selection.tobytes())
        stamp={}
        halo=2*field.radius+4*H
        if query_points is not None or self._saved is None or self._saved[0]!=key:
            owner=getattr(field.base,'__self__',field.base)
            if getattr(self,'_base_owner',None) is not owner or self._base_id!=base_id:
                self._base_owner=owner
                self._base_id=base_id
                self._geometry_cache=ImmutableD0Cache()
            layout,geometry_stats=self._geometry_cache.geometry(raw,c,r,field.radius,halo,selection,query_points)
            if query_points is None:self._saved=key,layout
        else:
            geometry_stats={'same_layout':True}
            layout=self._saved[1]
        seed,src_seed,base_seed,eval_keys,src_eval,eb,flat,all_ijk,protected_input=layout
        if not len(flat):
            field.keys=np.empty((0,3),int);field.values=field.base_values=np.empty((0,17,17,17),np.float32)
            field._refresh();field.native_ijk=np.empty((0,3),np.int32);field.native_distances=np.empty(0,np.float32)
            return dict(wall_s=perf_counter()-t,redistanced_nodes=0,active_nodes=0)

        sr=base_seed.copy()
        sr[src_seed>=0]=raw.values[src_seed[src_seed>=0]]
        stamp['baseline_and_geometry_clip_s']=perf_counter()-t
        log('distance_layout',seconds=stamp['baseline_and_geometry_clip_s'],evaluation_blocks=len(eval_keys),seed_blocks=len(seed))
        pack,topology=self.request('topology',dict(seed_keys=seed.astype(np.int32),seed_bricks=sr,
                                   seed_baseline=base_seed,eval_ijk=all_ijk),params=dict(exact_baseline=exact_source))
        x=pack['eval_ijk']
        inv=pack['eval_inverse']
        d0=np.empty(len(x),np.float32)
        d0[inv]=eb.ravel()[flat]
        signed=d0.copy()
        blocks,loc=divmod(flat,17**3)
        iraw=src_eval[blocks]
        found=iraw>=0
        signed[inv[found]]=raw.values.reshape(-1,17**3)[iraw[found],loc[found]]
        out=d0.copy()
        def local_original():

            mesh=source_mesh(raw)
            owner=getattr(raw.base,'__self__',raw.base)
            if getattr(self,'_facets_owner',None) is not owner:
                self._facet_index=FacetIndex(mesh);self._facets_owner=owner
            ts=perf_counter()
            crop=self._facet_index.query(eval_keys,halo if query_points is None else 1.5)
            topology.update(original_faces_total=len(mesh[1]),local_input_facets=len(crop))
            stamp['original_crop_s']=perf_counter()-ts;ts=perf_counter()
            triangles=complement(raw,edited_cells(raw),triangles=crop)
            stamp['original_complement_s']=perf_counter()-ts;ts=perf_counter()
            original=OriginalFacets(triangles) if len(triangles) else None
            stamp['original_bvh_s']=perf_counter()-ts
            topology['exact_original_facets']=len(triangles)
            log('original_mesh_local_bvh',input_facets=len(crop),global_facets=len(mesh[1]),clipped_facets=len(triangles),timings=dict(stamp))
            return original
        stage=perf_counter()
        tol=tolerance_mm
        count=0
        changed=pack['changed_ijk']
        if len(changed):
            xyz=x.astype(float)*H
            may=near_cells(x,changed,(np.abs(d0)+H*np.sqrt(3)/2+2e-6).astype(float))
            may |= (signed<0)!=(d0<0)
            possible=np.flatnonzero(may)
            locked=dominated(xyz[possible],np.abs(d0[possible]),c,r,H)
            may[possible[locked]]=False
            topology['sphere_dominated_nodes']=int(locked.sum())
            orig=np.flatnonzero((d0<=0)&may)
            active,foot_hits=self._geometry_cache.feet(raw,x,orig,d0)
            may[orig[~active]]=False
            geometry_stats.update(foot_checks=len(orig),cached_feet=foot_hits)
            ids=np.flatnonzero(may)
            stamp['foot_filter_s']=perf_counter()-stage
            log('distance_foot_screen',seconds=stamp['foot_filter_s'],pending_nodes=len(ids))
            stage=perf_counter()
            if len(ids) and len(pack['zero_ijk']):
                original=None
                if exact_source:
                    original=local_original()
                z=ZeroCells(pack['zero_ijk'],pack['corners'],backend=field.backend)
                field.local_boundary=(z,original)
                hybrid=MeshRedistance(pack['seed_vertices'],pack['seed_faces'],z,H)
                for j in range(0,len(ids),65536):
                    sel=ids[j:j+65536]
                    unsigned=hybrid.distance(xyz[sel],tolerance_mm=tol)
                    if original is not None:
                        unsigned=np.minimum(unsigned,original.query(xyz[sel])[0])
                    out[sel]=np.minimum(np.where(signed[sel]<0,-unsigned,unsigned),d0[sel])
                cutoff=(np.abs(out[ids]-LOW)<=.0013)|(np.abs(out[ids]-HIGH)<=.0013)
                sel=ids[cutoff]
                if len(sel):
                    u=z.distance(xyz[sel],tolerance_mm=tol)
                    if original is not None:u=np.minimum(u,original.query(xyz[sel])[0])
                    out[sel]=np.minimum(np.where(signed[sel]<0,-u,u),d0[sel])
                topology['cutoff_refinements']=len(sel)
                count=len(ids)
                topology.update(transient_mesh_faces=hybrid.faces,
                                native_mesh_distances_certified=hybrid.kept,
                                implicit_corrections=hybrid.corrected,uncertified_lower=hybrid.lower_fail,
                                uncertified_upper=hybrid.upper_fail,certificate_um=hybrid.guard_eps_mm*1000,
                                largest_mesh_correction_um=hybrid.maximum_correction_mm*1000)
            elif len(ids):
                original=local_original() if exact_source else None
                if original is None:
                    raise RuntimeError('no certified remaining boundary after enclosing a D0 component')
                dist,_=original.query(xyz[ids])
                out[ids]=np.minimum(np.where(signed[ids]<0,-dist,dist),d0[ids])
                count=len(ids)
            stamp['zero_cell_search_s']=perf_counter()-stage
        stage=perf_counter()
        mandatory=np.zeros(len(x),bool)
        mandatory[inv]=protected_input
        retained=mandatory|((out>=LOW)&(out<=HIGH))
        native=x[retained]
        values=out[retained]
        out[~retained]=d0[~retained]
        # The authoritative nodes below are sparse. Brick faces and immutable
        # baseline corner samples are a compatibility cache for v1 verifiers.
        field.keys=eval_keys
        field.base_values=eb
        field._refresh()
        override=eb.copy()
        override.ravel()[flat]=out[inv]
        field.set_values(override)
        field.complete_incident_cells()
        field.native_ijk=native
        field.native_distances=values
        stamp['scatter_native_nodes_s']=perf_counter()-stage
        return dict(static_cache=geometry_stats,wall_s=perf_counter()-t,timings_s=stamp,topology=topology,
                    seed_bricks=len(seed),seed_zero_cells=len(pack['zero_ijk']),halo_mm=halo,
                    compatibility_bricks=len(eval_keys),domain_candidate_nodes=len(x),
                    band_classification_rejected=int(np.sum(~retained)),active_nodes=len(native),
                    redistanced_nodes=count,protected_nodes=int(mandatory.sum()),unclipped_radius_mm=field.radius+2*np.sqrt(3)*H,
                    outer_evaluation_radius_mm=2*field.radius+4*H,band_mm=[LOW,HIGH],outside_rule='immutable D0',
                    search_tolerance_um=tol*1000)
