"""Axis-first fixed 0.05 mm stopped-centre textures and conservative disk raster."""
import cg_native as _cg
from pathlib import Path
import numpy as np

from experiments.manufacturing_defaults import load_defaults

H=.05
HOLDER_MARGIN_LIMIT_MM=.08


def holder_allowance(audit):
    """Axial construction allowance, not a continuous Hausdorff certificate."""
    after=audit.get('after',{})
    if 'max_exterior_mm' in after:
        positive=float(after['max_exterior_mm'])
        if not np.isfinite(positive) or positive<0.:
            raise ValueError('invalid signed positive C0 proxy residual')
        source='sampled positive C0 field residual at the supplied proxy'
    elif audit.get('certified_uniform_error_mm')==0.:
        positive=0.
        source='analytically exact input surface'
    else:
        raise ValueError('missing measured positive C0 proxy residual')
    margin=H/np.sqrt(2.)+positive
    if margin>=HOLDER_MARGIN_LIMIT_MM:
        raise ValueError(f'holder construction margin {margin:.9g} mm exceeds strict limit <0.08 mm')
    return margin,positive,source


class FastStopTextures:
    def __init__(self,case,centers,*,radius,progress):
        import cupy as cp
        from fogas_field_carving.stop_heights import _ProjectedBVH, axis_frame
        from fogas_field_carving import stop_heights
        self.cp=cp; self.case=case; self.progress=progress
        audit=case.diagnostics.get('proxy_audit',{})
        self.margin,positive,margin_source=holder_allowance(audit)
        self.stock=_ProjectedBVH(case.V,case.F)
        self.proxy_surface=self._surface(case.CV,case.CF)
        self.dextent=np.maximum(np.abs(case.V.min(0)),np.abs(case.V.max(0)))
        settings=load_defaults();self.holder_radius=settings['holder_outer_radius_mm'];self.length=settings['tool_length_mm']
        self.frames=np.asarray([axis_frame(u) for u in case.axes]);self.frame_gpu=cp.asarray(self.frames)
        self.count=0;self.holder_events=[];self.max_events=[]
        self.module=_cg.module('fast_stops')
        self.k={n:self.module.get_function(n) for n in ('mark_support','project_vertices','raster_parallel','pyramid_reduce','fast_holder','fast_ball_and_floor','active_max','corner_extent','mark_corners')}
        self.stats={
            'holder_solver':'C0 proxy depth maximum over the physical holder disk',
            'pitch_mm':H,'half_pixel_diagonal_mm':H/np.sqrt(2.),'holder_radius_mm':self.holder_radius,
            'holder_construction_margin_mm':self.margin,'holder_strict_margin_limit_mm':HOLDER_MARGIN_LIMIT_MM,
            'holder_margin_source':margin_source,'proxy_sampled_positive_residual_mm':positive,
            'proxy_sampled_inward_residual_mm':audit.get('after',{}).get('max_underestimate_mm'),
            'proxy_uniform_bound_mm':audit.get('certified_uniform_error_mm'),
            'continuous_no_underestimate_certified':audit.get('certified_uniform_error_mm')==0.,
            'uses_rigid_d0_bound':False,'holder_stop_method':'C0 disk Z maximum minus tool length plus measured axial allowance once',
        }
        self._setup(np.asarray(centers).reshape(-1,3),float(radius))

    def _surface(self,v,f):
        cp=self.cp
        tri=np.asarray(v)[f]
        diam=np.maximum.reduce([np.linalg.norm(tri[:,i]-tri[:,(i+1)%3],axis=1) for i in range(3)])
        groups=np.select((diam<.16,diam<.5,diam<2.),(1,8,32),default=1024)
        faces=[(int(a),cp.asarray(np.ascontiguousarray(f[groups==a],dtype=np.int32))) for a in np.unique(groups)]
        verts=cp.asarray(np.ascontiguousarray(v,dtype=np.float64))
        return verts,cp.empty_like(verts),faces,(v.min(0)+v.max(0))*.5,(v.max(0)-v.min(0))*.5

    def _launch(self,name,count,args):
        if count:self.k[name](((count+127)//128,),(128,),args)

    def _setup(self,centers,radius):
        cp=self.cp;self.centers=centers.copy();self.radius=radius
        specs=[]; origins=[];total=0
        side=int(np.ceil(2*radius/H))+5
        for frame in self.frames:
            uv=centers @ frame[:2].T if len(centers) else np.zeros((1,2))
            lo=np.floor((uv-radius)/H).astype(np.int32)-2
            a=lo.min(0);b=lo.max(0)+side;nx,ny=b-a
            specs.append((*a,nx,ny,total));total+=int(nx)*int(ny);origins.append(lo)
        if total>=2**31:raise ValueError('active projected stop textures exceed 32-bit indexing')
        self.specs=np.asarray(specs,dtype=np.int32);self.gspec=cp.asarray(self.specs)
        self.ball,self.holder,self.fused=[cp.full(total,cp.nan,cp.float32) for _ in range(3)]
        self.stats['compact_texture_pixels']=total
        self.covered_pixels=0
        for a,(s,rects) in enumerate(zip(self.specs,origins)):
            ox,oy,nx,ny,start=map(int,s);n=nx*ny
            used=cp.zeros(n,cp.uint8)
            self._launch('mark_support',rects.shape[0]*side*side,(used,np.int32(nx),np.int32(ny),np.int32(ox),np.int32(oy),cp.asarray(rects),np.int32(side),np.int32(len(rects))))
            self._fill(a,s,used)
            self.covered_pixels+=int(cp.count_nonzero(used).get())
            if self.progress and ((a+1)%32==0 or a+1==len(self.frames)):
                self.progress('fixed_platform_stops',axes_done=a+1,computed_columns=self.covered_pixels)
        self.count=self.covered_pixels
        self.stats['computed_columns']=self.count
        self.stats['holder_gpu_seconds']=sum(cp.cuda.get_elapsed_time(a,b)*.001 for a,b in self.holder_events)

    def _pyramid(self,surface,frame,fg):
        cp=self.cp
        v,projected,groups,mid,half=surface
        self._launch('project_vertices',len(v),(v,np.int32(len(v)),fg,projected))
        center=frame[:2] @ mid;extent=np.abs(frame[:2]) @ half
        low=np.floor((center-extent)/H).astype(int)-1;high=np.ceil((center+extent)/H).astype(int)+1
        levels=int((high-low).max()-1).bit_length();width=1<<levels
        if levels>13:raise ValueError('holder Z-map exceeds supported pyramid size')
        b=(width*width-1)//3;tree=cp.empty(b+width*width,cp.float64);tree[b:].fill(-cp.inf)
        rx,ry=map(np.float64,low*H)
        for lanes,faces in groups:
            self._launch('raster_parallel',lanes*len(faces),(projected,faces,np.int32(len(faces)),np.int32(lanes),np.int32(width),rx,ry,np.float64(H),tree[b:]))
        for i in range(1,levels+1):
            k=width>>i;self._launch('pyramid_reduce',k*k,(tree,np.int32((k*k-1)//3),np.int32((4*k*k-1)//3),np.int32(k)))
        return tree,np.int32(width),np.int32(levels),rx,ry,np.float64(H)

    def _fill(self,a,s,used):
        cp=self.cp;frame=self.frames[a];fg=self.frame_gpu[a];ox,oy,nx,ny,start=map(int,s);n=nx*ny
        tic,toc=cp.cuda.Event(),cp.cuda.Event();tic.record()
        pyramid=self._pyramid(self.proxy_surface,frame,fg)
        loc=np.s_[start:start+n]
        common=(used,np.int32(n),np.int32(nx),np.int32(ox),np.int32(oy))
        self._launch('fast_holder',n,(*common,*pyramid,np.float64(self.holder_radius),np.float64(self.length),np.float64(self.margin),self.holder[loc]))
        toc.record();self.holder_events.append((tic,toc))
        self.stock.orient(self.module,fg);stock=self.stock
        self._launch('fast_ball_and_floor',n,(*common,stock.projected,stock.faces,stock.nodes,stock.bounds,
                     np.float64(stock.roundoff),fg,np.float64(self.case.z_m),np.float64(self.dextent@np.abs(frame[2])+4),
                     self.holder[loc],self.ball[loc],self.fused[loc]))

    def _resize(self,rectangles):
        cp=self.cp
        old=self.specs.copy();new=old.copy();total=0
        for a,row in enumerate(old):
            ox,oy,nx,ny,_=map(int,row);x1,y1=ox+nx,oy+ny
            for x,y,w,h in rectangles.get(a,()):
                ox,oy=min(ox,x),min(oy,y);x1,y1=max(x1,x+w),max(y1,y+h)
            new[a]=(ox,oy,x1-ox,y1-oy,total);total+=(x1-ox)*(y1-oy)
        if total>=2**31:raise ValueError('expanded stop atlas exceeds 32-bit address space')
        if not np.array_equal(old,new):
            arrays=[]
            for src in (self.ball,self.holder,self.fused):
                dst=cp.full(total,cp.nan,cp.float32)
                for before,after in zip(old,new):
                    x,y,w,h,j=map(int,before);u,v,n,m,k=map(int,after)
                    dst[k:k+n*m].reshape(m,n)[y-v:y-v+h,x-u:x-u+w]=src[j:j+w*h].reshape(h,w)
                arrays.append(dst)
            self.ball,self.holder,self.fused=arrays;self.specs=new;self.gspec=cp.asarray(new)
    def ensure(self,rectangles):
        cp=self.cp
        self._resize(rectangles)
        for a,rects in rectangles.items():
            x,y,w,h,start=map(int,self.specs[a]);block=self.fused[start:start+w*h].reshape(h,w)
            used=cp.zeros((h,w),dtype=cp.uint8)
            for u,v,n,m in rects:
                sl=np.s_[v-y:v-y+m,u-x:u-x+n];used[sl]=cp.isnan(block[sl])
            count=int(cp.count_nonzero(used).get())
            if count:
                self._fill(a,self.specs[a],used.ravel());self.count+=count
        self.stats['computed_columns']=self.count
        self.stats['compact_texture_pixels']=len(self.fused)

    def ensure_points(self,points,axes):
        cp=self.cp
        p=cp.asarray(np.ascontiguousarray(points,dtype=np.float64));n=len(p)
        if not n or not len(axes):return
        # Find exact projected extents. The dense backing atlas may span two
        # islands, but entries between them remain NaN and never acquire stops.
        ext=cp.asarray(np.tile([2**30,2**30,-2**30,-2**30],(len(axes),1)),dtype=cp.int32)
        for j,a in enumerate(axes):
            self.k['corner_extent']((min(256,(n+127)//128),),(128,),(p,np.int32(n),self.frame_gpu[a],ext[j]))
        regions={}
        for a,(x,y,u,v) in zip(axes,ext.get()):regions[a]=[(int(x)-1,int(y)-1,int(u-x)+2,int(v-y)+2)]
        self._resize(regions)
        for a in axes:
            _,_,w,h,_=map(int,self.specs[a]);used=cp.zeros(w*h,cp.uint8)
            self._launch('mark_corners',n,(p,np.int32(n),self.frame_gpu[a],self.gspec[a],self.fused,used))
            count=int(cp.count_nonzero(used).get())
            if count:
                self._fill(a,self.specs[a],used);self.count+=count
        self.stats['computed_columns']=self.count
        self.stats['compact_texture_pixels']=len(self.fused)

    def rectangles(self,axis,specs):
        cp=self.cp;ox,oy,nx,ny,start=map(int,self.specs[axis]);rows=[]
        sl=np.s_[start:start+nx*ny];b=self.ball[sl].reshape(ny,nx);h=self.holder[sl].reshape(ny,nx)
        for x,y,w,v in specs:
            dx,dy=x-ox,y-oy
            if dx<0 or dy<0 or dx+w>nx or dy+v>ny:raise IndexError('fixed stop texture extent')
            part=np.s_[dy:dy+v,dx:dx+w]
            arr=cp.stack((b[part],h[part]),axis=-1).get().astype(float)
            if np.isnan(arr).any():raise ValueError('outside populated fixed stop texture')
            rows.append(arr)
        return rows

    def score(self,points):
        cp=self.cp;pts=cp.asarray(np.ascontiguousarray(points,dtype=np.float64));n=len(pts)
        best=cp.empty(n,cp.float64);axis=cp.empty(n,cp.int32);missing=cp.zeros(len(self.frames),cp.int32)
        tic,toc=cp.cuda.Event(),cp.cuda.Event();tic.record()
        self._launch('active_max',n,(pts,np.int32(n),self.frame_gpu,self.gspec,self.fused,np.int32(len(self.frames)),best,axis,missing))
        toc.record();ret=best.get(),axis.get(),np.flatnonzero(missing.get());self.max_events.append((tic,toc))
        self.stats['fused_gpu_seconds']=self.stats.get('fused_gpu_seconds',0.)+cp.cuda.get_elapsed_time(tic,toc)*.001
        return ret

"""One immutable set of D0 ray and C0 holder stops, all coordinates in mm.

The D-space reference is the re-distanced world-lattice centre-accessibility
level set. Between measured columns the stop height uses bilinear interpolation.
The original fixed cutter witnesses independently use the actual discrete
half-rays (radius R capsules) and retain their column and withdrawal axis.
"""
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from experiments.manufacturing_defaults import load_defaults

from .field import ZeroCells

H = .05
CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=int)


def _grid(low, high):
    return np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(low, high)), indexing='ij'), axis=-1)


def _rect(frame, lo, hi, pad):
    center = frame[:2] @ ((lo + hi) / 2)
    width = np.abs(frame[:2]) @ ((hi - lo) / 2) + pad
    low = np.floor((center - width) / H).astype(int) - 1
    high = np.ceil((center + width) / H).astype(int) + 1
    return (*low, *(high - low + 1))


class FixedCarvingReference:
    def __init__(self, case, control_centers, *, progress=None):

        self.case,self.progress=case,progress
        self.centers=np.asarray(control_centers,dtype=float).reshape(-1,3)
        self.radius=load_defaults()['radius_mm']
        self.cache=FastStopTextures(case,self.centers,radius=.20+2*self.radius+4*H,progress=progress)
        self.stops=self.cache
        self.generators={};self.bricks={};self.zero_tree=None;self.zero_dirty=False
        self.last_axes=np.empty(0,np.int32);self.last_points=np.empty((0,3))
        # The stops, D0 and grid alignment belong to this reference instance.
        # Raw zero cells above are construction evidence; these separate blocks
        # cache the solved signed Euclidean distance and its generating axis.
        self.psi_blocks={}
        self.psi_off_grid={}
        self.stats=self.cache.stats
        self.stats.update(dv_mm=H,axes=len(case.axes),outer_holder_updates=0,reference_redistance_tolerance_mm=.00035,
                          reference_representation='Euclidean distance to trilinear centre-accessibility zero set',
                          signed_distance_output_queries=0,source_node_queries=0)

    def _report(self,name,**detail):
        if self.progress:self.progress(name,computed_columns=self.cache.count,**detail)

    def _scores(self,p):
        p=np.asarray(p,dtype=np.float64).reshape(-1,3)
        best,axis,missing=self.cache.score(p)
        if len(missing):
            # Extension evaluates previously absent columns on the immutable C0
            # once. Existing paired stops and their deterministic ties survive.
            self.cache.ensure_points(p,missing)
            best,axis,missing=self.cache.score(p)
            if len(missing):raise RuntimeError('incomplete fixed stop texture')
        return best,axis

    def generating_axis(self,p):
        points=np.asarray(p,dtype=float).reshape(-1,3)
        if np.array_equal(points,self.last_points):return self.last_axes.copy()
        return self._scores(points)[1]

    def _acquire_zero_cells(self,keys):
        # These are source cells of the implicit zero set. Euclidean psi_K is
        # evaluated only at requested active nodes, never over the closing halo.
        # A cell completely inside D0 cannot contain a reference zero. Use the
        # 1-Lipschitz D0 certificate before evaluating the expensive axial max.
        offsets=_grid(np.zeros(3,int),np.full(3,8,int))
        new=[k for k in sorted(keys) if k not in self.bricks]
        # Collect all source candidates before the projected stop query. Each
        # affected orientation is rebuilt at most once for this acquisition,
        # however many independent lattice islands or host chunks it contains.
        pending=[];queries=[]
        for start in range(0,len(new),128):
            current=new[start:start+128]
            lo=np.asarray(current,dtype=int)*8
            dc=self.case.base((lo+4)*H)
            possible=dc>=-4*np.sqrt(3.)*H-1.e-8
            for j in np.flatnonzero(~possible):self.bricks[current[j]]=(None,None,None)
            picked=np.flatnonzero(possible)
            if not len(picked):continue
            p=((lo[picked,None,None,None,:]+offsets).reshape(-1,3)*H)
            base=self.case.base(p)
            use=base>=-np.sqrt(3.)*H-1.e-7
            queries.append(p[use]);pending.append((lo,current,picked,base,use))
        if queries:
            query=np.concatenate(queries);del queries
            score=self._scores(query)[0] if len(query) else np.empty(0)
            self.stats['source_node_queries']+=len(query)
        offset=0
        for lo,current,picked,base,use in pending:
            end=offset+int(use.sum());base[use]=np.minimum(score[offset:end],base[use]);offset=end
            nodal=base.reshape((-1,9,9,9))
            values=np.stack([nodal[:,c[0]:c[0]+8,c[1]:c[1]+8,c[2]:c[2]+8] for c in CORNERS],axis=-1)
            zeros=(values.min(axis=-1)<=0.) & (values.max(axis=-1)>=0.)
            for j,k in enumerate(picked):
                mask=zeros[j];cells=np.argwhere(mask)+lo[k]
                self.bricks[current[k]]=(nodal[j].copy(),cells,values[j][mask])
                if len(cells):self.zero_dirty=True
        if self.zero_dirty:
            parts=[(c,w) for _,c,w in self.bricks.values() if c is not None and len(c)]
            self.zero_tree=ZeroCells(np.concatenate([x[0] for x in parts]),np.concatenate([x[1] for x in parts]))
            self.zero_dirty=False

    def psi_k(self,points,*,base_values=None):
        return self.active_reference(points,base_values=base_values,return_axis=False)

    def active_reference(self,points,*,base_values=None,return_axis=True):
        pts=np.asarray(points,dtype=float).reshape(-1,3)
        if not len(pts):
            return (np.empty(0),np.empty(0,np.int32)) if return_axis else np.empty(0)
        if not np.isfinite(pts).all():raise ValueError('nonfinite reference coordinates')
        started=perf_counter()
        base=None if base_values is None else np.asarray(base_values,dtype=float)
        if base is not None and base.shape!=(len(pts),):raise ValueError('one baseline value per reference node required')
        lattice=np.rint(pts/H).astype(np.int64)
        aligned=np.all(lattice*H==pts,axis=1)
        grid_rows=np.flatnonzero(aligned)
        off_grid=np.flatnonzero(~aligned)
        values=np.empty(len(pts),dtype=np.float64)
        axes=np.full(len(pts),-1,np.int32)
        records=[]
        if len(grid_rows):
            ijk=lattice[grid_rows]
            keys,inverse=np.unique(ijk//8,axis=0,return_inverse=True)
            order=np.argsort(inverse,kind='stable')
            bounds=np.r_[0,np.cumsum(np.bincount(inverse))]
            slots=(ijk%8) @ np.array([64,8,1])
            for j,tile in enumerate(keys):
                group=order[bounds[j]:bounds[j+1]]
                rows=grid_rows[group];idx=slots[group];key=tuple(tile)
                block=self.psi_blocks.get(key)
                if block is not None:
                    values[rows],axes[rows]=block[0][idx],block[1][idx]
                records.append((key,rows,idx))
        for row in off_grid:
            cached=self.psi_off_grid.get(tuple(pts[row]))
            if cached is not None:values[row],axes[row]=cached
        missing=axes<0
        count=int(missing.sum());old_blocks=len(self.psi_blocks)
        if count:
            fresh,winners=self._solve_reference(pts[missing])
            # The restored platform is an operand of the authoritative D_K.
            # Cache its true clamp once, independently of solver buffer precision.
            fresh=np.minimum(fresh,self.case.base(pts[missing]))
            if not np.isfinite(fresh).all() or np.any(winners<0):
                raise RuntimeError('cannot cache an incomplete reference result')
            values[missing],axes[missing]=fresh,winners
            # Publish after the entire query succeeded. Values at existing
            # world lattice sites survive every control/feather expansion.
            for key,rows,idx in records:
                take=missing[rows]
                if not take.any():continue
                if key not in self.psi_blocks:
                    self.psi_blocks[key]=(np.empty(512,dtype=np.float64),np.full(512,-1,np.int32))
                v,u=self.psi_blocks[key]
                v[idx[take]],u[idx[take]]=values[rows[take]],axes[rows[take]]
            for row in off_grid[missing[off_grid]]:
                self.psi_off_grid[tuple(pts[row])]=(values[row],axes[row])
        # A caller may also require strict nesting in its FP32 copy of D0.
        result=values if base is None else np.minimum(values,base)
        self.last_points=pts.copy();self.last_axes=axes.copy()
        detail=dict(requested_nodes=len(pts),new_nodes=count,reused_nodes=len(pts)-count,
                    new_lattice_blocks=len(self.psi_blocks)-old_blocks,resident_lattice_blocks=len(self.psi_blocks),
                    exact_off_grid_points=len(self.psi_off_grid),requested_lattice_nodes=len(grid_rows))
        self.stats['last_psi_cache']=detail
        self.stats['signed_distance_output_queries']+=len(pts)
        self.stats['psi_nodes_solved']=self.stats.get('psi_nodes_solved',0)+count
        self.stats['psi_nodes_reused']=self.stats.get('psi_nodes_reused',0)+len(pts)-count
        self.stats['active_reference_wall_seconds']=self.stats.get('active_reference_wall_seconds',0.)+perf_counter()-started
        self.stats['distance_source_tiles']=len(self.bricks)
        return (result,axes) if return_axis else result

    def _solve_reference(self,pts):
        _,axes=self._scores(pts)
        index=np.floor(pts/H).astype(np.int64);tile=index//8
        keys,inverse=np.unique(tile,axis=0,return_inverse=True)
        answer=np.empty(len(pts));todo=np.arange(len(pts));radius=1
        while len(todo):
            groups=np.unique(inverse[todo]);near=_grid(np.full(3,-radius),np.full(3,radius)).reshape(-1,3)
            required={tuple(x) for x in (keys[groups,None,:]+near).reshape(-1,3)}
            self._acquire_zero_cells(required)
            if self.zero_tree is not None:
                p=pts[todo];lo=(tile[todo]-radius)*8*H;hi=(tile[todo]+radius+1)*8*H
                border=np.minimum(p-lo,hi-p).min(axis=1)
                d=self.zero_tree.distance(p)
                done=d+.00035<border
                answer[todo[done]]=d[done]
                todo=todo[~done]
            radius*=2
            if len(todo) and radius>16:raise RuntimeError('no certified nearest reference zero in the local working set')
        frac=pts/H-index
        weight=[np.where(c,frac,1.-frac).prod(axis=1) for c in CORNERS]
        # One stable grouping avoids repeatedly scanning all active nodes.
        order=np.argsort(inverse,kind='stable');st=np.r_[0,np.cumsum(np.bincount(inverse))]
        for j,key in enumerate(keys):
            rows=order[st[j]:st[j+1]];raw=self.bricks[tuple(key)][0]
            if raw is None:
                answer[rows]*=-1
            else:
                local=index[rows]-key*8
                val=sum(raw[tuple((local+c).T)]*w[rows] for c,w in zip(CORNERS,weight))
                answer[rows]*=np.sign(val)
        return answer,axes

"""Compact quintic obstacles and projected red-black SOR on shared lattice nodes."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CORE_MM = 0.20
CAP_MM = 0.04
GROWTH_MM = 0.20


@dataclass
class Controls:
    centers: np.ndarray
    radii: np.ndarray
    widths: np.ndarray
    factors: np.ndarray
    rows: np.ndarray

    @classmethod
    def from_failures(cls, centers, rows, reference):
        centers = np.asarray(centers, dtype=float).reshape(-1, 3)
        depth = np.maximum(0., -reference.psi_k(centers))
        widths = np.clip(3.5 * depth, .25, .60)
        return cls(centers.copy(), np.full(len(centers), CORE_MM), widths,
                   np.ones(len(centers)), np.asarray(rows, dtype=int).copy())

    @property
    def outer(self):
        return self.radii + self.widths

    def weights(self, points):
        """Smooth union of compact quintics. Exact zero outside the union of balls."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        product = np.ones(len(p))
        factor = np.ones(len(p))
        if len(p) and len(self.centers):
            tree = cKDTree(p)
            for center, r, w, local_factor in zip(self.centers, self.radii, self.widths, self.factors):
                ids = np.asarray(tree.query_ball_point(center, r + w), dtype=int)
                d = np.linalg.norm(p[ids] - center, axis=1)
                t = np.clip((r + w - d) / w, 0., 1.)
                a = t**3 * (10. + t * (-15. + 6. * t))
                product[ids] *= 1. - a
                factor[ids] = np.minimum(factor[ids], local_factor)
        return np.clip(1. - product, 0., 1.), factor

    def alpha(self, points):
        return self.weights(points)[0]

    def deficit_reach(self, point, reference):
        """Probe connected runs of cached deficit along local lattice directions."""
        center=np.rint(point/H).astype(int)
        dirs=np.array([v for v in product((-1,0,1),repeat=3) if any(v)])
        if reference.case.base(point[None])[0]-reference.psi_k(point[None])[0]<=.005:
            return .25
        samples=center+dirs[:,None]*np.arange(1,13)[None,:,None]
        known=np.zeros(samples.shape[:2],bool)
        values=np.empty(known.shape)
        for index in np.ndindex(known.shape):
            ij=samples[index]
            block=reference.psi_blocks.get(tuple(ij//8))
            slot=int((ij%8)@np.array([64,8,1]))
            if block is not None and block[1][slot]>=0:
                known[index]=True;values[index]=block[0][slot]
        active=np.zeros_like(known)
        if known.any():active[known]=reference.case.base(samples[known]*H)-values[known]>.005
        step=H*np.linalg.norm(dirs,axis=1)
        reach=step*np.cumprod(active,axis=1).sum(1)
        edge=np.any(known & ~active & ((step[:,None]*np.arange(1,13))<=.60))
        return min(.60,max(.25,reach.max()+H)) if edge else .25

    def apply_actions(self, actions, reference):
        """Consume geometric witnesses once per control/cluster per inner step."""
        grows = np.isin(self.rows, np.asarray(actions['grow_indices'], dtype=int)) & (self.rows >= 0)
        seam = np.asarray(actions['seam_centers'], dtype=float).reshape(-1, 3)
        # Expansion is assigned once per responsible core even when a site has
        # multiple axis witnesses. New control locations must come from a
        # measured seam or from an independently witnessed platform collision.
        platform = np.asarray(actions.get('platform_centers', []),dtype=float).reshape(-1,3)
        if len(seam):
            weight = self.alpha(seam)
            seam = seam[(weight > 0.) & (weight < 1.)]
        additions = list(seam)
        for point in platform:
            dist = np.linalg.norm(self.centers-point,axis=1)
            inside = np.flatnonzero(dist <= self.radii)
            if len(inside):
                target = inside[np.argmin(dist[inside]/self.radii[inside])]
                grows[target] = True
            else:
                additions.append(point)
        bulges = np.asarray(actions['fairing_centers'], dtype=float).reshape(-1, 3)
        touched = np.zeros(len(self.centers), dtype=bool)
        for point in bulges:
            dist = np.linalg.norm(self.centers - point, axis=1)
            touched |= dist <= self.outer + 1.e-9
        decayed = False
        if np.any(touched):
            pairs = cKDTree(self.centers).query_pairs(2. * self.outer.max(), output_type='ndarray')
            a, b = pairs.T
            connected = np.linalg.norm(self.centers[a] - self.centers[b], axis=1) < self.outer[a] + self.outer[b]
            graph = coo_matrix((np.ones(connected.sum()), (a[connected], b[connected])),
                               shape=(len(self.centers), len(self.centers)))
            _, labels = connected_components(graph, directed=False)
            targets = np.isin(labels, labels[touched]) & (self.factors > 0.)
            self.factors[targets] *= .5
            self.factors[self.factors < 1/64] = 0.
            decayed = bool(np.any(targets))
        nearest=np.asarray(actions.get('nearest_centers',[]),float).reshape(-1,3)
        edge=np.unique(np.asarray(actions.get('failed_delta_centers',[]),float).reshape(-1,3),axis=0)
        # Representatives are actual certified surface centers. Every member
        # is within 0.35 mm of one representative (no chains across gaps).
        reps=[]
        for point in edge:
            if not reps or np.min(np.linalg.norm(np.asarray(reps)-point,axis=1))>.35:
                reps.append(point)
        directed=[]
        for point in nearest:
            distance=np.linalg.norm(self.centers-point,axis=1)
            if len(distance) and distance.min()<=.25:
                grows[distance.argmin()]=True
            elif not directed or np.min(np.linalg.norm(np.asarray(directed)-point,axis=1))>.25:
                directed.append(point)
        for point in reps:
            if not directed or np.min(np.linalg.norm(np.asarray(directed)-point,axis=1))>1e-8:
                directed.append(point)
        c0=np.asarray(actions.get('c0_deficit_centers',[]),float).reshape(-1,3)
        measured={tuple(pt):self.deficit_reach(pt,reference) for pt in directed
                  if len(c0) and np.min(np.linalg.norm(c0-pt,axis=1))<=.35}
        actions['deficit_radii_mm']=list(measured.values())
        coincident=[]
        for point in directed:
            matches=np.flatnonzero(np.linalg.norm(self.centers-point,axis=1)<1e-8)
            if len(matches):
                grows[matches]=True
                if tuple(point) in measured:
                    self.radii[matches]=np.maximum(self.radii[matches],measured[tuple(point)]-GROWTH_MM)
            else:
                coincident.append(point)
        directed=coincident
        self.radii[grows] += GROWTH_MM
        new = list(directed)
        for point in additions:
            if len(edge) and np.any(np.linalg.norm(edge-point,axis=1)<1.e-8):continue
            if new and np.any(np.linalg.norm(np.asarray(new) - point, axis=1) <= CORE_MM):
                continue
            # Existing core interiors need no extra coincident control.
            if np.any(np.linalg.norm(self.centers - point, axis=1) <= self.radii):
                continue
            new.append(point)
        if new:
            extra = Controls.from_failures(new, np.full(len(new), -1), reference)
            extra.radii[:len(directed)]=.25
            for i,point in enumerate(directed):
                extra.radii[i]=measured.get(tuple(point),.25)
            for key in ('centers', 'radii', 'widths', 'factors', 'rows'):
                setattr(self, key, np.concatenate((getattr(self, key), getattr(extra, key))))
        return bool(np.any(grows) or new or decayed)


def fair_field(field, controls, reference, *, backend='numpy', steps=32, context=None, progress=None):
    """Offset by obstacle-constrained relaxation, then return the pre-fair obstacle.

    Each shared world lattice site is solved once. Face copies in abutting bricks
    receive the identical value. Inactive stencil neighbors are fixed Dirichlet
    samples. An additional quintic taper on the cap clamps the outer slope.
    """
    if backend not in ('numpy', 'cupy') or not 20 <= steps <= 40:
        raise ValueError('expected numpy or cupy backend and 20 to 40 PSOR sweeps')
    if backend == 'cupy':
        import cupy as xp
    else:
        xp = np
    field.activate(controls.centers, controls.outer, padding=field.h * 2)
    base = np.asarray(field.base_values)
    if not len(base):
        return base.copy(), {'active_nodes': 0, 'sweeps': 0, 'max_fair_mm': 0.}
    world = field.nodes().reshape(-1, 3)
    # Canonical integer indices make the graph continuous across block boundaries.
    ijk = np.rint(world / field.h).astype(np.int64)
    low = ijk.min(axis=0) - 1
    extent = ijk.max(axis=0) - low + 2
    stride = np.array([extent[1] * extent[2], extent[2], 1], dtype=np.int64)
    keys, unique, inverse = np.unique((ijk - low) @ stride, return_index=True, return_inverse=True)
    coords = world[unique]
    values0 = base.ravel()[unique].astype(np.float64)
    alpha, factor = controls.weights(coords)
    active = np.flatnonzero((alpha > 0.) & (values0 >= -.5))
    obs = values0.copy()
    if not len(active):
        field.set_values(base.copy())
        return base.copy(), {'active_nodes': 0, 'sweeps': 0, 'max_fair_mm': 0.}
    if progress:
        progress('reference_psi_k', active_nodes=len(active))
    reference_start = perf_counter()
    if hasattr(reference,'active_reference'):
        k = reference.psi_k(coords[active],base_values=values0[active])
    else:
        k = reference.psi_k(coords[active])
    k = np.asarray(k).reshape(-1)
    reference_s = perf_counter()-reference_start
    if progress:
        progress('compact_obstacle_and_psor', active_nodes=len(active))
    if not np.isfinite(k).all() or np.any(k > values0[active] + 2.e-7 * np.maximum(1., np.abs(values0[active]))):
        raise ValueError('reference outside fixed coverage or violates D0 inclusion')
    obs[active] += alpha[active] * (np.minimum(k, values0[active]) - values0[active])
    offsets = np.r_[-stride, stride]
    neighbor_keys = keys[active, None] + offsets[None, :]
    pos = np.searchsorted(keys, neighbor_keys)
    pos = np.minimum(pos, len(keys) - 1)
    if np.any(keys[pos] != neighbor_keys):
        raise ValueError('active stencil reached unallocated brick boundary')
    if context is not None:
        output, runtime = context.request('psor', {
            'ijk':ijk[unique[active]].astype(np.int32),
            'upper':obs[active],
            'scale':alpha[active]*factor[active],
            'neighbor_obstacles':obs[pos],
        }, {'steps':steps,'h':field.h,'cap_mm':CAP_MM})
        smooth=obs.copy()
        smooth[active]=output['values']
    else:
        runtime={}
        neighbors = xp.asarray(pos)
        current = xp.asarray(obs.copy())
        indices = xp.asarray(active)
        upper = xp.asarray(obs[active])
        scale = xp.asarray(alpha[active] * factor[active])
        lower = upper - CAP_MM * scale
        # Screened Laplace energy anchors to the obstacle in addition to the box projection.
        # Increase the coupling where the obstacle gradient has nonpositive z.
        nz = obs[pos[:, 5]] - obs[pos[:, 2]]
        coupling = 6. * scale * xp.asarray(np.where(nz <= 0., 1.5, 1.))
        parity = (ijk[unique[active]].sum(axis=1) & 1)
        colors = [xp.asarray(np.flatnonzero(parity == color)) for color in (0, 1)]
        for _ in range(steps):
            for selection in colors:
                node = indices[selection]
                laplace_mean = xp.mean(current[neighbors[selection]], axis=1)
                local = coupling[selection]
                target = (upper[selection] + local * laplace_mean) / (1. + local)
                proposed = current[node] + 1.4 * (target - current[node])
                current[node] = xp.clip(proposed, lower[selection], upper[selection])
        smooth = xp.asnumpy(current) if backend == 'cupy' else current
    field.set_values(smooth[inverse].reshape(base.shape))
    return obs[inverse].reshape(base.shape), {
        'active_nodes': int(len(active)), 'reference_s': reference_s, 'psor': runtime, 'sweeps': steps, 'changed_nodes': int(np.count_nonzero(smooth < obs)),
        'max_fair_mm': float((obs - smooth).max()), 'max_obstacle_gain_mm': float((values0 - obs).max())
    }
