"""Sparse, world-aligned D-space fields. All public coordinates/values use mm.

Each brick owns 16 cubed cells; the extra node on each high face is shared
with its neighbour. At every commit shared nodes must agree. Only changed
cells override the exact baseline query. In those cells the eight stored
values define the continuous function, including its analytic gradient.
"""
import cg_native as _cg
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

H = 0.05
BLOCK = 16
_SHAPE = (BLOCK + 1,) * 3
_OFFSETS = np.stack(np.meshgrid(*(np.arange(BLOCK+1),)*3, indexing="ij"), -1)
_CORNERS = np.array(list(product(range(2), repeat=3)))
_BIAS = 1 << 20


def _pack(rows, xp=np):
    return (((rows[..., 0] + _BIAS) << 42)
            | ((rows[..., 1] + _BIAS) << 21) | (rows[..., 2] + _BIAS))


def _numpy(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _cube_corners(bricks):
    return [bricks[:, a:a+BLOCK, b:b+BLOCK, c:c+BLOCK] for a, b, c in _CORNERS]


def _controls(centers, radii):
    c = np.asarray(centers, dtype=float).reshape(-1, 3)
    r = np.broadcast_to(np.asarray(radii, dtype=float), (len(c),))
    if not np.isfinite(c).all() or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("invalid local support")
    return c, r


class SparseTrilinearD:
    def __init__(self, base, *, h=H, radius=1., z_min=-np.inf, backend="numpy",
                 base_gradient=None, base_closest=None, base_mesh=None):
        if h != H or radius <= 0 or not np.isfinite(radius):
            raise ValueError("the finish lattice requires h=0.05 mm and a positive ball radius")
        if backend not in ("numpy", "cupy", "cpu", "gpu"):
            raise ValueError("unknown field backend")
        self.legacy_hard = False
        self.base = base
        self.base_mesh = base_mesh
        self._oracle_builds=0
        self.base_gradient, self.base_closest = base_gradient, base_closest
        self.h, self.radius, self.z_min = float(h), float(radius), float(z_min)
        self.backend = "cupy" if backend in ("cupy", "gpu") else "numpy"
        self.keys = np.empty((0, 3), dtype=np.int64)
        self.base_values = np.empty((0, *_SHAPE), dtype=np.float32)
        self.values = self.base_values.copy()
        self._refresh()

    def _refresh(self):
        if len(self.keys) and (np.any(self.keys < -_BIAS) or np.any(self.keys >= _BIAS)):
            raise ValueError("brick outside signed 21-bit lattice")
        keys = _pack(self.keys)
        self._order = np.argsort(keys)
        self._sorted = keys[self._order]
        self._rows = {tuple(key): j for j, key in enumerate(self.keys)}
        self._device_cache = {}
        self._boundary_oracle = None

    def base_distance(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(points):
            return np.empty(0)
        fn = getattr(self.base, "signed_distance", None) or getattr(self.base, "distance", self.base)
        d = np.asarray(_numpy(fn(points)), dtype=float).reshape(-1)
        if len(d) != len(points) or not np.isfinite(d).all():
            raise ValueError("baseline D0 returned invalid signed distances")
        return d

    def nodes(self, blocks=None):
        keys = self.keys if blocks is None else self.keys[blocks]
        return self.h * (keys.reshape(-1, 1, 1, 1, 3) * BLOCK + _OFFSETS)

    def _candidate_keys(self, centers, radii):
        size = BLOCK * self.h
        result = set()
        for c, r in zip(centers, radii):
            lo = np.floor((c-r)/size).astype(int)
            hi = np.floor((c+r)/size).astype(int)
            # Include the low adjacent block at an exact support/grid boundary.
            lo -= np.isclose((c-r)/size, lo, rtol=0., atol=1e-10)
            for key in product(*(range(a, b+1) for a, b in zip(lo, hi))):
                if key in result or key in self._rows:
                    continue
                box = size * np.array(key)
                outside = np.maximum(np.maximum(box-c, c-box-size), 0.)
                if outside @ outside <= r*r + 1e-12:
                    result.add(key)
        return np.asarray(sorted(result), dtype=np.int64).reshape(-1, 3)

    def activate(self, centers, radii, *, padding=0., complete_band=False):
        """Add intersecting bricks without disturbing existing nodal values."""
        centers, radii = _controls(centers, radii)
        if not np.isfinite(padding) or padding < 0:
            raise ValueError("invalid halo width")
        keys = self._candidate_keys(centers, radii+padding)
        if not len(keys):
            return 0
        size = BLOCK*self.h
        half_diagonal = np.sqrt(3)*size/2
        midpoint_d = self.base_distance(size*(keys+0.5))
        # The redistance halo must include the -R isosurface of the workpiece.
        low_limit = -(self.radius + 4*self.h) if padding else -0.5
        high_limit = max(0.5, float(np.max(radii))) + (4*self.h if padding else 0.)
        if not complete_band:
            keys = keys[(midpoint_d + half_diagonal >= low_limit)
                        & (midpoint_d - half_diagonal <= high_limit)]
        if not len(keys):
            return 0
        slabs = np.empty((len(keys), *_SHAPE), dtype=np.float32)
        for i in range(0, len(keys), 16):
            group = keys[i:i+16]
            points = self.h*(group[:, None, None, None, :]*BLOCK + _OFFSETS)
            slabs[i:i+len(group)] = self.base_distance(points.reshape(-1, 3)).reshape(-1, *_SHAPE)
        self.__dict__.pop("native_ijk",None)
        self.__dict__.pop("native_distances",None)
        self.keys = np.concatenate((self.keys, keys))
        self.base_values = np.concatenate((self.base_values, slabs))
        self.values = np.concatenate((self.values, slabs))
        self._refresh()
        return len(keys)

    def set_values(self, values):
        """Commit an immutable generation and reject inconsistent shared faces."""
        a = np.array(_numpy(values), dtype=np.float32, copy=True)
        if a.shape != self.base_values.shape or not np.isfinite(a).all():
            raise ValueError("bad brick values")
        for bid, key in enumerate(self.keys):
            for axis in range(3):
                neighbour = key.copy()
                neighbour[axis] += 1
                j = self._rows.get(tuple(neighbour))
                if j is None:
                    continue
                if not np.array_equal(a[bid].take(BLOCK, axis), a[j].take(0, axis)):
                    raise ValueError(f"inconsistent shared field face {tuple(key)} axis {axis}")
        self.__dict__.pop("native_ijk",None)
        self.__dict__.pop("native_distances",None)
        self.values = a
        self._device_cache.clear()
        self._boundary_oracle = None

    def complete_incident_cells(self):
        """Replicate edited boundary nodes into every incident brick, including diagonals."""
        keys=[];world=[];data=[]
        for i,key in enumerate(self.keys):
            d=self.values[i]!=self.base_values[i]
            if not (d[0].any() or d[-1].any() or d[:,0].any() or d[:,-1].any() or d[:,:,0].any() or d[:,:,-1].any()):continue
            for step in product((-1,0,1),repeat=3):
                dest=tuple(key+step)
                if dest in self._rows:continue
                off=np.array(step)
                internal=np.argwhere(d)
                subset=internal[np.all((off==0)|((off<0)&(internal==0))|((off>0)&(internal==BLOCK)),axis=1)]
                if len(subset):
                    keys.append(dest);world.append(subset+key*BLOCK)
                    data.append(self.values[i][tuple(subset.T)])
        if not keys:return
        extra=np.asarray(sorted(set(keys)),dtype=np.int64)
        xyz=(extra[:,None,None,None,:]*BLOCK+_OFFSETS)*self.h
        bv=self.base_distance(xyz.reshape(-1,3)).reshape(-1,*_SHAPE).astype(np.float32)
        values=bv.copy()
        dest_ids={tuple(k):i for i,k in enumerate(extra)}
        for k,coords,vals in zip(keys,world,data):
            values[dest_ids[k]][tuple((coords-np.array(k)*BLOCK).T)]=vals
        self.keys=np.vstack((self.keys,extra));self.base_values=np.concatenate((self.base_values,bv))
        self.values=np.concatenate((self.values,values));self._refresh()

    def snapshot(self, values=None):
        obj = SparseTrilinearD(self.base, h=self.h, radius=self.radius,
                               z_min=self.z_min, backend=self.backend,
                               base_gradient=self.base_gradient, base_closest=self.base_closest, base_mesh=self.base_mesh)
        obj.legacy_hard=self.legacy_hard
        obj.keys, obj.base_values = self.keys, self.base_values
        obj.values = self.values if values is None else np.asarray(values, dtype=np.float32).copy()
        if obj.values.shape != obj.base_values.shape:
            raise ValueError("invalid snapshot grid shape")
        obj._refresh()
        if values is None and hasattr(self,"native_ijk"):
            obj.native_ijk,obj.native_distances=self.native_ijk,self.native_distances
        return obj

    def _arrays(self, xp):
        if xp is np:
            return self._sorted, self._order, self.values, self.base_values
        device_id = xp.cuda.runtime.getDevice()
        if device_id not in self._device_cache:
            self._device_cache[device_id] = tuple(xp.asarray(x) for x in (
                self._sorted, self._order, self.values, self.base_values))
        return self._device_cache[device_id]

    def _lookup(self, p, xp):
        coords = p/self.h
        cell = xp.floor(coords).astype(xp.int64)
        local = cell % BLOCK
        k = cell // BLOCK
        keys, order, values, baseline = self._arrays(xp)
        if not len(keys):
            return cell, coords-cell, xp.empty(0, dtype=int), xp.empty((0,8)), xp.empty(0, dtype=int)
        code = _pack(k, xp)
        ix = xp.minimum(xp.searchsorted(keys, code), len(keys)-1)
        found = (keys[ix] == code) & xp.all((k >= -_BIAS) & (k < _BIAS), axis=1)
        rows = xp.flatnonzero(found)
        brick = order[ix[rows]]
        corner = xp.asarray(_CORNERS)
        indices = (brick[:, None], *(local[rows, j, None] + corner[None, :, j] for j in range(3)))
        v = values[indices]
        changed = xp.any(v != baseline[indices], axis=1)
        return cell, coords-cell, rows[changed], v[changed], brick[changed]

    def _base_grad(self, p):
        if self.base_gradient is not None:
            return np.asarray(_numpy(self.base_gradient(p)), dtype=float).reshape(-1, 3)
        if hasattr(self.base, "gradient"):
            return np.asarray(_numpy(self.base.gradient(p)), dtype=float).reshape(-1, 3)
        if hasattr(self.base, "signed_distance_and_closest"):
            d, closest, _ = self.base.signed_distance_and_closest(p)
            delta = p - np.asarray(closest)
            grad = delta / np.where(np.abs(d)>1e-9, d, 1.)[:, None]
            near = np.abs(d) <= 1e-9
            if not np.any(near):
                return grad
            grad[near] = self._finite_grad(p[near])
            return grad
        return self._finite_grad(p)

    def _finite_grad(self, p):
        eps = self.h * 1e-3
        return np.column_stack([(self.base_distance(p+e)-self.base_distance(p-e))/(2*eps)
                                for e in np.eye(3)*eps])

    def _query(self, points, kind):
        use_device = hasattr(points, "__cuda_array_interface__")
        if use_device or (self.backend == "cupy" and np.size(points) >= 3*512):
            import cupy as xp
        else:
            xp = np
        original = xp.asarray(points, dtype=xp.float64)
        if original.shape[-1:] != (3,):
            raise ValueError("expected query coordinates with last dimension 3")
        p = original.reshape(-1, 3)
        cell, t, rows, v, lower_bricks = self._lookup(p, xp)
        is_changed = xp.zeros(len(p), dtype=bool)
        is_changed[rows] = True
        if kind == "mask":
            out = is_changed
        else:
            extra = {"grad": (3,), "bounds": (2,), "distance": ()}[kind]
            out = xp.empty((len(p), *extra), dtype=xp.float64)
            outside = xp.flatnonzero(~is_changed)
            if len(outside):
                if kind == "bounds":
                    # Exact D0 is 1-Lipschitz. Only trilinear cells admit exact
                    # corner min/max extrema, elsewhere this interval encloses D0.
                    middle = _numpy((cell[outside]+.5)*self.h)
                    d = self.base_distance(middle)
                    half = np.sqrt(3)*self.h/2
                    rest = np.column_stack((d-half, d+half))
                else:
                    pts = _numpy(p[outside])
                    rest = self._base_grad(pts) if kind == "grad" else self.base_distance(pts)
                out[outside] = xp.asarray(rest)
            if len(rows):

                _,_,_,baseline=self._arrays(xp)
                local=cell[rows]%BLOCK
                corners=xp.asarray(_CORNERS)
                at=local[:,None,:]+corners
                bnodes=baseline[lower_bricks[:,None],at[:,:,0],at[:,:,1],at[:,:,2]].astype(xp.float64)
                v=v.astype(xp.float64)
                delta=v-bnodes
                pure=xp.max(delta,axis=1)<=-self.h
                if self.legacy_hard: pure=xp.ones_like(pure)
                frac=t[rows]
                iv=tri(v,frac,xp)
                if kind=='distance':
                    out[rows]=iv
                elif kind=='grad':
                    out[rows]=grad(v,frac,self.h,xp)
                else:
                    out[rows]=xp.stack((v.min(1),v.max(1)),axis=1)
                edge=xp.flatnonzero(~pure)
                if len(edge):
                    ii=rows[edge]
                    pts=_numpy(p[ii])
                    if kind=='bounds':
                        mid=_numpy((cell[ii]+.5)*self.h)
                        base=xp.asarray(self.base_distance(mid));r=self.h*np.sqrt(3.)/2
                        lo,hi=interval(base-r,base+r,delta[edge].min(1),delta[edge].max(1),
                                       v[edge].min(1),v[edge].max(1),self.h,xp)
                        out[ii]=xp.stack((lo,hi),axis=1)
                    else:
                        base=xp.asarray(self.base_distance(pts))
                        df=tri(delta[edge],frac[edge],xp);vv=iv[edge]
                        if kind=='distance':
                            out[ii]=value(base,df,vv,self.h,xp)
                        else:
                            beta=xp.clip(-df/self.h,0.,1.)
                            gb=xp.asarray(self._base_grad(pts));gd=grad(delta[edge],frac[edge],self.h,xp)
                            gv=out[ii]
                            db=xp.where(((df<0)&(df>-self.h))[:,None],-gd/self.h,0.)
                            mixed=(1.-beta[:,None])*(gb+gd)+beta[:,None]*gv+(vv-base-df)[:,None]*db
                            out[ii]=xp.where((((1-beta)*(base+df)+beta*vv)>base)[:,None],gb,mixed)
        out = out.reshape((*original.shape[:-1], *out.shape[1:]))
        return out if use_device else _numpy(out)

    def active_cells(self, points):
        return self._query(points, "mask")

    def distance(self, points):
        return self._query(points, "distance")

    signed_distance = distance

    def gradient(self, points):
        return self._query(points, "grad")

    def cell_bounds(self, points):
        return self._query(points, "bounds")

    def workpiece(self, points):
        d = self.distance(points)
        if hasattr(d, "__cuda_array_interface__"):
            import cupy as xp
        else:
            xp = np
        return xp.maximum(d+self.radius, self.z_min-xp.asarray(points)[..., 2])

    def _oracle(self):
        if self._boundary_oracle is None:

            self._boundary_oracle=NativeBoundary(self)
            self._oracle_builds+=1
        return self._boundary_oracle

    @property
    def boundary_stats(self):
        oracle=self._boundary_oracle
        return dict(committed_boundary_index_builds=self._oracle_builds,
                    **(oracle.stats if oracle is not None else {}))

    def closest_zero(self,points_mm,*,tolerance_mm=.0004):
        """Native D boundary foot, lower/upper distance in mm, certification mask."""
        return self._oracle().closest(points_mm,tolerance_mm=tolerance_mm)

    def ball_domain(self,centers_mm,*,contacts=None):
        """Check full tool balls and the two-ring contact gradient neighborhood."""
        return self._oracle().ball_domain(centers_mm,contacts=contacts)

    @property
    def active_voxels(self):
        return int(len(self.keys)*BLOCK**3)

    def save(self, path):
        if hasattr(self,"native_ijk"):
            # The cropped field is authoritative. The immutable D0 provider
            # regenerates compatibility brick corners only when loaded.
            np.savez_compressed(Path(path),format=np.array("trilinear-D-active-mm-v1" if self.legacy_hard else "continuous-D-active-mm-v3"),
                                h=self.h,radius=self.radius,z_min=self.z_min,keys=self.keys,
                                native_ijk=self.native_ijk,native_distances=self.native_distances)
            return
        np.savez_compressed(Path(path), format=np.array("trilinear-D-mm-v1" if self.legacy_hard else "continuous-D-mm-v3"), h=self.h,
                            radius=self.radius, z_min=self.z_min, keys=self.keys,
                            base_values=self.base_values, values=self.values)

    @classmethod
    def load(cls, path, base, *, backend="numpy"):
        with np.load(path, allow_pickle=False) as data:
            fmt=str(data["format"])
            if fmt not in ("continuous-D-mm-v3","continuous-D-active-mm-v3","trilinear-D-mm-v1","trilinear-D-active-mm-v1"):
                raise ValueError("unknown D-field format")
            obj = cls(base, h=float(data["h"]), radius=float(data["radius"]),
                      z_min=float(data["z_min"]), backend=backend)
            obj.legacy_hard=fmt.endswith("-v1")
            obj.keys = data["keys"].astype(np.int64)
            if obj.keys.ndim != 2 or obj.keys.shape[1] != 3 or len(np.unique(obj.keys, axis=0)) != len(obj.keys):
                raise ValueError("invalid saved brick keys")
            if "active" in fmt:
                ijk=data["native_ijk"]
                v=data["native_distances"]
                if (ijk.ndim!=2 or ijk.shape[1]!=3 or ijk.dtype.kind not in "iu"
                        or v.shape!=(len(ijk),) or not np.isfinite(v).all()
                        or np.any(ijk < -_BIAS) or np.any(ijk >= _BIAS)):
                    raise ValueError("invalid native active nodes")
                code=_pack(ijk.astype(np.int64))
                order=np.argsort(code)
                sorted_code=code[order]
                if np.any(sorted_code[1:]==sorted_code[:-1]):
                    raise ValueError("duplicate native D nodes")
                obj.base_values=np.empty((len(obj.keys),*_SHAPE),np.float32)
                values=np.empty_like(obj.base_values)
                used=np.zeros(len(ijk),bool)
                for i in range(0,len(obj.keys),16):
                    keys=obj.keys[i:i+16]
                    coords=keys[:,None,None,None,:]*BLOCK+_OFFSETS
                    baseline=obj.base_distance((coords*obj.h).reshape(-1,3)).reshape(-1,*_SHAPE)
                    obj.base_values[i:i+len(keys)]=baseline
                    slab=baseline.copy()
                    if len(ijk):
                        encoded=_pack(coords)
                        idx=np.minimum(np.searchsorted(sorted_code,encoded),len(ijk)-1)
                        hit=sorted_code[idx]==encoded
                        rows=order[idx[hit]]
                        slab[hit]=v[rows]
                        used[rows]=True
                    values[i:i+len(keys)]=slab
                if not np.all(used):
                    raise ValueError("native node outside all world bricks")
                obj._refresh()
                obj.set_values(values)
                obj.native_ijk,obj.native_distances=ijk,v
                return obj
            obj.base_values = data["base_values"]
            if obj.base_values.shape != (len(obj.keys), *_SHAPE) or not np.isfinite(obj.base_values).all():
                raise ValueError("invalid saved D0 values")
            obj._refresh()
            obj.set_values(data["values"])
        return obj




def _morton(cells):
    local = cells-cells.min(axis=0)
    # The numerical order only affects BVH efficiency, not its geometry.
    if local.max() >= 1<<21:
        return np.lexsort(cells.T[::-1])
    code=np.zeros(len(cells),dtype=np.int64)
    for bit in range(int(local.max()).bit_length()):
        for j in range(3):
            code |= ((local[:,j]>>bit)&1) << (3*bit+j)
    return np.argsort(code,kind="stable")


class ZeroCells:
    """Nearest Euclidean distance to a collection of bounded trilinear zero sets."""
    def __init__(self, cells, corners, *, backend="cupy"):
        cells=np.asarray(cells, dtype=np.int64).reshape(-1,3)
        corners=np.asarray(corners,dtype=np.float32).reshape(-1,8)
        if (len(cells) != len(corners) or not len(cells) or not np.isfinite(corners).all()
                or np.any(corners.min(axis=1)>0) or np.any(corners.max(axis=1)<0)):
            raise ValueError("expected nonempty zero-crossing cells and their eight nodal values")
        self.backend = backend
        order = _morton(cells)
        self.cells = np.ascontiguousarray(cells[order],dtype=np.int32)
        self.corners=np.ascontiguousarray(corners[order])
        n=len(cells)
        self.nleaf=1<<(n-1).bit_length()
        self.tree=np.empty((2*self.nleaf,6))
        self.tree[:,:3]=np.inf
        self.tree[:,3:]=-np.inf
        lower=np.full((n,3),np.inf)
        upper=np.full((n,3),-np.inf)
        seeds=np.full((n,3),np.nan)
        for i in range(8):
            for axis in range(3):
                bit=4>>axis
                if i&bit:
                    continue
                a,b=self.corners[:,i].astype(float),self.corners[:,i|bit].astype(float)
                for endpoint in (0,1):
                    use=(a==0)&(b==0) if endpoint else a*b<=0
                    rows=np.flatnonzero(use)
                    t=np.divide(a[rows],a[rows]-b[rows],out=np.full(len(rows),float(endpoint)),
                                where=a[rows]!=b[rows])
                    root=self.cells[rows]+_CORNERS[i].astype(float)
                    root[:,axis]+=t
                    lower[rows]=np.minimum(lower[rows],root)
                    upper[rows]=np.maximum(upper[rows],root)
                    seeds[rows]=root
        self.seed_tree=cKDTree(seeds)
        self.tree[self.nleaf:self.nleaf+n,:3]=lower
        self.tree[self.nleaf:self.nleaf+n,3:]=upper
        level=self.nleaf//2
        while level:
            lo,hi=2*level,4*level
            self.tree[level:2*level,:3]=np.minimum(self.tree[lo:hi:2,:3],self.tree[lo+1:hi:2,:3])
            self.tree[level:2*level,3:]=np.maximum(self.tree[lo:hi:2,3:],self.tree[lo+1:hi:2,3:])
            level//=2
        self.device_arrays=None

    def distance(self, points_mm, *, tolerance_mm=.00035, limit_mm=None, return_closest=False):
        """Unsigned distance, optionally truncated at each supplied limit in mm."""
        if not 1.e-5 <= tolerance_mm <= .001:
            raise ValueError("invalid subdivision tolerance")
        points=np.ascontiguousarray(np.asarray(points_mm,dtype=float).reshape(-1,3)/H)
        if not len(points):
            return np.empty(0)
        if return_closest and limit_mm is not None:
            raise ValueError("a truncated distance cannot supply a closest point")
        upper,idx=self.seed_tree.query(points)
        upper=np.ascontiguousarray(upper)
        feet=np.ascontiguousarray(self.seed_tree.data[idx]) if return_closest else None
        if limit_mm is not None:
            np.minimum(upper,np.asarray(limit_mm,dtype=float)/H,out=upper)
        if self.backend in ("cupy","gpu"):
            import cupy as cp
            if self.device_arrays is None:
                self.device_arrays=tuple(cp.asarray(x) for x in (self.tree,self.cells,self.corners))
                self.kernel=_cg.kernel('redistance', "redistance")
            tree,cells,values=self.device_arrays
            buf=cp.asarray(upper)
            arg=cp.asarray(feet) if return_closest else np.uint64(0)
            self.kernel(((len(buf)+127)//128,), (128,), (
                cp.asarray(points),buf,np.int32(len(buf)),tree,np.int32(self.nleaf),
                cells,values,np.float64(tolerance_mm/H),arg))
            return (buf.get()*H,arg.get()*H) if return_closest else buf.get()*H
        if self.backend not in ("cpu","numpy"):
            raise ValueError("unknown distance backend")
        import ctypes
        library=_cg.LIB/'redistance.so'
        fn=ctypes.CDLL(str(library)).redistance
        dptr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
        fn.argtypes=[dptr,dptr,ctypes.c_int,dptr,ctypes.c_int,
                     np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"),
                     np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS"),ctypes.c_double,ctypes.c_void_p]
        fn.restype=None
        fn(points,upper,len(upper),self.tree,self.nleaf,self.cells,self.corners,tolerance_mm/H,None if feet is None else feet.ctypes.data)
        return (upper*H,feet*H) if return_closest else upper*H

"""Byte-stride friendly bounds for native subcells; no intermediate corner arrays."""
import numpy as np
from numba import njit

@njit
def _lerp(v,i,x,y,z):
    yz0=v[i,0]*(1-z)+v[i,1]*z;yz1=v[i,2]*(1-z)+v[i,3]*z
    yz2=v[i,4]*(1-z)+v[i,5]*z;yz3=v[i,6]*(1-z)+v[i,7]*z
    return (yz0*(1-y)+yz1*y)*(1-x)+(yz2*(1-y)+yz3*y)*x

@njit
def _range(origin,side,v,b,mid_base,h):
    n=len(v);out=np.empty((2,n),np.float64)
    for i in range(n):
        a=np.empty(3);e=np.empty(3);diagonal=0.
        for j in range(3):
            low=origin[i,j]/h-np.floor((origin[i,j]+.5*side[i,j])/h)
            a[j]=max(0.,min(1.,low));e[j]=max(0.,min(1.,low+side[i,j]/h))
            diagonal+=side[i,j]**2
        rad=np.sqrt(diagonal)*.5+1e-10
        dl=np.inf;dh=-np.inf;vl=np.inf;vh=-np.inf
        for k in range(8):
            x=e[0] if k&4 else a[0];y=e[1] if k&2 else a[1];z=e[2] if k&1 else a[2]
            value=_lerp(v,i,x,y,z)
            delta=value-_lerp(b,i,x,y,z)
            dl=min(dl,delta);dh=max(dh,delta);vl=min(vl,value);vh=max(vh,value)
        pure=True
        for k in range(8):
            if float(v[i,k])-float(b[i,k])> -h:pure=False
        if pure:out[0,i]=vl-1e-9;out[1,i]=vh+1e-9;continue
        l=max(0.,min(1.,-dh/h));u=max(0.,min(1.,-dl/h))
        bl=mid_base[i]-rad;bh=mid_base[i]+rad
        out[0,i]=min(bl,(1-l)*(bl+dl)+l*vl,(1-u)*(bl+dl)+u*vl)-1e-9
        out[1,i]=min(bh,max((1-l)*(bh+dh)+l*vh,(1-u)*(bh+dh)+u*vh))+1e-9
    return out

def box_range(field,origin,side,v,base,*,mid_base=None):
    sides=np.broadcast_to(np.asarray(side,dtype=float),origin.shape)
    if mid_base is None:mid_base=field.base_distance(origin+.5*sides)
    return _range(origin,sides,v,base,mid_base,field.h)

from pathlib import Path
import numpy as np

def run(field,name,a,b=None,level=0.):
    native=getattr(getattr(field.base,'__self__',None),'query',None)
    if field.backend!='cupy' or not hasattr(native,'arrays') or not len(a) or field.legacy_hard:return None
    import cupy as cp
    if not hasattr(field,'_sample_module'):
        from . import ROOT
        field._sample_module=_cg.module('sampling_ops')
    keys,order,v,base=field._arrays(cp)
    pts=cp.asarray(np.ascontiguousarray(a,dtype=float));n=len(a)
    args=(pts,np.int32(n)) if b is None else (pts,cp.asarray(np.ascontiguousarray(b,dtype=float)),np.int32(n),np.float64(level))
    jobs=n if b is None else 4*n
    hits=cp.empty((jobs,3),cp.float64);state=cp.empty(jobs,cp.uint8)
    field._sample_module.get_function(name)(((jobs+127)//128,),(128,),(*args,hits,state,keys,order,np.int32(len(keys)),v,base,np.float64(field.h),*native.arrays))
    return hits.get(),state.get()

"""The v3 native distance, interval extension and derivative on one cell."""
import numpy as np


def tri(values, frac, xp=np):
    x,y,z=frac.T
    yz=values[:,::2]*(1-z[:,None])+values[:,1::2]*z[:,None]
    xx=yz[:,::2]*(1-y[:,None])+yz[:,1::2]*y[:,None]
    return xx[:,0]*(1-x)+xx[:,1]*x


def grad(values,frac,h,xp=np):
    corner=xp.asarray(list(np.ndindex(2,2,2)))
    w=xp.where(corner,frac[:,None,:],1.-frac[:,None,:])
    return xp.stack([(values*(2*corner[:,j]-1)*w[:,:,(j+1)%3]*w[:,:,(j+2)%3]).sum(1)/h for j in range(3)],axis=1)


def value(b,delta,v,h,xp=np):
    beta=xp.clip(-delta/h,0.,1.)
    return xp.minimum(b,(1.-beta)*(b+delta)+beta*v)


def interval(blo,bhi,dlo,dhi,vlo,vhi,h,xp=np):
    """Interval multiplication with the range of beta, including outer min."""
    l=xp.clip(-dhi/h,0.,1.)
    u=xp.clip(-dlo/h,0.,1.)
    a,b=blo+dlo,bhi+dhi
    lo=xp.minimum(blo,xp.minimum((1-l)*a+l*vlo,(1-u)*a+u*vlo))
    hi=xp.minimum(bhi,xp.maximum((1-l)*b+l*vhi,(1-u)*b+u*vhi))
    return lo,hi





def surface_cells(field,level,brick_ids=None):
    cells=[];values=[];baselines=[]
    bits=np.array(list(np.ndindex(2,2,2)))
    for i in (range(len(field.keys)) if brick_ids is None else brick_ids):
        key,b,v=field.keys[i],field.base_values[i],field.values[i]
        if np.array_equal(v,b):continue
        # |I_h[b]-b| <= sqrt(3)h/2 for a unit Lipschitz baseline.
        diff=v!=b
        active=np.logical_or.reduce([diff[i:i+16,j:j+16,k:k+16] for i,j,k in bits])
        grids=[v[i:i+16,j:j+16,k:k+16] for i,j,k in bits]
        err=.5*np.sqrt(3)*field.h+2e-6
        active &= (np.minimum.reduce(grids)<=level+err)&(np.maximum.reduce(grids)>=level-err)
        loc=np.argwhere(active)
        if not len(loc):continue
        idx=tuple((loc[:,None]+bits).transpose(2,0,1));cells.append(loc+16*key)
        values.append(v[idx]);baselines.append(b[idx])
    if not cells:return np.empty((0,3),int),np.empty((0,8)),np.empty((0,8))
    c,v,b=map(np.concatenate,(cells,values,baselines))
    lo,hi=box_range(field,c*field.h,field.h,v,b)
    keep=(lo<=level)&(hi>=level)
    return c[keep],v[keep],b[keep]


def ray_hits(field,starts,ends,level):
    """Root brackets on native coordinate-line charts; refine on the actual blend."""

    batch=run(field,'chart_rays',starts,ends,level)
    if batch is not None:
        hits,state=batch
        for k in range(4):
            segment=state[k*len(starts):(k+1)*len(starts)]
            idx=np.flatnonzero(segment==2)
            if not len(idx):continue
            direction=ends[idx]-starts[idx]
            a=starts[idx]+direction*(k/4)
            b=starts[idx]+direction*((k+1)/4)
            neg=field.distance(a)<level
            crossed=neg!=(field.distance(b)<level)
            segment[idx]=crossed
            rows=idx[crossed];a=a[crossed];b=b[crossed];neg=neg[crossed]
            if len(rows):
                for _ in range(16):
                    m=(a+b)*.5;same=(field.distance(m)<level)==neg
                    a[same]=m[same];b[~same]=m[~same]
                hits[k*len(starts)+rows]=(a+b)*.5
        return hits[state==1]
    # Sample within each chart cell before isolating individual sign crossings.
    roots=[]
    left=starts
    fl=field.distance(left)-level
    for i in range(1,5):
        right=starts+(ends-starts)*(i/4)
        fr=field.distance(right)-level
        ids=np.flatnonzero((fl<0)!=(fr<0))
        if len(ids):
            a,b=left[ids].copy(),right[ids].copy();negative=fl[ids]<0
            for _ in range(16):
                mid=.5*(a+b);same=(field.distance(mid)<level)==negative
                a[same]=mid[same];b[~same]=mid[~same]
            roots.append((a+b)*.5)
        left,fl=right,fr
    return np.concatenate(roots) if roots else np.empty((0,3))

"""Certified closest D boundary queries on the hybrid sparse field (mm)."""
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point
B=_CORNERS


def _box_distance(p,lo,hi):
    return np.linalg.norm(np.maximum(np.maximum(lo-p,p-hi),0.),axis=-1)


def clip_face(polygon,axis,level,sign):
    output=[]
    old=polygon[-1]; old_d=(old[axis]-level)*sign
    for new in polygon:
        new_d=(new[axis]-level)*sign
        if (old_d<0) != (new_d<0):
            output.append(old+(new-old)*(old_d/(old_d-new_d)))
        if new_d>=0:
            output.append(new)
        old,old_d=new,new_d
    return np.array(output)


def closest_polygon(p,poly,normal):
    projection=p-normal*np.dot(p-poly[0],normal)
    edges=np.roll(poly,-1,axis=0)-poly
    side=np.cross(edges,projection-poly)@normal
    if np.all(side>=-1.e-16) and len(poly)>=3 and np.max(np.linalg.norm(np.cross(edges,np.roll(edges,1,axis=0)),axis=1))>1e-13:
        return projection
    denom=np.sum(edges*edges,axis=1)
    t=np.clip(np.einsum('ij,ij->i',p-poly,edges)/np.maximum(denom,1.e-30),0,1)
    feet=poly+edges*t[:,None]
    return feet[np.argmin(np.linalg.norm(feet-p,axis=1))]


class NativeBoundary:
    def __init__(self,field):
        self.field=field
        self.edited={}
        cells=[];values=[]
        for key,v,old in zip(field.keys,field.values,field.base_values):
            if np.array_equal(v,old):
                continue
            delta=v!=old
            changed=np.logical_or.reduce([delta[a:a+16,b:b+16,c:c+16] for a,b,c in B])
            self.edited[tuple(key)]=changed
            corners=np.stack([v[a:a+16,b:b+16,c:c+16] for a,b,c in B],axis=-1)
            zero=changed&(corners.min(-1)<=0)&(corners.max(-1)>=0)
            ids=np.argwhere(zero)
            if len(ids):
                cells.append(ids+16*key)
                values.append(corners[tuple(ids.T)])
        self.surface=ZeroCells(np.vstack(cells),np.vstack(values),backend=field.backend) if cells else None
        self.zero_tree=cKDTree((self.surface.cells+.5)*H) if cells else None
        self.brick_tree=cKDTree((np.array(list(self.edited))+.5)*16*H) if self.edited else None
        self.crop=None
        self.jumps=None
        self.mesh_cache=None
        self.stats=dict(committed_zero_bvh_builds=int(self.surface is not None),
                        baseline_complement_index_builds=0,admissible_jump_index_builds=0,
                        closest_batches=0,closest_sites=0,restricted_D0_sites=0,
                        sphere_guard_batches=0,spheres_checked=0)

    def cell_mask(self,cells):
        field=self.field
        cells=np.asarray(cells,dtype=np.int64).reshape(-1,3)
        mask=np.zeros(len(cells),bool)
        # Read the exact ownership used by the mixed trilinear/D0 query.
        if self.edited and len(cells):
            b=cells//16
            k=_pack(b)
            slot=np.minimum(np.searchsorted(field._sorted,k),len(field.keys)-1)
            found=field._sorted[slot]==k
            idx=np.flatnonzero(found)
            if len(idx):
                row=field._order[slot[idx]]
                loc=cells[idx]%16
                if not hasattr(self,'mask_array'):
                    self.mask_array=np.array([self.edited.get(tuple(x),np.zeros((16,16,16),bool)) for x in field.keys])
                mask[idx]=self.mask_array[row,loc[:,0],loc[:,1],loc[:,2]]
        return mask

    def _mesh(self):
        if self.mesh_cache is not None:
            return self.mesh_cache
        f=self.field
        mesh=f.base_mesh
        owner=getattr(f.base,'__self__',None)
        if mesh is None and hasattr(owner,'V') and hasattr(owner,'F'):
            mesh=(owner.V,owner.F)
        if mesh is None and hasattr(owner,'v') and hasattr(owner,'f'):
            mesh=(owner.v,owner.f)
        if mesh is None:
            return None
        v,faces=mesh
        tri=np.asarray(v,dtype=float)[np.asarray(faces,dtype=int)]
        lo,hi=tri.min(1),tri.max(1)
        ctr=(lo+hi)/2
        r=np.linalg.norm(hi-lo,axis=1)/2
        levels=np.floor(np.log2(np.maximum(r,H)/H)).astype(int)
        trees=[]
        for level in np.unique(levels):
            ids=np.flatnonzero(levels==level)
            trees.append((ids,cKDTree(ctr[ids]),r[ids].max()))
        self.stats["baseline_complement_index_builds"]+=1
        self.mesh_cache=tri,lo,hi,trees
        return self.mesh_cache

    def _restricted_baseline(self,p,upper):
        tri,mlo,mhi,trees=self._mesh()
        ids=np.concatenate([g[t.query_ball_point(p,upper+r+1e-9)] for g,t,r in trees])
        ids=ids[_box_distance(p,mlo[ids],mhi[ids])<=upper+1e-9]
        if not len(ids):
            return upper,None,upper
        q0=closest_point(tri[ids],np.repeat(p[None],len(ids),axis=0))
        lower=np.linalg.norm(p-q0,axis=1)
        active=self.cell_mask(np.floor(q0/H))
        best=upper;q=None;closure=upper
        for idx in np.argsort(lower):
            if lower[idx]>best+1.e-10:break
            fid=ids[idx]; f=tri[fid]; foot=q0[idx]
            if not active[idx]:
                if lower[idx]<=best:
                    q,best=foot,lower[idx]
                    closure=min(closure,best)
                continue
            lo=np.floor(np.maximum(mlo[fid]-1e-10,p-best)/H).astype(int)
            hi=np.floor(np.minimum(mhi[fid]+1e-10,p+best)/H).astype(int)
            if np.any(lo>hi):continue
            n=np.cross(f[1]-f[0],f[2]-f[0]);n/=max(np.linalg.norm(n),1e-20)
            # Chunk the x coordinate; even a large input face stays local to
            # the current certified nearest-distance sphere.
            for start in range(lo[0],hi[0]+1,8):
                box=np.stack(np.meshgrid(np.arange(start,min(start+8,hi[0]+1)),np.arange(lo[1],hi[1]+1),
                                 np.arange(lo[2],hi[2]+1),indexing='ij'),-1).reshape(-1,3)
                eligible=(_box_distance(p,box*H,(box+1)*H)<=best+1e-10)&~self.cell_mask(box)
                for cell in box[eligible]:
                    poly=f
                    for axis in range(3):
                        poly=clip_face(poly,axis,cell[axis]*H,1)
                        if not len(poly):break
                        poly=clip_face(poly,axis,(cell[axis]+1)*H,-1)
                        if not len(poly):break
                    if not len(poly):continue
                    w=closest_polygon(p,poly,n)
                    dist=np.linalg.norm(p-w)
                    closure=min(closure,dist)
                    if dist>=best:continue
                    if self.cell_mask(np.floor(w[None]/H))[0]:
                        w=w+1e-7*(poly.mean(axis=0)-w)
                    dist=np.linalg.norm(p-w)
                    if dist<best and not self.cell_mask(np.floor(w[None]/H))[0]:
                        best,q=dist,w
        return best,q,closure



    def closest(self,points,*,tolerance_mm=.0004):
        field=self.field
        p=np.asarray(points,dtype=float).reshape(-1,3)
        self.stats['closest_batches']+=1
        self.stats['closest_sites']+=len(p)
        if not 2e-5<=tolerance_mm<=.001:
            raise ValueError('closest-boundary tolerance must be 0.02 to 1 micron')
        if not len(p):
            return p.copy(),np.empty(0),np.empty(0),np.empty(0,bool)
        return closest(self,p,tolerance_mm)

    def _crop_setup(self):
        field=self.field
        if not len(self.edited):
            self.crop=()
            return
        if not hasattr(field,'native_ijk'):
            # Exact-D0 fallback is used outside the block set. Imported
            # legacy or analytical fields may have a nonzero exterior face.
            codes=None
        else:
            codes=np.sort(_pack(np.asarray(field.native_ijk,dtype=np.int64)))
        blocks=[];lifts=[]
        for key,changed in self.edited.items():
            k=np.asarray(key); i=field._rows[key]
            lift=np.abs(field.values[i].astype(float)-field.base_values[i].astype(float))
            if codes is not None:
                if len(codes):
                    cc=_pack(k*16+_OFFSETS)
                    pos=np.minimum(np.searchsorted(codes,cc),len(codes)-1)
                    yes=codes[pos]==cc
                else:
                    yes=np.zeros(lift.shape,bool)
                corners=[yes[a:a+16,b:b+16,c:c+16] for a,b,c in B]
                delta_cells=changed & ~np.logical_and.reduce(corners)
                ids=np.argwhere(delta_cells)
                if len(ids):
                    at=ids[:,None,:]+B
                    blocks.append(k*16+ids)
                    lifts.append(lift[at[:,:,0],at[:,:,1],at[:,:,2]].max(1))
            for axis in range(3):
                for side in (-1,1):
                    adjacent=k.copy();adjacent[axis]+=side
                    if tuple(adjacent) in field._rows:continue
                    mask=lift.take(0 if side<0 else -1,axis=axis)>0.
                    if not np.any(mask):continue
                    for pair in np.argwhere(mask):
                        node=np.insert(pair,axis,0 if side<0 else 16)+k*16
                        neighbors=node-B
                        blocks.append(neighbors)
                        lifts.append(np.full(8,float(lift[tuple(node-k*16)])))
        if blocks:
            pts=np.vstack(blocks)
            val=np.concatenate(lifts)
            ids,inv=np.unique(pts,return_inverse=True,axis=0)
            gain=np.zeros(len(ids))
            np.maximum.at(gain,inv,val)
            self.crop=(ids,gain,cKDTree((ids+.5)*H))
        else:self.crop=()

    def ball_domain(self,centers,*,contacts=None):
        q=np.asarray(centers,dtype=float).reshape(-1,3)
        self.stats['sphere_guard_batches']+=1
        self.stats['spheres_checked']+=len(q)
        valid=np.isfinite(q).all(axis=1)
        p=None if contacts is None else np.asarray(contacts,dtype=float).reshape(-1,3)
        if p is not None:
            if len(p)!=len(q):raise ValueError('contact/ball size mismatch')
            valid &= np.isfinite(p).all(axis=1)
        if self.crop is None:self._crop_setup()
        n=len(q);cross=np.zeros(n,bool);max_lift=np.zeros(n);count=np.zeros(n,int)
        mode=np.full(n,'immutable_D0',dtype='<U18')
        j=np.flatnonzero(valid)
        if len(j) and self.brick_tree:
            near=self.brick_tree.query(q[j],distance_upper_bound=self.field.radius+16*H*np.sqrt(3)/2+1e-8)[0]<np.inf
            mode[j[near]]='local'
        if self.crop and len(j):
            cells,delta,tree=self.crop
            for samples,r in [(q,self.field.radius)]+([] if p is None else [(p,2*np.sqrt(3)*H)]):
                broad=tree.query(samples[j],distance_upper_bound=r+H*np.sqrt(3)/2+1e-9)[0]
                for site in j[np.isfinite(broad)]:
                    ids=np.asarray(tree.query_ball_point(samples[site],r+H*np.sqrt(3)/2+1e-9),int)
                    hit=ids[_box_distance(samples[site],cells[ids]*H,(cells[ids]+1)*H)<=r+1e-10]
                    if len(hit):
                        cross[site]=True;count[site]+=len(hit)
                        max_lift[site]=max(max_lift[site],delta[hit].max()*1000)
        mode[cross|~valid]='unresolved'
        return dict(protected=valid&~cross, nonzero_seam_intersections=cross,
                    mode=mode,critical_cell_hits=count,maximum_nodal_lift_um=max_lift,
                    nonzero_crop_cells=0 if not self.crop else len(self.crop[0]))

"""Closest points on the *evaluated* C0 field, with an independent distance bracket."""
import numpy as np

B=_CORNERS


def roots(field,seeds):
    """Use descent for a starting point, then certify a sign-changing segment."""

    batch=run(field,'certified_roots',seeds)
    if batch is None:return _host_roots(field,seeds)
    points,state=batch
    bad=state==2
    if bad.any():
        points[bad],state[bad]=_host_roots(field,seeds[bad])
    return points,state.astype(bool)

def _host_roots(field,seeds):
    x=seeds.copy()
    for _ in range(5):
        f=field.distance(x);g=field.gradient(x)
        x-=np.clip(f,-field.h,field.h)[:,None]*g/np.maximum((g*g).sum(1),1e-20)[:,None]
    g=field.gradient(x);n=g/np.maximum(np.linalg.norm(g,axis=1)[:,None],1e-20)
    size=1e-7
    a=x-n*size;b=x+n*size
    fa=field.distance(a);fb=field.distance(b)
    ok=(fa<=0)&(fb>=0)
    for _ in range(5):
        m=(a+b)*.5;neg=field.distance(m)<=0
        a[neg]=m[neg];b[~neg]=m[~neg]
    return (a+b)*.5,ok


def closest(index,p,tol):
    field=index.field
    if not hasattr(index,'blend_cells'):
        index.blend_cells=surface_cells(field,0.)
        from scipy.spatial import cKDTree
        index.blend_tree=cKDTree((index.blend_cells[0]+.5)*field.h)
    cells,v,b=index.blend_cells
    h=field.h
    d0=field.base_distance(p)
    if field.base_closest is not None:
        old=np.asarray(field.base_closest(p))
    elif hasattr(field.base,'signed_distance_and_closest'):
        old=field.base.signed_distance_and_closest(p)[1]
    else:
        n=field._base_grad(p)
        old=p-d0[:,None]*n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
    bd=np.abs(d0)
    base_ok=(np.abs(field.base_distance(old))<=1e-7)&(np.abs(np.linalg.norm(old-p,axis=1)-bd)<=1e-7)
    unchanged=base_ok & ~index.cell_mask(np.floor(old/h).astype(int))
    upper=np.where(unchanged, np.linalg.norm(old-p,axis=1)+1e-10,np.inf)
    foot=np.asarray(old).copy()
    if index.surface is not None:
        _,seed=index.surface.distance(p,tolerance_mm=tol/2,return_closest=True)
        for seeds in (seed,old):
            q,valid=roots(field,seeds)
            dist=np.linalg.norm(p-q,axis=1)+1.e-7
            take=valid&(dist<upper);upper[take]=dist[take];foot[take]=q[take]
    base_lower=bd.copy()
    active_rows=np.flatnonzero(~unchanged & (bd<upper-tol))
    if len(active_rows):
        from .reconstruction import source_mesh,complement,OriginalFacets
        if source_mesh(field) is not None:
            # The closest D0 foot may be swallowed. Build only the source
            # complement intersecting the active bricks plus the 2.2 mm halo.
            if not hasattr(index,'exact_source'):
                edits=np.vstack([np.argwhere(m)+16*np.asarray(k) for k,m in index.edited.items()])
                from .reconstruction import FacetIndex
                mesh=source_mesh(field)
                owner=getattr(field.base,'__self__',field)
                tree=getattr(owner,'_v4_facet_index',None)
                if tree is None:
                    tree=FacetIndex(mesh)
                    if hasattr(owner,'__dict__'):owner._v4_facet_index=tree
                facets=complement(field,edits,triangles=tree.query(np.asarray(list(index.edited)),2*field.radius+4*h))
                index.exact_source=OriginalFacets(facets) if len(facets) else None
            if index.exact_source is None:
                for j in active_rows:
                    if np.isfinite(upper[j]):
                        dist,point,lb=index._restricted_baseline(p[j],upper[j])
                        base_lower[j]=lb
                        if point is not None and dist<upper[j]:foot[j],upper[j]=point,dist+1e-9
            else:
                dd,qq=index.exact_source.query(p[active_rows])
                # An omitted face can only contribute outside the padded
                # brick union. Use the exact restricted CPU query when even
                # one point's upper sphere is not enclosed.
                keys=np.asarray(list(index.edited))
                from scipy.spatial import cKDTree
                pad=2*field.radius+4*h
                near=cKDTree((keys+.5)*16*h).query(p[active_rows],p=np.inf)[0]
                safe=(near+np.minimum(upper[active_rows],dd) <= pad+8*h-1.e-8)
                base_lower[active_rows[safe]]=dd[safe]-1.e-9
                for jj in np.flatnonzero(~safe):
                    j=active_rows[jj]
                    dist,point,lb=index._restricted_baseline(p[j],min(upper[j],dd[jj]))
                    base_lower[j]=lb
                    if point is not None and dist<dd[jj]:dd[jj],qq[jj]=dist,point
                take=(dd<upper[active_rows]) & (np.abs(field.distance(qq))<1.e-7)
                i=active_rows[take];upper[i]=dd[take]+1e-9;foot[i]=qq[take]
    # Lower bound all possible zeros, including transition cells with no nodal sign change.
    # Bound exhaustion leaves a measurable gap; such a center cannot release a pose.
    out=upper.copy()
    xyz=cells*h
    floor=np.where(d0<0,bd,0.)
    finite=np.isfinite(upper)
    out[~finite]=0.
    work=np.flatnonzero(finite&(upper-floor>tol))
    out[finite]=np.maximum(0.,np.minimum(floor[finite],upper[finite])-1e-9)
    for first in range(0,len(work),64):
        sites=work[first:first+64]
        trial_cells=[]
        neighbors=index.blend_tree.query_ball_point(p[sites],upper[sites]+np.sqrt(3)*h/2+1e-9)
        for i,rows in zip(sites,neighbors):
            rows=np.asarray(rows,int)
            sep=np.maximum(np.maximum(xyz[rows]-p[i],p[i]-xyz[rows]-h),0.)
            trial_cells.append(rows[np.sum(sep**2,axis=1)<(upper[i]-tol)**2])
        ids=np.concatenate(trial_cells)
        owner=np.repeat(sites,[len(k) for k in trial_cells])
        lo=xyz[ids];side=h
        remaining=np.full(len(p),np.inf)
        for level in range(15):
            if not len(ids):break
            sep=np.maximum(np.maximum(lo-p[owner],p[owner]-lo-side),0.)
            distances=np.linalg.norm(sep,axis=1)
            near=distances<upper[owner]-tol
            ids,lo,owner,distances=ids[near],lo[near],owner[near],distances[near]
            if not len(ids):break
            lower,higher=box_range(field,lo,side,v[ids],b[ids])
            possible=(lower<=0)&(higher>=0)
            ids,lo,owner,distances=ids[possible],lo[possible],owner[possible],distances[possible]
            if not len(ids):break
            trial=np.concatenate([k[np.argsort(distances[k])[:8]] for i in sites
                                  for k in [np.flatnonzero(owner==i)]])
            rr=owner[trial]
            seeds=np.clip(p[rr],lo[trial],lo[trial]+side)
            q,valid=roots(field,seeds)
            dd=np.linalg.norm(q-p[rr],axis=1)+1.e-7
            dd[~valid]=np.inf
            for i in np.unique(rr):
                group=np.flatnonzero(rr==i);j=group[np.argmin(dd[group])]
                if dd[j]<upper[i]:upper[i]=dd[j];foot[i]=q[j]
            cap=(np.bincount(owner,minlength=len(p))[owner]>16000)|(level==14)
            np.minimum.at(remaining,owner[cap],distances[cap])
            keep=(~cap)&(distances<upper[owner]-tol)
            side*=.5;lo=(lo[keep,None,:]+B*side).reshape(-1,3)
            ids=np.repeat(ids[keep],8);owner=np.repeat(owner[keep],8)
        lb=np.minimum(np.minimum(base_lower[sites],remaining[sites]),upper[sites]-tol)
        out[sites]=np.maximum(floor[sites],lb)-1e-9
    ok=np.isfinite(upper)&((upper-out)<=tol+5e-8)&(np.abs(field.distance(foot))<=.001)
    return foot,np.maximum(out,0),upper,ok
