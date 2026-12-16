"""Fixed-platform ball-centre and holder stop tables in millimetres.

Column keys are absolute integers, with world-space transverse position
dv*(ix*ex + iy*ey). Initial stops are immutable and are valid for this D0
and this supplied C0 surface only. The holder gap bound applies to that
input triangulation; its fidelity to continuous C0 is audited separately.
"""
import cg_native as _cg
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.spatial import cKDTree


def axis_frame(u):
    u = np.asarray(u, dtype=np.float64)
    if u.shape != (3,) or not np.isfinite(u).all() or abs(np.linalg.norm(u)-1) > 1e-10:
        raise ValueError("expected a finite unit axis")
    ex = np.cross(np.eye(3)[np.argmin(np.abs(u))], u)
    ex /= np.linalg.norm(ex)
    return np.stack((ex, np.cross(u, ex), u))


def _launch(module, name, count, args):
    if count:
        module.get_function(name)(((count+127)//128,), (128,), args)


class _ProjectedBVH:
    def __init__(self, vertices, faces):
        v = np.ascontiguousarray(vertices, dtype=np.float64)
        f = np.ascontiguousarray(faces, dtype=np.int32)
        if (v.ndim != 2 or v.shape[1:] != (3,) or not np.isfinite(v).all() or
                f.ndim != 2 or f.shape[1:] != (3,) or not len(f) or f.min() < 0 or f.max() >= len(v)):
            raise ValueError("invalid stop obstacle mesh")
        kdt = cKDTree(v[f].mean(axis=1), leafsize=8)
        topology, levels = [], []

        def visit(node):
            i = len(topology)
            topology.append(None)
            if node.level == len(levels):
                levels.append([])
            levels[node.level].append(i)
            left, right = -1, -1
            if node.split_dim >= 0:
                left, right = visit(node.lesser), visit(node.greater)
            topology[i] = (left, right, node.start_idx, node.end_idx)
            return i

        visit(kdt.tree)
        if len(levels) >= 48:
            raise ValueError("GPU stop BVH stack is insufficient")
        self.world = cp.asarray(v)
        self.projected = cp.empty_like(self.world)
        self.faces = cp.asarray(np.ascontiguousarray(f[kdt.indices]))
        self.nodes = cp.asarray(np.asarray(topology, dtype=np.int32))
        self.levels = [cp.asarray(rows, dtype=cp.int32) for rows in reversed(levels)]
        self.bounds = cp.empty((len(topology),5), dtype=cp.float64)
        self.center = (v.max(axis=0)+v.min(axis=0))*.5
        self.half_extent = v.ptp(axis=0)*.5
        self.roundoff = 128*np.finfo(float).eps*max(1., np.abs(v).max())

    def orient(self, module, frame_device):
        _launch(module, "project_vertices", len(self.world),
                (self.world, np.int32(len(self.world)), frame_device, self.projected))
        for level in self.levels:
            _launch(module, "refit_nodes", len(level),
                    (self.projected,self.faces,self.nodes,level,np.int32(len(level)),self.bounds))


class StopHeights:
    """One immutable platform, lazy preparation per axis and per-column memoization."""
    tile_size = 32

    def __init__(self, d_vertices, d_faces, c_vertices, c_faces, axes, dv=.025,
                 holder_radius=21., length=13., holder_tolerance=.005, raster_pitch=.05):
        if not (dv > 0 and raster_pitch > 0 and holder_radius > 0 and length >= 0 and
                0 <= holder_tolerance <= .010):
            raise ValueError("invalid stop settings")
        self.dv = float(dv)
        self.holder_radius, self.length = float(holder_radius), float(length)
        self.tolerance, self.pitch = float(holder_tolerance), float(raster_pitch)
        self.frames = np.array([axis_frame(u) for u in axes])
        self.device = cp.cuda.Device().id
        self._module = _cg.module('stop_heights')
        self._stock = _ProjectedBVH(d_vertices, d_faces)
        self._part = _ProjectedBVH(c_vertices, c_faces)
        self._axis = None
        self._tree = None
        self._cache = [{} for _ in self.frames]
        self.stats = dict(computed_columns=0, reused_column_requests=0,
                          axis_preparations=0, holder_exact_fallbacks=0,
                          holder_proxy_gap_mm=self.tolerance,
                          c0_continuous_proxy_error_bound_mm=None,
                          compute_seconds=0., prepare_seconds=0.)
    
    def _prepare(self, index):
        if self._axis == index:
            return
        tic = perf_counter()
        frame = self.frames[index]
        gpu_frame = cp.asarray(frame)
        self._stock.orient(self._module, gpu_frame)
        self._part.orient(self._module, gpu_frame)
        midpoint = frame[:2] @ self._part.center
        extent = np.abs(frame[:2]) @ self._part.half_extent
        low = np.floor((midpoint-extent)/self.pitch).astype(np.int64)-1
        high = np.ceil((midpoint+extent)/self.pitch).astype(np.int64)+1
        levels = int((high-low).max()-1).bit_length()
        if levels > 13:
            raise ValueError("holder raster exceeds complete quadtree range")
        width = 1 << levels
        base = (width*width-1)//3
        self._tree = cp.empty(base + width*width, dtype=cp.float64)
        self._tree[base:].fill(-cp.inf)
        x, y = low*self.pitch
        _launch(self._module, "raster_max_z", len(self._part.faces),
                (self._part.projected,self._part.faces,np.int32(len(self._part.faces)),
                 np.int32(width),np.float64(x),np.float64(y),np.float64(self.pitch),self._tree[base:]))
        for shift in range(1,levels+1):
            n = width >> shift
            _launch(self._module, "pyramid_reduce", n*n,
                    (self._tree,np.int32((n*n-1)//3),np.int32((4*n*n-1)//3),np.int32(n)))
        self._raster = np.int32(width),np.int32(levels),np.float64(x),np.float64(y),np.float64(self.pitch)
        self._axis = index
        cp.cuda.get_current_stream().synchronize()
        self.stats["axis_preparations"] += 1
        self.stats["prepare_seconds"] += perf_counter()-tic

    def parts_at(self, axis_id, xy, *, exact_holder=False):
        """Diagnostic evaluation at arbitrary transverse coordinates, no pixel rounding."""
        if not 0 <= axis_id < len(self.frames):
            raise IndexError("stop axis")
        xy = np.ascontiguousarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("expected finite (N,2) projected coordinates")
        if not len(xy):
            return np.empty(0), np.empty(0)
        with cp.cuda.Device(self.device):
            self._prepare(axis_id)
            count = np.int32(len(xy))
            queries = cp.asarray(xy)
            ball, holder = cp.empty(len(xy),cp.float64), cp.empty(len(xy),cp.float64)
            a, b = self._stock, self._part
            fallbacks = cp.zeros(1,cp.uint32)
            _launch(self._module, "highest_ray",count,
                    (queries,count,a.projected,a.faces,a.nodes,a.bounds,np.float64(a.roundoff),ball))
            _launch(self._module, "disk_tops",count,
                    (queries,count,b.projected,b.faces,b.nodes,b.bounds,self._tree,*self._raster,
                     np.float64(self.holder_radius),np.float64(self.length),np.float64(self.tolerance),
                     np.bool_(exact_holder),holder,fallbacks))
            self.stats["holder_exact_fallbacks"] += int(fallbacks.get()[0])
            return ball.get(), holder.get()

    def _blocks(self, spec):
        x,y,nx,ny = map(int,spec)
        if nx <= 0 or ny <= 0:
            raise ValueError("nonpositive stop rectangle extent")
        k = self.tile_size
        for ty in range(y//k,(y+ny-1)//k+1):
            for tx in range(x//k,(x+nx-1)//k+1):
                lx,hx = max(tx*k,x),min((tx+1)*k,x+nx)
                ly,hy = max(ty*k,y),min((ty+1)*k,y+ny)
                yield ((tx,ty), np.s_[ly-ty*k:hy-ty*k,lx-tx*k:hx-tx*k],
                       np.s_[ly-y:hy-y,lx-x:hx-x])

    def rectangles(self, axis_id, specs, capture_ball=False):
        """Return (ny,nx) stop arrays for global (ix0,iy0,nx,ny) rectangles.

        Overlap inside a batch or with earlier requests evaluates each column once.
        """
        tic = perf_counter()
        if not 0 <= axis_id < len(self.frames):
            raise IndexError("stop axis")
        specs = [tuple(map(int, spec)) for spec in specs]
        cache = self._cache[axis_id]
        todo = {}
        k = self.tile_size
        for spec in specs:
            for key,sl,_ in self._blocks(spec):
                if key not in cache:
                    cache[key] = np.full((k,k), np.nan)
                if key not in todo:
                    todo[key] = np.zeros((k,k), np.bool_)
                todo[key][sl] |= np.isnan(cache[key][sl])
        ball_blocks = {}
        requests = []
        work = []
        for key,mask in todo.items():
            rows,cols = np.nonzero(mask)
            if len(rows):
                requests.append(np.column_stack((cols+key[0]*k,rows+key[1]*k))*self.dv)
                work.append((key,rows,cols))
        added = sum(map(len,requests))
        if added:
            xy = np.concatenate(requests)
            values = np.empty(added)
            if capture_ball: ball_values=np.empty(added)
            for start in range(0,added,1048576):
                sl = slice(start,start+1048576)
                ball,holder = self.parts_at(axis_id,xy[sl])
                values[sl] = np.maximum(ball,holder)
                if capture_ball:ball_values[sl]=ball
            if np.isnan(values).any():
                raise FloatingPointError("undefined platform stop")
            start = 0
            for key,rows,cols in work:
                cache[key][rows,cols] = values[start:start+len(rows)]
                if capture_ball:
                    block=np.full((k,k),np.nan);block[rows,cols]=ball_values[start:start+len(rows)]
                    ball_blocks[key]=block
                start += len(rows)
        self.stats["computed_columns"] += added
        self.stats["reused_column_requests"] += sum(nx*ny for _,_,nx,ny in specs)-added
        result=[]
        for spec in specs:
            block=np.empty((spec[3],spec[2]),dtype=np.float64)
            if capture_ball: balls=np.empty_like(block)
            for key,sl,target in self._blocks(spec):
                block[target]=cache[key][sl]
                if capture_ball:balls[target]=ball_blocks[key][sl]
            if capture_ball and np.isnan(balls).any():
                raise RuntimeError("ball-only probe must accompany first construction of columns")
            result.append((block,balls) if capture_ball else block)
        self.stats["compute_seconds"] += perf_counter()-tic
        return result

    def rectangle(self, axis_id, ix0, iy0, nx, ny):
        return self.rectangles(axis_id, [(ix0,iy0,nx,ny)])[0]
