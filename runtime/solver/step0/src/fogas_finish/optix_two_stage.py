"""OptiX acceleration with double-precision solid and D-space certificates."""
import cg_native as _cg
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
from itertools import product
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
from numba import njit

from .config import CLEAR, COLLIDE
from .dual_shell import _BLOCK_CELLS, joint_penetration_shells


from .config import FROZEN_RUNTIME as _RUNTIME
_PACKAGE = '_d_space_optix_frozen_runtime'
_GRAY = np.int8(3)
_CHILD_SIGNS = np.asarray(list(product((-1.0, 1.0), repeat=3)))


@lru_cache(None)
def load_frozen_runtime_module(relative):
    """Load the original source and resolve its relative imports read-only."""
    if _PACKAGE not in sys.modules:
        pkg = types.ModuleType(_PACKAGE)
        pkg.__path__ = [str(_RUNTIME)]
        sys.modules[_PACKAGE] = pkg
    path = _RUNTIME / (relative + '.py')
    name = _PACKAGE + '.' + relative.replace('/', '.')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = bytecode
    return module


def _tool_components(cfg, mode, *, holder_only=False):
    if mode == 'nominal':
        starts = np.array([0., cfg.L])
        radii = np.array([cfg.R, cfg.H])
    elif mode == 'conservative':
        starts = np.array([0., cfg.L - cfg.delta_clear, cfg.far_shaft_start_mm])
        radii = np.array([
            cfg.R, cfg.H + cfg.delta_clear, cfg.R + cfg.delta_clear,
        ])
    else:
        raise ValueError('tool mode must be nominal or conservative')
    return (starts[1:2], radii[1:2]) if holder_only else (starts, radii)


def tool_field(points, centers, axes, cfg, mode='nominal'):
    """1-Lipschitz tool field, negative only in strict withdrawal volume."""
    starts, radii = _tool_components(cfg, mode)
    rel = np.asarray(points, dtype=np.float64) - centers
    axial = np.sum(rel * axes, axis=-1)
    radial = np.linalg.norm(rel - axial[..., None] * axes, axis=-1)
    return np.minimum.reduce([np.maximum(radial - radius, start - axial) for start, radius in zip(starts, radii)])


def _project_into_tool(points, centers, axes, starts, radii):
    """Generate a witness candidate strictly inside a withdrawal component."""
    relative = points - centers
    axial = np.sum(relative * axes, axis=-1)
    radial = relative - axial[..., None] * axes
    length = np.linalg.norm(radial, axis=-1)
    gap = 1e-7
    costs = [(np.maximum(0., start + gap - axial) ** 2 + np.maximum(0., length - radius + gap) ** 2)
             for start, radius in zip(starts, radii)]
    part = np.argmin(costs, axis=0)
    height = np.maximum(axial, starts[part] + gap)
    ratio = np.minimum(1., (radii[part] - gap) / np.maximum(length, np.finfo(np.float64).tiny))
    return centers + height[..., None] * axes + ratio[..., None] * radial


def withdrawal_aabb(centres, axes, workpiece_bounds, cfg, mode='nominal'):
    """Cartesian enclosure of all possible intersections with a bounded box."""
    centres = np.asarray(centres, dtype=np.float64)
    axes = np.asarray(axes, dtype=np.float64)
    lower, upper = np.asarray(workpiece_bounds, dtype=np.float64)
    apex = np.where(axes >= 0, upper, lower)
    stop = np.sum((apex - centres) * axes, axis=-1)
    starts, radii = _tool_components(cfg, mode)
    candidates_lo = []
    candidates_hi = []
    for start, radius in zip(starts, radii):
        begin = centres + start * axes
        end = centres + stop[..., None] * axes
        reach = radius * np.sqrt(np.maximum(0, 1 - axes * axes))
        candidates_lo.append(np.where(stop[..., None] >= start, np.minimum(begin, end) - reach, np.inf))
        candidates_hi.append(np.where(stop[..., None] >= start, np.maximum(begin, end) + reach, -np.inf))
    return np.maximum(lower, np.minimum.reduce(candidates_lo)), np.minimum(upper, np.maximum.reduce(candidates_hi))


@njit(cache=False)
def _bvh_arrays(lo, hi, centers, leaf_size=8):
    """Same median split contract as the frozen float64 solid BVH."""
    n = len(lo)
    ids = np.arange(n, dtype=np.int32)
    size = 2 * n
    lows = np.empty((size, 3))
    highs = np.empty((size, 3))
    left = np.full(size, -1, np.int32)
    right = np.full(size, -1, np.int32)
    starts = np.zeros(size, np.int32)
    counts = np.zeros(size, np.int32)
    stack = np.empty((64, 3), np.int64)
    stack[0] = 0, n, 0
    top, used = 1, 1
    while top:
        top -= 1
        begin, end, node = stack[top]
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        span_lo = np.full(3, np.inf)
        span_hi = np.full(3, -np.inf)
        for row in range(begin, end):
            t = ids[row]
            for k in range(3):
                low[k] = min(low[k], lo[t, k])
                high[k] = max(high[k], hi[t, k])
                span_lo[k] = min(span_lo[k], centers[t, k])
                span_hi[k] = max(span_hi[k], centers[t, k])
        for k in range(3):
            lows[node, k] = np.nextafter(low[k], -np.inf)
            highs[node, k] = np.nextafter(high[k], np.inf)
        starts[node] = begin
        counts[node] = end - begin
        if end - begin <= leaf_size:
            continue
        axis = np.argmax(span_hi - span_lo)
        mid = (begin + end) // 2
        i, j = begin, end - 1
        while i < j:
            pivot = centers[ids[(i + j) // 2], axis]
            a, b = i, j
            while a <= b:
                while centers[ids[a], axis] < pivot:
                    a += 1
                while centers[ids[b], axis] > pivot:
                    b -= 1
                if a <= b:
                    ids[a], ids[b] = ids[b], ids[a]
                    a, b = a + 1, b - 1
            if mid <= b:
                j = b
            elif mid >= a:
                i = a
            else:
                break
        counts[node] = 0
        left[node] = used
        right[node] = used + 1
        stack[top] = mid, end, used + 1
        stack[top + 1] = begin, mid, used
        top += 2
        used += 2
    return ids, lows[:used], highs[:used], left[:used], right[:used], starts[:used], counts[:used]


@lru_cache(None)
def _solid_kernel():
    return _cg.kernel('solid_margin', 'solid_query')


@lru_cache(None)
def _shadow_kernel():
    return _cg.kernel('shadow','erosion_shadow_clear')


_D_RAY_NEAR_SLOTS = 16


@lru_cache(None)
def _d_ray_kernel():
    return _cg.kernel('shaft_ray','erosion_shaft_ray_clear')


def _origin_on_outward_side(triangle, q):
    values = [float(x).as_integer_ratio() for point in (*triangle, q) for x in point]
    # All denominators are powers of two. Use a common denominator to
    # evaluate the orientation sign with exact integer operations.
    denom = max(k for _, k in values)
    a, b, c, p = (tuple(n * (denom // d) for n, d in values[i:i+3])
                  for i in (0, 3, 6, 9))
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    ap = tuple(y - x for x, y in zip(a, p))
    return sum(ap[i] * (ab[j] * ac[k] - ab[k] * ac[j])
               for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))) >= 0


_INCIDENT_DISTANCE_MM = 1e-11
_MAX_RAY_STEP_MM = 1e-4
_INCIDENT_SLOTS = 64


@lru_cache(None)
def _stepped_shaft_module():
    return _cg.module('stepped')


def _dyadic_points(points):
    ratios = [float(value).as_integer_ratio() for point in points for value in point]
    denom = max(d for _, d in ratios)
    return [tuple(n * (denom // d) for n, d in ratios[i:i + 3])
            for i in range(0, len(ratios), 3)], denom


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return tuple(a[j] * b[k] - a[k] * b[j] for j, k in ((1, 2), (2, 0), (0, 1)))


def _inside_closed_triangle(point_num, point_den, vertices, n):
    return all(_dot(n, _cross(_sub(b, a), tuple(x - point_den * y
                                                for x, y in zip(point_num, a)))) >= 0
               for a, b in zip(vertices, vertices[1:] + vertices[:1]))


def _local_face_geometry(triangle, q):
    points, denom = _dyadic_points((*triangle, q))
    vertices, p = points[:3], points[3]
    a, b, c = vertices
    n = _cross(_sub(b, a), _sub(c, a))
    n2 = _dot(n, n)
    if not n2:
        return None
    side = _dot(n, _sub(p, a))
    nearest = tuple(x * n2 - y * side for x, y in zip(p, n))
    if _inside_closed_triangle(nearest, n2, vertices, n):
        distance2 = Fraction(side * side, n2)
    else:
        distances = []
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            r, e = _sub(p, a), _sub(b, a)
            proj = _dot(r, e)
            e2 = _dot(e, e)
            if proj <= 0:
                distances.append(Fraction(_dot(r, r)))
            elif proj >= e2:
                end = _sub(p, b)
                distances.append(Fraction(_dot(end, end)))
            else:
                distances.append(Fraction(_dot(r, r) * e2 - proj * proj, e2))
        distance2 = min(distances)
    return vertices, p, n, side, distance2 / (denom * denom)


def _local_face_misses_ray(face, direction):
    vertices, q, n, side = face
    slope = _dot(n, direction)
    if slope == 0:
        return side != 0    # A coplanar positive ray stays uncertified.
    numerator = -side if slope > 0 else side
    if numerator <= 0:
        return True         # Even an exact origin hit is excluded for t > 0.
    denom = abs(slope)
    hit = tuple(x * denom + u * numerator for x, u in zip(q, direction))
    return not _inside_closed_triangle(hit, denom, vertices, n)


def _sqrt_lower_ratio(squared):
    """A binary64 square-root lower bound checked with exact arithmetic."""
    estimate = math.sqrt(float(squared))
    lower = Fraction.from_float(estimate)
    while lower * lower > squared:
        estimate = float(np.nextafter(estimate, 0.))
        lower = Fraction.from_float(estimate)
    return lower


def _disk_covers_shaft_prefix(triangle, q, u, radius, step, guard):
    """Certify the physical shaft prefix using a disk in an actual D face.

    The disk is centered at the exact orthogonal projection of q onto this
    face's plane. Its perimeter stays inside the triangle by the exact edge
    distances. This excludes erosion material around the initial shaft, even
    if the centerline starts microscopically inside D and crosses its face.
    """
    points, coord_scale = _dyadic_points((*triangle, q))
    direction, axis_scale = _dyadic_points((u,))
    a, b, c, origin = points
    normal = _cross(_sub(b, a), _sub(c, a))
    n2 = _dot(normal, normal)
    u2 = _dot(direction[0], direction[0])
    if not n2 or not u2:
        return False

    edge_distances = []
    for first, last in ((a, b), (b, c), (c, a)):
        edge = _sub(last, first)
        inward = _dot(_cross(normal, edge), _sub(origin, first))
        if inward <= 0:
            return False  # No interior disk at an exterior/edge projection.
        edge_distances.append(Fraction(inward * inward, n2 * _dot(edge, edge) * coord_scale**2))
    rho = _sqrt_lower_ratio(min(edge_distances))
    gamma = _sqrt_lower_ratio(Fraction(_dot(normal, direction[0])**2, n2 * u2))
    R = Fraction.from_float(float(radius))
    disk = min(rho / 2, R * gamma / 8)
    benefit = disk * R * gamma
    margin = disk * gamma / 32 - Fraction.from_float(float(guard))
    if margin <= 0.:
        return False
    offset2 = Fraction(_dot(normal, _sub(origin, a))**2, n2 * coord_scale**2)
    span2 = Fraction.from_float(float(step))**2 * Fraction(u2, axis_scale**2)
    # For r perpendicular to u with R/2 < |r| < R, the tangential
    # projection of r onto the face has length at least R*gamma/2. The
    # step and origin bounds leave R*gamma/4, enough to move a distance
    # disk inside the face and reduce squared distance below R^2.
    return (offset2 < margin**2 and span2 <= (R * gamma / 8)**2
            and span2 <= benefit / 16 and span2 <= (R / 4)**2)


@njit(cache=False)
def _ray_overlaps_box(o, u, lo, hi, pad):
    near, far = 0., np.inf
    for k in range(3):
        if u[k] == 0.:
            if o[k] < lo[k]-pad or o[k] > hi[k]+pad:
                return False
        else:
            a = (lo[k]-pad-o[k])/u[k]
            b = (hi[k]+pad-o[k])/u[k]
            near = max(near, np.nextafter(min(a, b), -np.inf))
            far = min(far, np.nextafter(max(a, b), np.inf))
    return far >= near


@njit(cache=False)
def _closed_ray_candidates(o, u, pad, perm, lows, highs, left, right, begin, count):
    faces = []
    stack = [0]
    while stack:
        node = stack.pop()
        if not _ray_overlaps_box(o, u, lows[node], highs[node], pad):
            continue
        if count[node]:
            for i in range(begin[node], begin[node]+count[node]):
                faces.append(perm[i])
        else:
            stack.append(left[node])
            stack.append(right[node])
    return faces


def _exact_positive_hit(vertices, o, u):
    """Closed triangle intersection on the positive ray, including coplanar spans."""
    a, b, c = vertices
    n = _cross(_sub(b, a), _sub(c, a))
    side, slope = _dot(n, _sub(o, a)), _dot(n, u)
    if not slope and side:
        return None
    edges = [(v, _cross(n, _sub(w, v))) for v, w in ((a,b), (b,c), (c,a))]
    if slope:
        t = Fraction(-side, slope)
        if t <= 0:
            return None
        signs = [_dot(m, _sub(o, v))*t.denominator + _dot(m, u)*t.numerator for v,m in edges]
        if min(signs) < 0:
            return None
        return ('cross' if min(signs) > 0 else 'edge', t, t)
    start, end = Fraction(0), None
    for v, m in edges:
        height, growth = _dot(m, _sub(o,v)), _dot(m,u)
        if not growth:
            if height < 0:
                return None
        elif growth > 0:
            start = max(start, Fraction(-height, growth))
        else:
            cap = Fraction(-height, growth)
            end = cap if end is None else min(cap, end)
    if end is None or end < start or end <= 0:
        return None
    return 'coplanar', start, end


def _exterior_ray(triangles, tree, q, u, pad):
    """Prove that no open interval of the ray lies inside the bounded solid."""
    pad = max(pad, 4096*np.finfo(float).eps*np.max(np.abs(q)))
    hits = []
    for face in _closed_ray_candidates(q, u, pad, *tree):
        points, _ = _dyadic_points((*triangles[face], q, u))
        hit = _exact_positive_hit(points[:3], points[3], points[4])
        if hit:
            if hit[0] == 'cross':
                return False
            hits.append(hit)
    if not hits:
        return True
    cuts = sorted({Fraction(0)} | {t for _, start, end in hits for t in (start, end)})
    for start, end in zip(cuts, cuts[1:]):
        t = (start+end)/2
        if any(kind=='coplanar' and a <= t <= b for kind,a,b in hits):
            continue
        # The rational midpoint is used in the parity predicate. The rounded
        # version is used only to select a conservative superset of BVH leaves.
        midpoint = q + float(t)*u
        for direction in ((.817123,.345671,.654329), (.197731,.731113,.494039), (.321737,.478739,.702137)):
            v = np.asarray(direction)
            crossings = 0
            for face in _closed_ray_candidates(midpoint, v, pad, *tree):
                points, _ = _dyadic_points((*triangles[face], q, u, v))
                a,b,c,o,ray,probe = points
                vertices = [tuple(y*t.denominator for y in row) for row in (a,b,c)]
                origin = tuple(y*t.denominator+z*t.numerator for y,z in zip(o,ray))
                direction_int = tuple(y*t.denominator for y in probe)
                event = _exact_positive_hit(vertices, origin, direction_int)
                if event:
                    if event[0] != 'cross':
                        break
                    crossings += 1
            else:
                if crossings % 2:
                    return False
                break
        else:
            return False
    return True


class _ErosionShadow:
    """Sufficient D-space clearance certificate for C eroded by a radius R."""

    def __init__(self, query, cfg):
        import cupy as cp

        self.query = query
        self.cfg = cfg
        self.cp = cp
        self.guard = 4096 * np.finfo(np.float64).eps * max(1., np.abs(query.V).max(), cfg.H, cfg.L)
        triangles = query.V[query.F]
        lo, hi = triangles.min(axis=1), triangles.max(axis=1)
        order, *tree = _bvh_arrays(lo, hi, (lo + hi) * .5)
        self.arrays = [cp.asarray(np.ascontiguousarray(x)) for x in (triangles[order], *tree)]
        self.face_ids = cp.asarray(order)
        self._ray_tree = (order, *tree)
        self._triangles = triangles
        self.kernel = _shadow_kernel()
        self._local_face_cache = {}

    def _convex_ray_clear(self, q, u, mode):
        """Fast certificate using strictly outgoing local supporting faces."""
        cp, cfg = self.cp, self.cfg
        if not len(q):
            return np.empty(0, dtype=bool), 0
        out = cp.empty((len(q), _D_RAY_NEAR_SLOTS + 1), dtype=cp.int32)
        far = cfg.delta_clear if mode == 'conservative' else 0.
        _d_ray_kernel()(((len(q) + 127) // 128,), (128,), (
            *self.arrays, self.face_ids, cp.asarray(q), cp.asarray(u), np.int32(len(q)),
            np.float64(far), np.float64(cfg.far_shaft_start_mm), np.float64(self.guard), out,
        ))
        candidate = out.get()
        clear = candidate[:, 0] >= 0
        filtered = np.flatnonzero(candidate[:, 0] > 0)
        for i in filtered:
            faces = self.query.F[candidate[i, 1:1 + candidate[i, 0]]]
            clear[i] = all(_origin_on_outward_side(tri, q[i]) for tri in self.query.V[faces])
        # A penetrating nominal shaft point has an axis foot in int(D).
        # The whole positive ray would then have to meet D's boundary on
        # retreat. The conservative far shaft has a second certificate:
        # radial translation by less than R puts a point in the delta-radius
        # far cylinder inside D, whose positive retreat is also obstructed.
        return clear, len(filtered)

    def _local_geometry(self, q, candidates):
        key = q.tobytes()
        cached = self._local_face_cache.get(key)
        if cached is not None:
            return cached
        local = []
        radius = 4 * _MAX_RAY_STEP_MM
        incident2 = Fraction.from_float(_INCIDENT_DISTANCE_MM) ** 2
        for face in self.query.V[self.query.F[candidates]]:
            info = _local_face_geometry(face, q)
            if info is None:
                return [], 0.
            *plane, distance2 = info
            if distance2 <= incident2:
                local.append(tuple(plane))
            else:
                # Round the exact distance downward, including conversion to
                # binary64 and square root. Any uncollected face is farther
                # away than the initial radius cap by the BVH's padded AABBs.
                lower = np.nextafter(math.sqrt(float(distance2)) * (1. - 8*np.finfo(float).eps), 0.)
                radius = min(radius, lower)
        if len(self._local_face_cache) >= 131_072:
            self._local_face_cache.clear()
        self._local_face_cache[key] = local, radius
        return local, radius

    def _stepped_shaft_clear(self, q, u, mode):
        """Use an exterior step, with exact closure checks on its origin faces."""
        cp, cfg = self.cp, self.cfg
        self.last_step_counts = dict(stepped_poses=len(q), stepped_local_passes=0,
                                     stepped_outside_passes=0, stepped_clears=0,
                                     stepped_disk_attempts=0, stepped_disk_prefix_passes=0,
                                     stepped_disk_clears=0)
        clear = np.zeros(len(q), dtype=bool)
        if not len(q):
            return clear
        module = _stepped_shaft_module()
        gather = module.get_function('shaft_local_faces')
        candidates = cp.empty((len(q), _INCIDENT_SLOTS + 1), dtype=cp.int32)
        gather(((len(q) + 127)//128,), (128,), (
            *self.arrays, self.face_ids, cp.asarray(q), np.int32(len(q)),
            np.float64(4*_MAX_RAY_STEP_MM + 64*self.guard), candidates,
        ))
        faces = candidates.get()
        step = np.zeros(len(q), dtype=np.float64)
        needs_disk = np.zeros(len(q), dtype=bool)
        for i in np.flatnonzero(faces[:, 0] > 0):
            local, radius = self._local_geometry(q[i], faces[i, 1:1 + faces[i, 0]])
            if not local or radius <= 1e-8:
                continue
            direction = _dyadic_points((u[i],))[0][0]
            # Distance alone does not make an origin face incident. Even a
            # nearly incident face needs a dyadic no-hit proof before being
            # excluded from the radius. Exact edge/vertex boundary hits are
            # counted whenever their ray parameter is strictly positive.
            needs_disk[i] = not all(_local_face_misses_ray(face, direction) for face in local)
            step[i] = min(.25 * radius, _MAX_RAY_STEP_MM)
        local = np.flatnonzero(step > 0.)
        self.last_step_counts['stepped_local_passes'] = int((~needs_disk[local]).sum())
        if not len(local):
            return clear
        shifted = q[local] + step[local, None] * u[local]
        exterior = self.query.signed_distance(shifted) > 1e-7 + self.guard
        disk_rows = np.flatnonzero(exterior & needs_disk[local])
        self.last_step_counts['stepped_disk_attempts'] = len(disk_rows)
        if len(disk_rows):
            ids = local[disk_rows]
            # The distance query identifies a face only. All metric and
            # supporting-face tests in the certificate use its input vertices.
            _, _, near = self.query.signed_distance_and_closest(q[ids])
            exact = np.zeros(len(ids), dtype=bool)
            for j in np.flatnonzero(near >= 0):
                i = ids[j]
                tri = self.query.V[self.query.F[near[j]]]
                exact[j] = _disk_covers_shaft_prefix(tri, q[i], u[i], cfg.R, step[i], self.guard)
            exterior[disk_rows] = exact
            self.last_step_counts['stepped_disk_prefix_passes'] = int(exact.sum())
            self.last_step_counts['stepped_local_passes'] += int(exact.sum())
        active = local[exterior]
        self.last_step_counts['stepped_outside_passes'] = len(active)
        if not len(active):
            return clear
        out = cp.empty(len(active), dtype=cp.uint8)
        far = cfg.delta_clear if mode == 'conservative' else 0.
        tail = module.get_function('stepped_shaft_tail_clear')
        tail(((len(active) + 127)//128,), (128,), (
            *self.arrays, cp.asarray(shifted[exterior]), cp.asarray(u[active]), cp.asarray(step[active]),
            np.int32(len(active)), np.float64(far), np.float64(cfg.far_shaft_start_mm),
            np.float64(self.guard), out,
        ))
        clear[active] = out.get().astype(bool)
        self.last_step_counts['stepped_clears'] = int(clear.sum())
        self.last_step_counts['stepped_disk_clears'] = int((clear & needs_disk).sum())
        return clear

    def shaft_ray_clear(self, q, u, mode):
        """Certify the nominal shaft and, in construction, its far margin."""
        clear, filtered = self._convex_ray_clear(q, u, mode)
        unresolved = np.flatnonzero(~clear)
        clear[unresolved] = self._stepped_shaft_clear(q[unresolved], u[unresolved], mode)
        return clear, filtered

    def exact_exterior_rays(self, q, u):
        passed = np.zeros(len(q), dtype=bool)
        # A negative sample can only decline this fast path. The positive
        # verdict always uses rational predicates on the original ray.
        steps = np.array([1e-5, .001, .05, .5, 1.7, 4., 12., 25.])
        samples = q[:, None, :] + steps[None,:,None]*u[:,None,:]
        signed = self.query.signed_distance(samples.reshape(-1,3)).reshape(len(q), -1)
        for i in np.flatnonzero(np.min(signed, axis=1) >= -self.guard):
            passed[i] = _exterior_ray(self._triangles, self._ray_tree, q[i], u[i], self.guard)
        return passed

    def clear(self, q, u, mode):
        cp = self.cp
        cfg = self.cfg
        _, nearest, faces = self.query.signed_distance_and_closest(q)
        tri = self.query.V[self.query.F[faces]]
        edges = tri[:, [1, 2, 0]] - tri
        normal = np.cross(edges[:, 0], -edges[:, 2])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
        inward = np.cross(normal[:, None, :], edges)
        inward /= np.maximum(np.linalg.norm(inward, axis=2)[:, :, None], 1e-30)
        rho = np.sum(inward * (nearest[:, None, :] - tri), axis=2).min(axis=1) - self.guard
        gamma = np.abs(np.sum(normal * u, axis=1)) - self.guard
        E = np.linalg.norm(q - nearest, axis=1) + self.guard
        b = np.maximum(0., np.minimum(rho / 2, cfg.R * gamma / 8))
        benefit = b * cfg.R * gamma
        prefix = np.minimum.reduce((cfg.R * gamma / 8, np.sqrt(np.maximum(0., benefit) / 16),
                                    np.full(len(q), cfg.R / 4)))
        # For axial distance a in [0, prefix], any shaft point x closer
        # radially than R also has distance < R to a point of the inscribed
        # D-face disk. For ||r|| < R/2 the disk centre suffices. Otherwise
        # its projected tangential displacement is >= R*gamma/4 and moving
        # distance b along it decreases squared distance by >= 3/8 benefit.
        possible = np.flatnonzero((prefix > 64 * self.guard) & (4 * cfg.R * E < benefit / 8))
        clear = np.zeros(len(q), dtype=bool)
        if not len(possible):
            return clear
        margin = cfg.delta_clear if mode == 'conservative' else 0.
        out = cp.empty(len(possible), dtype=cp.uint8)
        self.kernel(((len(possible) + 127) // 128,), (128,), (
            *self.arrays, cp.asarray(q[possible]), cp.asarray(u[possible]),
            cp.asarray(prefix[possible] - self.guard), np.int32(len(possible)),
            np.float64(cfg.L - margin), np.float64(cfg.H + margin - cfg.R),
            np.float64(margin), np.float64(cfg.far_shaft_start_mm), np.float64(self.guard), out,
        ))
        # Beyond the prefix, a penetrating shaft point would put its axis
        # foot into int(D). A penetrating holder or expanded shaft point
        # would likewise put an R-shorter radial point in int(D). Exiting D
        # on the same unbounded cylinder would then hit its boundary.
        clear[possible] = out.get().astype(bool)
        return clear


class _StageScene:
    """Reuse frozen native OptiX hit hints and the solid CUDA triangle oracle."""

    def __init__(self, vertices, faces, cfg, axes=None):
        import cupy as cp

        started = time.perf_counter()
        self.cfg = cfg
        self.cp = cp
        self.axes = axes
        self.optix = None
        self.wall_seconds = 0.0
        self.traces = 0
        self.vertex_count = len(vertices)
        if not len(faces):
            self.build_seconds = 0.0
            return
        vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        faces = np.ascontiguousarray(faces, dtype=np.int32)
        geometry = load_frozen_runtime_module('tool_geometry')
        physical = load_frozen_runtime_module('physical_parameters')
        parameters = physical._derive_settings(radius_mm=cfg.R, tool_length_mm=cfg.L, scale=1.0)
        tool = geometry.ToolGeometry(config=parameters)
        default_axes, offsets = tool.axes_offsets()
        unit_axes = default_axes / np.linalg.norm(default_axes, axis=1)[:, None]
        if axes is None:
            self.axes = unit_axes
        self.native_choices = self.axes.shape == unit_axes.shape and np.allclose(self.axes, unit_axes, rtol=0, atol=2e-7)
        optix_class = load_frozen_runtime_module('optix/optix_backend').OptixScene
        self.optix = optix_class(vertices, faces, offsets, unit_axes)
        triangles = vertices[faces]
        lo, hi = triangles.min(axis=1), triangles.max(axis=1)
        order, *tree = _bvh_arrays(lo, hi, (lo + hi) * .5)
        inverse = np.empty(len(order), dtype=np.int32)
        inverse[order] = np.arange(len(order), dtype=np.int32)
        self.arrays = [cp.asarray(np.ascontiguousarray(x)) for x in (triangles[order], order, *tree)]
        self.inverse = cp.asarray(inverse)
        self.kernel = _solid_kernel()
        self.guard = 4096 * np.finfo(np.float64).eps * max(1., np.abs(vertices).max(), cfg.H, cfg.L)
        self.build_seconds = time.perf_counter() - started

    def _solid(self, q, axes, margin, hit_faces=None, *, holder_only=False):
        cp = self.cp
        count = len(q)
        if hit_faces is None:
            hits = cp.full(count, -1, dtype=cp.int32)
        else:
            hits = cp.asarray(hit_faces, dtype=cp.int32)
        out = [cp.empty(count, cp.int32) for _ in range(3)]
        out += [cp.empty((count, 3), cp.float64), cp.empty(count, cp.float64)]
        out += [cp.empty(count, cp.int32) for _ in range(2)]
        self.kernel(((count + 127) // 128,), (128,), (
            *self.arrays, cp.asarray(q), cp.asarray(axes), hits, self.inverse,
            np.int32(count), np.int32(hit_faces is not None), np.float64(self.cfg.R), np.float64(self.cfg.L),
            np.float64(self.cfg.H), np.float64(margin), np.float64(self.cfg.far_shaft_start_mm),
            np.float64(self.guard), np.int32(holder_only), *out,
        ))
        keys = ('status', 'face', 'component', 'witness', 'depth', 'node_visits', 'triangle_tests')
        return dict(zip(keys, (v.get() for v in out)))

    def query(self, centres, choices, mode='nominal', *, holder_only=False, _include_probe=False):
        started = time.perf_counter()
        q = np.ascontiguousarray(centres, dtype=np.float64)
        choices = np.asarray(choices, dtype=np.int32)
        n = len(q)
        out = dict(status=np.zeros(n, np.int32), face=np.full(n, -1, np.int32),
                   component=np.full(n, -1, np.int32), witness=np.full((n, 3), np.nan), depth=np.zeros(n),
                   node_visits=np.zeros(n, np.int32), triangle_tests=np.zeros(n, np.int32))
        if n and self.optix is not None:
            axes = self.axes[choices]
            margin = self.cfg.delta_clear if mode == 'conservative' else 0.
            if holder_only:
                out = self._solid(q, axes, margin, holder_only=True)
            else:
                if self.native_choices:
                    hints = self.optix.query(q, choices)
                else:
                    hints = self.optix.query(q, directions=axes)
                hit = np.flatnonzero(~hints['direction_clear'])
                if len(hit):
                    direct = self._solid(q[hit], axes[hit], margin, hints['records']['primitive'][hit])
                    for key, value in direct.items():
                        out[key][hit] = value
                rest = np.flatnonzero(out['status'] != COLLIDE)
                if len(rest):
                    complete = self._solid(q[rest], axes[rest], margin)
                    for key, value in complete.items():
                        out[key][rest] = value
                self.traces += n
        raw = out['status']
        out['clear'] = raw == CLEAR
        out['geometric_collision'] = (raw == COLLIDE) & np.isfinite(out['witness']).all(axis=1)
        out['numeric_collapsed'] = ~out['clear'] & ~out['geometric_collision']
        if _include_probe:
            out['probe_point'] = out['witness'].copy()
        out['status'] = np.where(out['clear'], CLEAR, COLLIDE).astype(np.int8)
        out['witness'][~out['geometric_collision']] = np.nan
        out['face'][~out['geometric_collision']] = -1
        self.wall_seconds += time.perf_counter() - started
        return out

    def close(self):
        if self.optix is not None:
            self.optix.close()
            self.optix = None


def open_nominal_scene(vertices_mm, faces, cfg, axes=None):
    """Frozen nominal full-solid triangle queries, with millimetre I/O."""
    return _StageScene(vertices_mm, faces, cfg, axes)


def _outer_retreat_surface(mesh, z_m):
    """Retain exactly the part of an outer boundary on or above the fixture."""
    vertices, faces = mesh.vertices, mesh.faces
    if not len(faces):
        return vertices, faces, np.empty(0, dtype=np.int64)
    above = vertices[faces, 2] >= z_m
    complete = np.all(above, axis=1)
    retained = np.flatnonzero(complete)
    crossing = np.flatnonzero(np.any(above, axis=1) & ~complete)
    points, pieces, origins = [], [], []
    for original, triangle in zip(crossing, vertices[faces[crossing]]):
        polygon = []
        for a, b in zip(triangle, triangle[[1, 2, 0]]):
            if a[2] >= z_m:
                polygon.append(a)
            if (a[2] > z_m > b[2]) or (b[2] > z_m > a[2]):
                intersection = a + (b - a) * ((z_m - a[2]) / (b[2] - a[2]))
                intersection[2] = z_m
                polygon.append(intersection)
        if len(polygon) >= 3:
            start = len(vertices) + len(points)
            points.extend(polygon)
            pieces.extend((start, start + i - 1, start + i) for i in range(2, len(polygon)))
            origins.extend([original] * (len(polygon) - 2))
    if not pieces:
        return vertices, faces[retained], retained
    return np.vstack((vertices, points)), np.vstack((faces[retained], pieces)), np.r_[retained, origins]


@njit(cache=False)
def _candidate_tiles(q, u, starts, radii, guard, ids, lows, highs, left, right, begin, count):
    stack = np.empty(64, np.int64)
    stack[0] = 0
    top = 1
    output = np.empty(len(ids), np.int32)
    n = 0
    while top:
        top -= 1
        node = stack[top]
        d = (lows[node] + highs[node]) * .5 - q
        half = (highs[node] - lows[node]) * .5
        reach = np.sqrt(np.sum(half * half)) + guard
        axial = np.sum(d * u)
        radial = np.sqrt(np.sum((d - axial * u) ** 2))
        possible = False
        for k in range(len(starts)):
            if max(radial - radii[k], starts[k] - axial) < reach:
                possible = True
                break
        if possible:
            if count[node]:
                for entry in range(begin[node], begin[node] + count[node]):
                    output[n] = ids[entry]
                    n += 1
            else:
                stack[top] = left[node]
                stack[top + 1] = right[node]
                top += 2
    return output[:n]


def _bracket(workpiece, tool, radius, guard):
    # A bounded workpiece intersects a connected unbounded tube only if the
    # tube meets its boundary. Strict interior samples are still required to
    # produce a geometric rejection witness. A terminal grazing box may
    # instead be conservatively rejected without a witness.
    witness = (workpiece < -guard) & (tool < -guard)
    open_box = (np.abs(workpiece) < radius + guard) & (tool < radius + guard)
    return witness, open_box


def _tool_box_bounds(centers, half, q, u, starts, radii, guard):
    delta = centers - q
    axial = np.sum(delta * u, axis=1)
    radial_vector = delta - axial[:, None] * u
    radial = np.linalg.norm(radial_vector, axis=1)
    unit = np.divide(radial_vector, radial[:, None], out=np.zeros_like(radial_vector),
                     where=radial[:, None] > 1e-30)
    rho_min = radial - np.sum(np.abs(unit) * half, axis=1)
    axial_max = axial + np.sum(np.abs(u) * half, axis=1)
    possible = np.logical_or.reduce([(rho_min < rad + guard) & (axial_max > s - guard)
                                    for s, rad in zip(starts, radii)])
    center_value = np.minimum.reduce([np.maximum(radial - rad, s - axial)
                                      for s, rad in zip(starts, radii)])
    return possible, center_value


def _mode_budget(cfg, mode):
    return cfg.bnb_nominal_budget if mode == 'nominal' else cfg.bnb_budget


_DISTANCE_BATCH_LIMIT = 200_000


@njit(cache=False)
def _wave_tool_bounds(centers, half, rows, q, axes, starts, radii, z_m, guard):
    """Filter the plane and bound radial/axial tool coordinates before d_D."""
    possible = np.zeros(len(rows), dtype=np.bool_)
    field = np.empty(len(rows), dtype=np.float64)
    for j, row in enumerate(rows):
        if centers[j, 2] + half[j, 2] < z_m - guard:
            continue
        x, y, z = centers[j] - q[row]
        ux, uy, uz = axes[row]
        hx, hy, hz = half[j]
        axial = x * ux + y * uy + z * uz
        tx, ty, tz = x - axial * ux, y - axial * uy, z - axial * uz
        rho = np.sqrt(tx * tx + ty * ty + tz * tz)
        radial_min = rho
        if rho > 1e-30:
            radial_min -= (np.abs(tx) * hx + np.abs(ty) * hy + np.abs(tz) * hz) / rho
        axial_max = axial + np.abs(ux) * hx + np.abs(uy) * hy + np.abs(uz) * hz
        score = np.inf
        for k in range(len(starts)):
            score = min(score, max(rho - radii[k], starts[k] - axial))
            if radial_min < radii[k] + guard and axial_max > starts[k] - guard:
                possible[j] = True
        field[j] = score
    return possible, field


def _within_budget(rows, sizes, remaining, score):
    """Keep pose order, truncating only overflowing pose groups by score."""
    keep = np.ones(len(rows), dtype=bool)
    starts = np.cumsum(sizes) - sizes
    for pose in np.flatnonzero(sizes > remaining):
        first, size = starts[pose], sizes[pose]
        group = slice(first, first + size)
        order = np.argsort(score[group], kind='stable')
        keep[first + order[remaining[pose]:]] = False
    return keep


def _breadth_bnb(q, axes, roots, half, root_fields, d_query, z_m, cfg, mode,
                 diagnostics=None, *, holder_only=False, workpiece_radius=None):
    """Subdivide all live poses together and enforce a hard cap before d_D."""
    count = len(q)
    status = np.full(count, CLEAR, dtype=np.int8)
    witnesses = np.full_like(q, np.nan)
    checked = np.zeros(count, dtype=np.int64)
    hits_leaf = np.zeros(count, dtype=bool)
    budget_exit = np.zeros(count, dtype=bool)
    distance_calls, distance_points = 0, 0
    starts, radii = _tool_components(cfg, mode, holder_only=holder_only)
    e = cfg.epsilon_tol_mm if mode == 'nominal' else 0.
    if workpiece_radius is None:
        workpiece_radius = cfg.R
    # Apply the same level shift to both operands of the max predicate.
    starts, radii = starts + e, radii - e
    z_m = z_m + e
    workpiece_radius += e
    budget = _mode_budget(cfg, mode)
    if budget <= 0:
        raise ValueError('B&B box budget must be positive')
    guard = 4096 * np.finfo(np.float64).eps * max(1., np.abs(q).max(initial=0.), cfg.H, cfg.L)
    sizes = [len(group) for group in roots]
    if any(sizes):
        centers = np.concatenate(roots)
        rows = np.repeat(np.arange(count, dtype=np.int32), sizes)
        workpiece = None if root_fields is None else np.concatenate(root_fields) + e
        estimate = None
        constant_halves = np.ndim(half) == 0
        while len(rows):
            halves = np.broadcast_to(half, centers.shape) if constant_halves else half
            good, tool = _wave_tool_bounds(centers, halves, rows, q, axes, starts, radii, z_m, guard)
            if not good.any():
                break
            centers, rows, tool = centers[good], rows[good], tool[good]
            if not constant_halves:
                half = half[good]
            if workpiece is not None:
                workpiece = workpiece[good]
            if estimate is not None:
                estimate = estimate[good]
            sizes = np.bincount(rows, minlength=count)
            remaining = budget - checked
            if np.any(sizes > remaining):
                budget_exit |= sizes > remaining
                rank = np.maximum(tool, z_m - centers[:, 2])
                # Cached roots have an exact centre score. For children not
                # yet queried, the parent's Lipschitz lower bound provides an
                # optimistic score without exceeding the distance-box budget.
                prior = workpiece if workpiece is not None else estimate
                if prior is not None:
                    np.maximum(rank, prior, out=rank)
                good = _within_budget(rows, sizes, remaining, rank)
                centers, rows, tool = centers[good], rows[good], tool[good]
                if not constant_halves:
                    half = half[good]
                if workpiece is not None:
                    workpiece = workpiece[good]
            if not len(rows):
                break
            checked += np.bincount(rows, minlength=count)
            if workpiece is None:
                workpiece = np.empty(len(rows), dtype=np.float64)
                for first in range(0, len(rows), _DISTANCE_BATCH_LIMIT):
                    section = slice(first, first + _DISTANCE_BATCH_LIMIT)
                    workpiece[section] = d_query.signed_distance(centers[section]) + workpiece_radius
                    distance_calls += 1
                    distance_points += len(centers[section])
                np.maximum(workpiece, z_m - centers[:, 2], out=workpiece)
            radius = np.sqrt(3.) * half if constant_halves else np.linalg.norm(half, axis=1)
            hit, pending = _bracket(workpiece, tool, radius, guard)
            if hit.any():
                indices = np.flatnonzero(hit)
                hit_rows, first = np.unique(rows[indices], return_index=True)
                status[hit_rows] = COLLIDE
                witnesses[hit_rows] = centers[indices[first]]
            pending &= status[rows] != COLLIDE
            if not pending.any():
                break
            # A pending leaf is evidence of uncertainty. Continue other boxes
            # in its pose because they can still produce a strict witness.
            if constant_halves and half * 2 <= cfg.bnb_min_leaf_mm:
                hits_leaf[rows[pending]] = True
                break
            if not constant_halves:
                leaf = pending & (np.max(half, axis=1) * 2 <= cfg.bnb_min_leaf_mm)
                hits_leaf[rows[leaf]] = True
                pending &= ~leaf
            exhausted = checked[rows] >= budget
            budget_exit[rows[pending & exhausted]] = True
            pending &= ~exhausted
            if not pending.any():
                break
            if constant_halves:
                half *= .5
                children = half * _CHILD_SIGNS
                step = np.sqrt(3.) * half
            else:
                half = half[pending] * .5
                children = half[:, None, :] * _CHILD_SIGNS
                step = np.linalg.norm(half, axis=1)
                half = np.repeat(half, len(_CHILD_SIGNS), axis=0)
            estimate = np.repeat(workpiece[pending] - step, len(_CHILD_SIGNS))
            centers = (centers[pending, None, :] + children).reshape(-1, 3)
            rows = np.repeat(rows[pending], len(_CHILD_SIGNS))
            workpiece = None
    collapsed = (status != COLLIDE) & (hits_leaf | budget_exit)
    status[collapsed] = COLLIDE
    if diagnostics is not None:
        diagnostics.update(checked=checked, budget_exit=collapsed & budget_exit,
                           leaf_exit=collapsed & ~budget_exit & hits_leaf,
                           distance_calls=distance_calls, distance_points=distance_points)
    return status, witnesses, int(checked.sum())


def bnb_collision(q, u, d_query, z_m, cfg, roots, mode='nominal', cached_field=None):
    """Resolve a tool pose on boxes that cover the potential boundary."""
    roots = np.asarray(roots, dtype=np.float64).reshape(-1, 2, 3)
    q = np.asarray(q, dtype=np.float64).reshape(1, 3)
    u = np.asarray(u, dtype=np.float64).reshape(1, 3)
    u = u / np.linalg.norm(u)
    fields = None if cached_field is None else [np.asarray(cached_field, dtype=np.float64)]
    status, witnesses, checked = _breadth_bnb(
        q, u, [roots.mean(axis=1)], (roots[:, 1] - roots[:, 0]) * .5,
        fields, d_query, z_m, cfg, mode,
    )
    return status[0], witnesses[0], checked


def _batch_bnb(q, axes, roots, root_fields, width, d_query, z_m, cfg, mode,
               *, diagnostics=None, holder_only=False, workpiece_radius=None):
    return _breadth_bnb(q, axes, roots, width * .5, root_fields, d_query, z_m, cfg, mode,
                        diagnostics, holder_only=holder_only, workpiece_radius=workpiece_radius)


@dataclass
class _DetectorStats:
    stage1_seconds: float = 0.0
    stage1a_seconds: float = 0.0
    stage1b_seconds: float = 0.0
    stage1a_poses: int = 0
    stage1a_clears: int = 0
    stage1b_poses: int = 0
    stage1b_collisions: int = 0
    gray_poses: int = 0
    bnb_seconds: float = 0.0
    probe_seconds: float = 0.0
    probe_collisions: int = 0
    bnb_octree_seconds: float = 0.0
    bnb_poses: int = 0
    bnb_boxes: int = 0
    bnb_distance_calls: int = 0
    bnb_distance_points: int = 0
    bnb_max_boxes_per_pose: int = 0
    exact_exterior_shaft_clears: int = 0
    bnb_budget_exits: int = 0
    bnb_leaf_exits: int = 0
    geometric_collision_poses: int = 0
    shadow_clears: int = 0
    shadow_seconds: float = 0.0
    d_ray_poses: int = 0
    d_ray_shaft_clears: int = 0
    d_ray_exact_origin_sides: int = 0
    d_ray_seconds: float = 0.0
    d_ray_stepped_poses: int = 0
    d_ray_stepped_local_passes: int = 0
    d_ray_stepped_outside_passes: int = 0
    d_ray_stepped_clears: int = 0
    d_ray_stepped_disk_attempts: int = 0
    d_ray_stepped_disk_prefix_passes: int = 0
    d_ray_stepped_disk_clears: int = 0
    d_ray_holder_outer_clears: int = 0
    d_ray_holder_inner_collisions: int = 0
    d_ray_holder_bnb_poses: int = 0
    d_ray_holder_seconds: float = 0.0
    conservative_stage2_certificates: int = 0
    nominal_stage2_reused: int = 0
    preferred_poses_tested: int = 0
    preferred_points_tested: int = 0
    preferred_first_clear: int = 0
    preferred_backup_clear: int = 0
    preferred_fallback_points: int = 0


class TwoStageDetector:
    def __init__(self, d_query, shells, axes, z_m, cfg):
        start = time.perf_counter()
        self._nominal_level_scene = None
        self._workpiece_radius = cfg.R
        self.d_query, self.shells, self.z_m, self.cfg = d_query, shells, z_m, cfg
        axes = np.asarray(axes, dtype=np.float64)
        if (axes.ndim != 2 or axes.shape[1] != 3 or not len(axes)
                or not np.isfinite(axes).all() or np.any(np.linalg.norm(axes, axis=1) == 0)):
            raise ValueError('at least one finite nonzero axis is required')
        self.axes = axes / np.linalg.norm(axes, axis=1)[:, None]
        self.axes.flags.writeable = False
        if np.all(self.axes[:, 2] >= 0):
            # At any strict collision point in C, moving along the selected
            # tool direction remains inside the unbounded tool and above the
            # fixture until exiting the bounded outer proxy. This necessarily
            # intersects the retained outer boundary. The proxy itself stays
            # closed and remains available to construction unchanged.
            outer_v, outer_f, self._outer_ids = _outer_retreat_surface(shells.outer, z_m)
        else:
            outer_v, outer_f = shells.outer.vertices, shells.outer.faces
            self._outer_ids = np.arange(len(outer_f), dtype=np.int64)
        self.outer = _StageScene(outer_v, outer_f, cfg, self.axes)
        try:
            self.inner = _StageScene(shells.inner.vertices, shells.inner.faces, cfg, self.axes)
        except BaseException:
            self.outer.close()
            raise
        self.width = _BLOCK_CELLS * shells.h_mm
        nodes = [(key, tile.center_field) for key, tile in shells.tiles.items()
                 if abs(tile.center_field) <= np.sqrt(3.) * self.width / 2 + 1e-9]
        self._fields = np.asarray([value for _, value in nodes], dtype=np.float64)
        low = np.asarray([k for k, _ in nodes], dtype=np.float64).reshape(-1, 3) * self.width
        origin = getattr(shells, 'origin_mm', None)
        if origin is not None:
            low += np.asarray(origin, dtype=np.float64)
        self._centers = low + self.width * .5
        self._tree = _bvh_arrays(low, low + self.width, self._centers) if len(low) else None
        self.build_seconds = time.perf_counter() - start
        self._stats = {mode: _DetectorStats() for mode in ('nominal', 'conservative')}
        self.shadow = None
        self._certified_conservative = set()
        self._certificate_geometry = self._certificate_token()

    def _certificate_token(self):
        if not hasattr(self.d_query, 'F') or not hasattr(self.d_query, 'V'):
            return None
        cfg = self.cfg
        if not (0 <= cfg.delta_clear < cfg.L and cfg.R > 0 and cfg.H > 0):
            return None
        digest = hashlib.sha256()
        constants = [self.z_m, cfg.R, cfg.L, cfg.H, cfg.delta_clear, cfg.far_shaft_start_mm]
        for array in (self.d_query.V, self.d_query.F, self.axes, np.asarray(constants, dtype=np.float64)):
            values = np.ascontiguousarray(array)
            digest.update(str((values.shape, values.dtype.str)).encode())
            digest.update(memoryview(values).cast('B'))
        return digest.digest()

    def _cached_nominal_clear(self, q, choices):
        if not self._certified_conservative:
            return np.zeros(len(q), dtype=bool)
        if self._certificate_token() != self._certificate_geometry:
            raise ValueError('D or tool geometry changed after collision scene construction')
        # Conservative contains each nominal component with identical q/u.
        # A positive exact CLEAR certificate therefore also proves nominal
        # clearance. Pose keys include all original float64 centre bytes.
        return np.fromiter(((point.tobytes(), int(axis)) in self._certified_conservative
                            for point, axis in zip(q, choices)), dtype=bool, count=len(q))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._nominal_level_scene is not None:
            self._nominal_level_scene.close()
        self.outer.close()
        self.inner.close()
        self._certified_conservative.clear()

    def _nominal_level(self):
        if self._nominal_level_scene is None:
            e = self.cfg.epsilon_tol_mm
            shells = joint_penetration_shells(self.d_query, self.z_m, self.cfg, self.shells.preview)
            # Internal level-set coordinates only. The physical cfg, q,
            # registrations, construction obstacle and contact gates stay physical.
            tool = replace(self.cfg, R=self.cfg.R-e, H=self.cfg.H-e, epsilon_tol_mm=0.)
            level = TwoStageDetector(self.d_query, shells, self.axes, self.z_m+e, tool)
            level._workpiece_radius = self.cfg.R+e
            level._stats = self._stats
            self._nominal_level_scene = level
        return self._nominal_level_scene

    def _stage1(self, q, choices, mode):
        if mode == 'nominal' and self.cfg.epsilon_tol_mm:
            shifted = q + self.cfg.epsilon_tol_mm * self.axes[choices]
            return self._nominal_level()._stage1(shifted, choices, mode)
        start = time.perf_counter()
        stats = self._stats[mode]
        outer = self.outer.query(q, choices, mode, _include_probe=True)
        stats.stage1a_seconds += time.perf_counter() - start
        stats.stage1a_poses += len(q)
        stats.stage1a_clears += int(outer['clear'].sum())
        status = np.where(outer['clear'], CLEAR, _GRAY).astype(np.int8)
        face = outer['face'].copy()
        detected = face >= 0
        face[detected] = self._outer_ids[face[detected]]
        witness = outer['probe_point']
        gray = np.flatnonzero(status == _GRAY)
        if len(gray):
            tick = time.perf_counter()
            inner = self.inner.query(q[gray], choices[gray], mode)
            stats.stage1b_seconds += time.perf_counter() - tick
            stats.stage1b_poses += len(gray)
            hit = inner['geometric_collision']
            stats.stage1b_collisions += int(hit.sum())
            stats.geometric_collision_poses += int(hit.sum())
            status[gray[hit]] = COLLIDE
            face[gray[hit]] = inner['face'][hit]
            witness[gray[hit]] = inner['witness'][hit]
        stats.gray_poses += int(np.count_nonzero(status == _GRAY))
        stats.stage1_seconds += time.perf_counter() - start
        return status, face, witness

    def _probe_grazing(self, points, q, axes, mode):
        """Try projected descent as a strict witness search before subdividing."""
        query = self.d_query
        starts, radii = _tool_components(self.cfg, mode)
        scales = np.array([0., .06, .2, .6, 1.0])
        result = np.full_like(points, np.nan)
        active = np.arange(len(points))
        for _ in range(5):
            if not len(active):
                break
            current = points[active]
            if hasattr(query, 'signed_distance_and_closest'):
                d, closest, _ = query.signed_distance_and_closest(current)
                delta = current - closest
                normal = delta / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-30)
                normal *= np.copysign(1., d)[:, None]
            else:
                offsets = 1e-5 * np.vstack((np.eye(3), -np.eye(3)))
                samples = (current[:, None, :] + offsets).reshape(-1, 3)
                d = query.signed_distance(samples).reshape(len(active), 6)
                normal = (d[:, :3] - d[:, 3:]) / (2e-5)
            proposed = current[:, None, :] - normal[:, None, :] * scales[None, :, None]
            proposed[..., 2] = np.maximum(proposed[..., 2], self.z_m + 1e-7)
            candidates = _project_into_tool(proposed, q[active, None, :], axes[active, None, :], starts, radii)
            field = query.signed_distance(candidates.reshape(-1, 3)).reshape(candidates.shape[:2]) + self._workpiece_radius
            valid = ((candidates[..., 2] > self.z_m + 1e-10)
                     & (tool_field(candidates, q[active, None, :], axes[active, None, :], self.cfg, mode) < -1e-10))
            field[~valid] = np.inf
            pick = field.argmin(axis=1)
            by_row = np.arange(len(active))
            best = candidates[by_row, pick]
            hit = field[by_row, pick] < -1e-10
            result[active[hit]] = best[hit]
            improved = np.any(best != current, axis=1)
            active = active[~hit & improved & np.isfinite(field[by_row, pick])]
            points[active] = best[~hit & improved & np.isfinite(field[by_row, pick])]
        return result

    def _stage2(self, q, choices, witness, mode, contacts=None, *, diagnostics=None):
        if mode == 'nominal' and self.cfg.epsilon_tol_mm:
            shifted = q + self.cfg.epsilon_tol_mm * self.axes[choices]
            return self._nominal_level()._stage2(shifted, choices, witness, mode, contacts, diagnostics=diagnostics)
        begin = time.perf_counter()
        stats = self._stats[mode]
        choices = np.asarray(choices, dtype=np.int32)
        axes = self.axes[choices]
        status = np.full(len(q), _GRAY, dtype=np.int8)
        output = np.full_like(q, np.nan)
        budget_collapsed = np.zeros(len(q), dtype=bool)
        leaf_collapsed = np.zeros(len(q), dtype=bool)
        seeds = np.full_like(q, np.nan)
        contact_ids = np.empty(0, dtype=np.int64)
        contact_probes = np.empty((0, 3), dtype=np.float64)
        if contacts is not None:
            # If the registered contact lies strictly in the tool, a small
            # inward move can immediately produce a strict C witness. The
            # 1-Lipschitz tool/plane margins keep the probe inside the tool;
            # an exact distance recheck is mandatory at offset medial axes.
            depth = -tool_field(contacts, q, axes, self.cfg, mode)
            step = np.minimum.reduce((depth / 4, (contacts[:, 2] - self.z_m) / 4,
                                      np.full(len(q), .02)))
            contact_ids = np.flatnonzero(step > 1e-10)
            if len(contact_ids):
                direction = contacts[contact_ids] - q[contact_ids]
                direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-30)
                contact_probes = contacts[contact_ids] + direction * step[contact_ids, None]
        # A hit on the geometrically expanded proxy is only a seed. It can
        # become a collision witness only after evaluation against exact D.
        probe_ids = np.flatnonzero(np.isfinite(witness).all(axis=1))
        candidates = np.empty((0, 0, 3), dtype=np.float64)
        valid = np.empty((0, 0), dtype=bool)
        if len(probe_ids):
            e = self.shells.epsilon_mm
            offsets = np.r_[np.zeros((1, 3)), np.eye(3) * e, -np.eye(3) * e,
                            np.eye(3) * (2 * e), -np.eye(3) * (2 * e)]
            candidates = witness[probe_ids, None, :] + offsets
            field = tool_field(candidates, q[probe_ids, None, :], axes[probe_ids, None, :], self.cfg, mode)
            valid = (field < -1e-10) & (candidates[:, :, 2] > self.z_m + 1e-10)
        merged = np.concatenate((contact_probes, candidates[valid]))
        if len(merged):
            signed = np.empty(len(merged), dtype=np.float64)
            for first in range(0, len(merged), _DISTANCE_BATCH_LIMIT):
                section = slice(first, first + _DISTANCE_BATCH_LIMIT)
                signed[section] = self.d_query.signed_distance(merged[section]) + self._workpiece_radius
            hit = signed[:len(contact_ids)] < -1e-10
            status[contact_ids[hit]] = COLLIDE
            output[contact_ids[hit]] = contact_probes[hit]
            if valid.any():
                workpiece = np.full(valid.shape, np.inf, dtype=np.float64)
                workpiece[valid] = signed[len(contact_ids):]
                rows, columns = np.flatnonzero(valid.any(axis=1)), workpiece.argmin(axis=1)
                seeds[probe_ids[rows]] = candidates[rows, columns[rows]]
                hit = workpiece < -1e-10
                rows = np.flatnonzero(hit.any(axis=1) & (status[probe_ids] != COLLIDE))
                status[probe_ids[rows]] = COLLIDE
                output[probe_ids[rows]] = candidates[rows, hit[rows].argmax(axis=1)]
        pending = np.flatnonzero(status == _GRAY)
        stats.probe_collisions += len(q) - len(pending)
        stats.probe_seconds += time.perf_counter() - begin
        shaft_clear = np.zeros(len(q), dtype=bool)
        if len(pending) and hasattr(self.d_query, 'F'):
            tick = time.perf_counter()
            if self.shadow is None:
                self.shadow = _ErosionShadow(self.d_query, self.cfg)
            fit, exact_origin = self.shadow.shaft_ray_clear(q[pending], axes[pending], mode)
            shaft_clear[pending[fit]] = True
            stats.d_ray_poses += len(pending)
            stats.d_ray_shaft_clears += int(fit.sum())
            stats.d_ray_exact_origin_sides += exact_origin
            stepped = getattr(self.shadow, 'last_step_counts', {})
            stats.d_ray_stepped_poses += stepped.get('stepped_poses', 0)
            stats.d_ray_stepped_local_passes += stepped.get('stepped_local_passes', 0)
            stats.d_ray_stepped_outside_passes += stepped.get('stepped_outside_passes', 0)
            stats.d_ray_stepped_clears += stepped.get('stepped_clears', 0)
            stats.d_ray_stepped_disk_attempts += stepped.get('stepped_disk_attempts', 0)
            stats.d_ray_stepped_disk_prefix_passes += stepped.get('stepped_disk_prefix_passes', 0)
            stats.d_ray_stepped_disk_clears += stepped.get('stepped_disk_clears', 0)
            stats.d_ray_seconds += time.perf_counter() - tick
            holder = pending[fit]
            if len(holder):
                tick = time.perf_counter()
                outer = self.outer.query(q[holder], choices[holder], mode, holder_only=True)
                status[holder[outer['clear']]] = CLEAR
                stats.d_ray_holder_outer_clears += int(outer['clear'].sum())
                uncertain = holder[~outer['clear']]
                if len(uncertain):
                    inner = self.inner.query(q[uncertain], choices[uncertain], mode, holder_only=True)
                    collide = inner['geometric_collision']
                    status[uncertain[collide]] = COLLIDE
                    output[uncertain[collide]] = inner['witness'][collide]
                    stats.d_ray_holder_inner_collisions += int(collide.sum())
                stats.d_ray_holder_seconds += time.perf_counter() - tick
            unknown_shaft = pending[~fit]
            if len(unknown_shaft):
                tick = time.perf_counter()
                clear = self.shadow.clear(q[unknown_shaft], axes[unknown_shaft], mode)
                status[unknown_shaft[clear]] = CLEAR
                stats.shadow_clears += int(clear.sum())
                stats.shadow_seconds += time.perf_counter() - tick
            pending = pending[status[pending] == _GRAY]
        if len(pending):
            tick = time.perf_counter()
            grounded = pending[np.isfinite(seeds[pending]).all(axis=1)]
            if len(grounded):
                extra = self._probe_grazing(seeds[grounded], q[grounded], axes[grounded], mode)
                hit = np.isfinite(extra).all(axis=1)
                output[grounded[hit]] = extra[hit]
                status[grounded[hit]] = COLLIDE
                stats.probe_collisions += int(hit.sum())
                pending = pending[status[pending] != COLLIDE]
            stats.probe_seconds += time.perf_counter() - tick
        if mode == 'nominal' and self.shadow is not None and self.cfg.R == self._workpiece_radius:
            unresolved = pending[~shaft_clear[pending]]
            if len(unresolved):
                newly = unresolved[self.shadow.exact_exterior_rays(q[unresolved], axes[unresolved])]
                shaft_clear[newly] = True
                stats.exact_exterior_shaft_clears += len(newly)
                if len(newly):
                    outer = self.outer.query(q[newly], choices[newly], mode, holder_only=True)
                    status[newly[outer['clear']]] = CLEAR
                    left = newly[~outer['clear']]
                    if len(left):
                        inner = self.inner.query(q[left], choices[left], mode, holder_only=True)
                        hit = inner['geometric_collision']
                        status[left[hit]] = COLLIDE
                        output[left[hit]] = inner['witness'][hit]
                    pending = pending[status[pending] == _GRAY]
        stats.bnb_poses += len(pending)
        if self._tree is None:
            status[pending] = CLEAR
        elif len(pending):
            tick = time.perf_counter()
            guard = 4096 * np.finfo(np.float64).eps * max(1., np.abs(q[pending]).max(), self.cfg.H, self.cfg.L)
            for holder_only in (False, True):
                rows = pending[shaft_clear[pending] == holder_only]
                if holder_only:
                    stats.d_ray_holder_bnb_poses += len(rows)
                if len(rows):
                    self._verify_boxes(rows, q, axes, guard, status, output, mode, holder_only,
                                       budget_collapsed, leaf_collapsed)
            stats.bnb_octree_seconds += time.perf_counter() - tick
        if mode == 'conservative' and self._certificate_geometry is not None:
            clear = np.flatnonzero(status == CLEAR)
            if len(clear):
                if self._certificate_token() != self._certificate_geometry:
                    raise ValueError('D or tool geometry changed during conservative certification')
                existing = len(self._certified_conservative)
                self._certified_conservative.update((q[i].tobytes(), int(choices[i])) for i in clear)
                stats.conservative_stage2_certificates += len(self._certified_conservative) - existing
        proven = (status == COLLIDE) & np.isfinite(output).all(axis=1)
        stats.geometric_collision_poses += int(proven.sum())
        stats.bnb_seconds += time.perf_counter() - begin
        if diagnostics is not None:
            diagnostics.update(budget_collapsed=budget_collapsed, leaf_collapsed=leaf_collapsed)
        return status, output

    def _verify_boxes(self, rows, q, axes, guard, status, output, mode, holder_only,
                      budget_collapsed, leaf_collapsed):
        stats = self._stats[mode]
        starts, radii = _tool_components(self.cfg, mode, holder_only=holder_only)
        for start in range(0, len(rows), 4096):
            active = rows[start:start + 4096]
            tiles = [_candidate_tiles(q[i], axes[i], starts, radii, guard, *self._tree) for i in active]
            roots = [self._centers[ids] for ids in tiles]
            fields = [self._fields[ids] for ids in tiles]
            details = {}
            status[active], output[active], boxes = _batch_bnb(
                q[active], axes[active], roots, fields, self.width, self.d_query, self.z_m, self.cfg, mode,
                diagnostics=details, holder_only=holder_only, workpiece_radius=self._workpiece_radius,
            )
            stats.bnb_boxes += boxes
            stats.bnb_distance_calls += details['distance_calls']
            stats.bnb_distance_points += details['distance_points']
            stats.bnb_max_boxes_per_pose = max(stats.bnb_max_boxes_per_pose, int(details['checked'].max(initial=0)))
            budget_collapsed[active] = details['budget_exit']
            leaf_collapsed[active] = details['leaf_exit']
            stats.bnb_budget_exits += int(details['budget_exit'].sum())
            stats.bnb_leaf_exits += int(details['leaf_exit'].sum())

    def query(self, centres, choices, mode='nominal', contacts=None):
        """Certify individual tool poses, returning a binary decision per pose.

        A denied pose carries a witness only after a strict collision proof.
        Budget, leaf, and numerical denials are recorded as separate masks.
        """
        _tool_components(self.cfg, mode)
        q = np.ascontiguousarray(centres, dtype=np.float64)
        choices = np.asarray(choices, dtype=np.int32)
        if (q.ndim != 2 or q.shape[1] != 3 or choices.shape != (len(q),) or not np.isfinite(q).all()
                or np.any(choices < 0) or np.any(choices >= len(self.axes))):
            raise ValueError('finite N3 centres and matching axis indices required')
        if contacts is not None:
            contacts = np.asarray(contacts, dtype=np.float64)
            if contacts.shape != q.shape or not np.isfinite(contacts).all():
                raise ValueError('finite contact points matching tool centres required')
        reused = self._cached_nominal_clear(q, choices) if mode == 'nominal' else np.zeros(len(q), dtype=bool)
        pending = np.flatnonzero(~reused)
        self._stats[mode].nominal_stage2_reused += int(reused.sum())
        status = np.full(len(q), CLEAR, dtype=np.int8)
        face = np.full(len(q), -1, dtype=np.int32)
        witness = np.full_like(q, np.nan)
        if len(pending):
            status[pending], face[pending], witness[pending] = self._stage1(q[pending], choices[pending], mode)
        gray = np.flatnonzero(status == _GRAY)
        stage = np.ones(len(q), dtype=np.int8)
        stage[reused] = 3
        budget_collapsed = np.zeros(len(q), dtype=bool)
        leaf_collapsed = np.zeros(len(q), dtype=bool)
        if len(gray):
            probes = None if contacts is None else contacts[gray]
            details = {}
            status[gray], witness[gray] = self._stage2(
                q[gray], choices[gray], witness[gray], mode, probes, diagnostics=details,
            )
            budget_collapsed[gray] = details['budget_collapsed']
            leaf_collapsed[gray] = details['leaf_collapsed']
            stage[gray] = 2
            face[gray] = -1
        clear = status == CLEAR
        geometric = (status == COLLIDE) & np.isfinite(witness).all(axis=1)
        witness[~geometric] = np.nan
        binary = np.where(clear, CLEAR, COLLIDE).astype(np.int8)
        return dict(status=binary, witness=witness, face=face, stage=stage, clear=clear,
                    geometric_collision=geometric, budget_collapsed=budget_collapsed,
                    leaf_collapsed=leaf_collapsed,
                    numeric_collapsed=~clear & ~geometric & ~budget_collapsed & ~leaf_collapsed)

    def stats(self, mode=None):
        """Cumulative numeric stats, optionally isolated to one tool mode."""
        if mode is None:
            nominal, construction = map(asdict, self._stats.values())
            result = {key: nominal[key] + construction[key] for key in nominal}
            key = 'bnb_max_boxes_per_pose'
            result[key] = max(nominal[key], construction[key])
        else:
            _tool_components(self.cfg, mode)
            result = asdict(self._stats[mode])
        calls = result['bnb_distance_calls']
        result['bnb_distance_mean_batch'] = result['bnb_distance_points'] / calls if calls else 0.
        return dict(result, build_seconds=self.build_seconds,
                    budget_collapsed_poses=result['bnb_budget_exits'],
                    leaf_collapsed_poses=result['bnb_leaf_exits'])

    def search(self, centres, normals, warm_start=None, mode='nominal', contacts=None, progress=None,
               *, preferred_directions=None):
        """Check warm, preferred, then unrestricted directions for a clear pose.

        ``preferred_directions`` is an integer (N, K) array with -1 for absent
        entries. ``preferred_direction_rank`` gives the zero-based winning
        column for a preferred proof and is -1 for other outcomes.

        A site with no clear axis is geometrically unreachable only when
        every axis has a collision proof. A budget- or leaf-limited rejection
        retains the denial and omits a site collision witness.
        """
        start = time.perf_counter()
        _tool_components(self.cfg, mode)
        q = np.ascontiguousarray(centres, dtype=np.float64)
        normals = np.asarray(normals, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 3 or normals.shape != q.shape or not np.isfinite(q).all() or not np.isfinite(normals).all():
            raise ValueError('finite matching centers and normals required')
        if contacts is not None:
            contacts = np.asarray(contacts, dtype=np.float64)
            if contacts.shape != q.shape or not np.isfinite(contacts).all():
                raise ValueError('finite contact points matching tool centres required')
        n, k = len(q), len(self.axes)
        best = np.full(n, -1, dtype=np.int32)
        tested = np.zeros(n, dtype=np.int32)
        witness = np.full((n, 3), np.nan, dtype=np.float64)
        witness_direction = np.full(n, -1, dtype=np.int32)
        budget_seen = np.zeros(n, dtype=bool)
        leaf_seen = np.zeros(n, dtype=bool)
        numeric_seen = np.zeros(n, dtype=bool)
        preferred_rank = np.full(n, -1, dtype=np.int32)
        preferred_attempted = np.zeros(n, dtype=bool)
        preferred_poses = 0
        checked = None
        if preferred_directions is None:
            preferred = np.empty((n, 0), dtype=np.int32)
        else:
            preferred = np.asarray(preferred_directions)
            if (preferred.ndim != 2 or len(preferred) != n or preferred.dtype.kind not in 'iu'
                    or np.any(preferred < -1) or np.any(preferred >= k)):
                raise ValueError('preferred_directions must be an integer N×K array of axis indices or -1')

        def check_priority(rows, choices):
            nonlocal checked
            if checked is None:
                checked = np.zeros((n, k), dtype=bool)
            checked[rows, choices] = True
            tested[rows] += 1
            probes = None if contacts is None else contacts[rows]
            result = self.query(q[rows], choices, mode, probes)
            clear = result['clear']
            best[rows[clear]] = choices[clear]
            blocked = result['geometric_collision'] & (witness_direction[rows] < 0)
            witness[rows[blocked]] = result['witness'][blocked]
            witness_direction[rows[blocked]] = choices[blocked]
            budget_seen[rows] |= result['budget_collapsed']
            leaf_seen[rows] |= result['leaf_collapsed']
            numeric_seen[rows] |= result['numeric_collapsed']
            return rows[clear]

        if warm_start is not None:
            warm = np.asarray(warm_start, dtype=np.int32)
            if warm.shape != (n,) or np.any(warm >= k) or np.any(warm < -1):
                raise ValueError('invalid warm start axis indices')
            ids = np.flatnonzero(warm >= 0)
            if len(ids):
                check_priority(ids, warm[ids])
        for column in range(preferred.shape[1]):
            choices = preferred[:, column]
            ids = np.flatnonzero((best < 0) & (choices >= 0))
            if checked is not None:
                ids = ids[~checked[ids, choices[ids]]]
            if len(ids):
                preferred_attempted[ids] = True
                preferred_poses += len(ids)
                preferred_rank[check_priority(ids, choices[ids])] = column

        fallback_ids = np.flatnonzero((best < 0) & (tested < k))
        preferred_stats = dict(
            preferred_poses_tested=preferred_poses,
            preferred_points_tested=int(preferred_attempted.sum()),
            preferred_first_clear=int(np.count_nonzero(preferred_rank == 0)),
            preferred_backup_clear=int(np.count_nonzero(preferred_rank > 0)),
            preferred_fallback_points=int(preferred_attempted[fallback_ids].sum()),
        )
        if preferred_poses:
            stats = self._stats[mode]
            for name, amount in preferred_stats.items():
                setattr(stats, name, getattr(stats, name) + amount)

        order = np.empty((len(fallback_ids), k), dtype=np.int16)
        for first in range(0, len(order), 4096):
            section = slice(first, first + 4096)
            order[section] = np.argsort(-(normals[fallback_ids[section]] @ self.axes.T), axis=1, kind='stable')
        # Resolve inexpensive outer-shell clearances across the complete
        # direction table first. Retain gray axes only where Stage 1 cannot
        # supply any certificate. Priority poses above are already resolved.
        gray_queue = []
        boundaries = list(range(0, k, 8)) + [k]
        if k > 1:
            boundaries.insert(1, 1)
        for first, last in zip(boundaries[:-1], boundaries[1:]):
            active = np.flatnonzero(best[fallback_ids] < 0)
            ids = fallback_ids[active]
            if not len(ids):
                break
            choices = order[active, first:last]
            width = choices.shape[1]
            tool_ids = np.repeat(ids, width)
            flat = choices.ravel()
            if checked is None:
                codes, _, hits = self._stage1(q[tool_ids], flat, mode)
                tested[ids] += width
            else:
                fresh = ~checked[tool_ids, flat]
                if not fresh.any():
                    continue
                codes = np.full(len(flat), COLLIDE, dtype=np.int8)
                hits = np.full((len(flat), 3), np.nan, dtype=np.float64)
                codes[fresh], _, hits[fresh] = self._stage1(q[tool_ids[fresh]], flat[fresh], mode)
                tested[ids] += fresh.reshape(-1, width).sum(axis=1, dtype=np.int32)
            codes = codes.reshape(-1, width)
            hits = hits.reshape(-1, width, 3)
            clear = np.flatnonzero(np.any(codes == CLEAR, axis=1))
            best[ids[clear]] = choices[clear, (codes[clear] == CLEAR).argmax(axis=1)]
            strict = (codes == COLLIDE) & np.isfinite(hits).all(axis=2)
            blocked = np.flatnonzero(strict.any(axis=1) & (best[ids] < 0)
                                     & (witness_direction[ids] < 0))
            first_hit = strict[blocked].argmax(axis=1)
            witness[ids[blocked]] = hits[blocked, first_hit]
            witness_direction[ids[blocked]] = choices[blocked, first_hit]
            for slot in range(width):
                rows = np.flatnonzero((codes[:, slot] == _GRAY) & (best[ids] < 0))
                if len(rows):
                    gray_queue.append((ids[rows], choices[rows, slot], hits[rows, slot]))
            if progress is not None and (last % 32 == 0 or last == k):
                progress(dict(rank=last, stage='optix_shell_screening', remaining=int((best < 0).sum()),
                              seconds=time.perf_counter() - start, **self.stats(mode)))
        if gray_queue:
            self._resolve_gray_axes(gray_queue, q, contacts, best, witness, witness_direction,
                                    budget_seen, leaf_seen, numeric_seen, mode)
        if progress is not None:
            progress(dict(rank=k, stage='exact_gray_verification', remaining=int((best < 0).sum()),
                          seconds=time.perf_counter() - start, **self.stats(mode)))
        clear = best >= 0
        status = np.where(clear, CLEAR, COLLIDE).astype(np.int8)
        geometric = (~clear & (tested == k) & ~budget_seen & ~leaf_seen & ~numeric_seen
                     & (witness_direction >= 0))
        witness[~geometric] = np.nan
        witness_direction[~geometric] = -1
        return dict(best_direction=best, status=status, witness=witness,
                    witness_direction=witness_direction, tested_directions=tested,
                    preferred_direction_rank=preferred_rank, preferred_stats=preferred_stats,
                    seconds=time.perf_counter() - start, stats=self.stats(mode), clear=clear,
                    geometric_collision=geometric, budget_collapsed=~clear & budget_seen,
                    leaf_collapsed=~clear & leaf_seen,
                    numeric_collapsed=~clear & ~geometric & (numeric_seen | ~(budget_seen | leaf_seen)))

    def _resolve_gray_axes(self, queue, q, contacts, best, witness, witness_direction,
                           budget_seen, leaf_seen, numeric_seen, mode):
        ids, choices, hits = (np.concatenate(part) for part in zip(*queue))
        still_needed = best[ids] < 0
        ids, choices, hits = ids[still_needed], choices[still_needed], hits[still_needed]
        # Each wave groups several ranks for the still-unresolved sites.
        # Elevation orders only the deferred candidates; every returned
        # clear still uses the exact clearance predicates.
        if contacts is None:
            reorder = np.argsort(ids, kind='stable')
        else:
            direction = self.axes[choices]
            delta = (q[ids] - contacts[ids]) / self.cfg.R
            score = np.einsum('ij,ij->i', delta, direction) + .65 * direction[:, 2]
            reorder = np.lexsort((-score, ids))
        choices, hits = choices[reorder], hits[reorder]
        counts = np.bincount(ids, minlength=len(q))
        offsets = np.cumsum(counts) - counts
        rank = 0
        max_rank = int(counts.max(initial=0))
        while rank < max_rank:
            active = np.flatnonzero((best < 0) & (counts > rank))
            if not len(active):
                break
            width = min(8, max(1, 1024 // len(active)))
            positions = rank + np.arange(width, dtype=np.int64)[None, :]
            keep = positions < counts[active, None]
            indices = (offsets[active, None] + positions)[keep]
            rows = np.repeat(active, keep.sum(axis=1))
            contact_rows = None if contacts is None else contacts[rows]
            details = {}
            verdict, exact_hits = self._stage2(q[rows], choices[indices], hits[indices], mode,
                                               contact_rows, diagnostics=details)
            clear = np.flatnonzero(verdict == CLEAR)
            chosen, first = np.unique(rows[clear], return_index=True)
            best[chosen] = choices[indices[clear[first]]]
            strict = (verdict == COLLIDE) & np.isfinite(exact_hits).all(axis=1)
            unrecorded = np.flatnonzero(strict & (witness_direction[rows] < 0))
            blocked, first = np.unique(rows[unrecorded], return_index=True)
            exact = unrecorded[first]
            witness[blocked] = exact_hits[exact]
            witness_direction[blocked] = choices[indices[exact]]
            budget, leaf = details['budget_collapsed'], details['leaf_collapsed']
            np.logical_or.at(budget_seen, rows, budget)
            np.logical_or.at(leaf_seen, rows, leaf)
            np.logical_or.at(numeric_seen, rows, (verdict == COLLIDE) & ~strict & ~budget & ~leaf)
            rank += width
