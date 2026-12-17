"""Double-precision distance, contact projection and material containment."""
import cg_native as _cg
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import igl
import numpy as np

from .config import FROZEN_RUNTIME
from .d_boolean import boolean_union_D


@lru_cache(maxsize=1)
def _gpu_scene_class():
    from numba import config as numba_config

    if not numba_config.CACHE_DIR:
        numba_config.CACHE_DIR = os.fspath(Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache")) / "fogas-d-space-v1/numba")
    spec = importlib.util.spec_from_file_location(
        "_fogas_d_space_gpu_geometry", FROZEN_RUNTIME / "gpu_geometry.py"
    )
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module.GPUScene


class ExactDQuery:
    """Nearest triangle and signed Euclidean distance on an outward mesh.

    For a closed, embedded mesh the angle-weighted nearest-feature pseudonormal
    distinguishes the two sides. The unsigned value comes from the nearest
    triangle, independently of the sign computation.
    """

    def __init__(self, V_D, F_D, device=None, *, machining_plane_mm=None):
        self.V = self.vertices = np.ascontiguousarray(V_D, dtype=np.float64)
        self.F = self.faces = np.ascontiguousarray(F_D, dtype=np.int64)
        if (self.V.ndim != 2 or self.V.shape[1] != 3 or self.F.ndim != 2
                or self.F.shape[1] != 3 or not len(self.F)
                or not np.isfinite(self.V).all() or self.F.min() < 0 or self.F.max() >= len(self.V)):
            raise ValueError("Invalid D mesh")
        if machining_plane_mm is not None and not np.isfinite(machining_plane_mm):
            raise ValueError("Non-finite machining plane")
        self._plane_mm = machining_plane_mm
        self._roundoff = 256 * np.finfo(float).eps * max(1., np.abs(self.V).max())
        self._gpu = None
        if device is not None:
            # Keep imports of legacy helper modules from writing beside frozen code.
            previous = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                self._gpu = _gpu_scene_class()(self.V, self.F, device=device)
                import cupy as cp

                with cp.cuda.Device(device):
                    self._gpu.kernel = _cg.kernel('exact_distance', "d_space_nearest_signed")
                    self._gpu.signed_kernel = _cg.kernel('exact_distance', "d_space_nearest_signed_only")
            finally:
                sys.dont_write_bytecode = previous

    @staticmethod
    def _points(pts):
        p = np.ascontiguousarray(pts, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite N x 3 query points")
        return p

    def _reference(self, p):
        d, faces, q, _ = igl.signed_distance(
            p, self.V, self.F, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        if self._plane_mm is not None:
            # CGAL floor intersections can leave a very thin triangle at
            # the rim. A closest-point feature normal is ill-conditioned
            # there. Keep Euclidean magnitude and establish its sign from
            # the closed surface winding number at all rim queries.
            at_rim = (np.abs(q[:, 2] - self._plane_mm) <= self._roundoff) & (
                np.linalg.norm(q[:, :2] - p[:, :2], axis=1) > self._roundoff
            )
            if at_rim.any():
                winding, rim_faces, rim_q, _ = igl.signed_distance(
                    p[at_rim], self.V, self.F, igl.SIGNED_DISTANCE_TYPE_WINDING_NUMBER
                )
                d[at_rim] = np.copysign(np.linalg.norm(p[at_rim] - rim_q, axis=1), winding)
                q[at_rim], faces[at_rim] = rim_q, rim_faces
        return d, q, faces

    def signed_distance_and_closest(self, pts):
        p = self._points(pts)
        if not len(p):
            return np.empty(0), p.copy(), np.empty(0, dtype=np.int64)
        if self._gpu is None:
            return self._reference(p)
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            result = self._gpu.query(p)
        finally:
            sys.dont_write_bytecode = previous
        closest = result["closest_point"]
        d = np.copysign(np.linalg.norm(p - closest, axis=1), result["signed_distance"])
        if np.any(result["fallback"]):
            ids = result["fallback"]
            d[ids], closest[ids], result["face"][ids] = self._reference(p[ids])
        return d, closest, result["face"].astype(np.int64)

    def signed_distance(self, pts):
        p = self._points(pts)
        if not len(p):
            return np.empty(0)
        if self._gpu is None:
            return self._reference(p)[0]
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            return self._gpu.query_signed_distance(p, geometric_magnitude=True)
        finally:
            sys.dont_write_bytecode = previous


def project_contacts_to_C(seeds, d_query, z_m, R, *, require_above_plane_center=True,
                          clip_to_machining_plane=True):
    """Register exact erosion contacts above the machining plane.

    Preserve seed indexing. Invalid contacts stay as NaN rows. Disabling
    the clipping constraint returns an erosion root for a separately
    recorded fixture-classification witness.
    """
    p = ExactDQuery._points(seeds).copy()
    model_cut = z_m + 1e-4
    # Voronoi relaxation on the clipped sampling mesh can return a row on
    # its clipping edge. Retain that row and nudge it only by roundoff.
    cut_guard = 256 * np.finfo(float).eps * max(1., abs(z_m))
    seed_ok = np.ones(len(p), dtype=bool)
    if clip_to_machining_plane:
        seed_ok = p[:, 2] >= model_cut - cut_guard
        p[seed_ok, 2] = np.maximum(p[seed_ok, 2], model_cut + cut_guard)
    d, q, faces = d_query.signed_distance_and_closest(p)
    active = seed_ok.copy()
    for _ in range(6):
        rows = np.flatnonzero(active & (np.abs(d + R) >= 1e-7))
        if not len(rows):
            break
        offset = p[rows] - q[rows]
        length = np.linalg.norm(offset, axis=1)
        # The gradient points away from the boundary in the exterior and
        # toward it in the interior. At a zero offset use the face normal.
        grad = np.divide(offset, length[:, None], out=np.zeros_like(offset),
                         where=length[:, None] > 1e-14)
        grad[d[rows] < 0] *= -1
        singular = length <= 1e-14
        if singular.any():
            tri = d_query.V[d_query.F[faces[rows][singular]]]
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            grad[singular] = normal / np.linalg.norm(normal, axis=1)[:, None]
        error = d[rows] + R
        step = -error[:, None] * grad
        crosses_plane = clip_to_machining_plane & (p[rows, 2] + step[:, 2] <= model_cut)
        if crosses_plane.any():
            # Restrict Newton to the tangent plane on rows whose unconstrained
            # displacement leaves the modeled surface above the fixture.
            horizontal = grad[crosses_plane, :2]
            slope2 = np.sum(horizontal * horizontal, axis=1)
            correction = np.divide(
                -error[crosses_plane], slope2, out=np.zeros_like(slope2), where=slope2 > 1e-16
            )
            step[crosses_plane, :2] = correction[:, None] * horizontal
            step[crosses_plane, 2] = 0.0
        for _ in range(9):
            if not len(rows):
                break
            trial = p[rows] + step
            trial_d, trial_q, trial_faces = d_query.signed_distance_and_closest(trial)
            win = np.abs(trial_d + R) < np.abs(d[rows] + R)
            good = rows[win]
            p[good], d[good], q[good], faces[good] = (
                trial[win], trial_d[win], trial_q[win], trial_faces[win]
            )
            rows, step = rows[~win], 0.5 * step[~win]
        active[rows] = False
    d, q, _ = d_query.signed_distance_and_closest(p)
    center_ok = np.ones(len(p), dtype=bool)
    if require_above_plane_center:
        # The slab's top is an exact horizontal plane. Re-evaluate the
        # boundary when a nearest-point interpolation rounds below it by
        # machine precision, and never accept a physically below-plane q.
        roundoff = 256 * np.finfo(float).eps * max(1., np.abs(d_query.V).max(), abs(z_m))
        snap = (q[:, 2] < z_m) & (q[:, 2] >= z_m - roundoff)
        q[snap, 2] = z_m
        center_ok = q[:, 2] >= z_m
        if snap.any():
            center_ok[snap] &= np.abs(d_query.signed_distance(q[snap])) <= roundoff
    gap = np.linalg.norm(q - p, axis=1)
    passed = seed_ok & center_ok & (np.abs(d + R) <= 1e-7) & (np.abs(gap - R) <= 1e-7)
    if clip_to_machining_plane:
        passed &= p[:, 2] > model_cut
    normal = np.divide(q - p, gap[:, None], out=np.zeros_like(p), where=gap[:, None] > 0)
    p[~passed] = q[~passed] = normal[~passed] = np.nan
    return p, q, normal


def material_samples(V_A, F_A, z_m, *, return_labels=False):
    """Original vertices, unique indexed edge midpoints and face centroids."""
    edges = np.concatenate((F_A[:, [0, 1]], F_A[:, [1, 2]], F_A[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    pieces = (V_A, V_A[edges].mean(axis=1), V_A[F_A].mean(axis=1))
    points = np.concatenate(pieces)
    include = points[:, 2] >= z_m
    if return_labels:
        labels = np.repeat(["vertex", "edge_midpoint", "face_centroid"], [len(p) for p in pieces])
        return points[include], labels[include]
    return points[include]


def _violation_counts(phi, labels, tolerance):
    mask = phi > tolerance
    return {
        "total": int(mask.sum()),
        "vertices": int(np.count_nonzero(mask & (labels == "vertex"))),
        "edge_midpoints": int(np.count_nonzero(mask & (labels == "edge_midpoint"))),
        "face_centroids": int(np.count_nonzero(mask & (labels == "face_centroid"))),
        "max_violation_mm": max(0., float(phi.max())) if len(phi) else 0.,
    }


def _guard_balls(centres, cfg, *, stats=None):
    """Mesh one union on a sparse world lattice, without one mesh per ball.

    In a cube of side h a convex combination of its corners has summed
    coordinate variance <= 3*h*h/4. At an interpolated zero the weighted
    distances to *each* centre are >= r', hence every point of a facet is
    at least sqrt(r'^2 - 3*h*h/4) from that centre. Independently verify the
    actual rounded mesh and the sign at every centre before using it.
    """
    centres = np.unique(np.asarray(centres, dtype=np.float64).reshape(-1, 3), axis=0)
    if not len(centres):
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    if not np.isfinite(centres).all():
        raise ValueError("Nonfinite guard centre")

    import fvdb
    import torch
    from carvable_geom_clean.runtime.meshing import deterministic_marching_cubes
    from .d_boolean import audit_mesh

    r = cfg.R + cfg.delta_material
    pad = 0.0048
    outer = r + pad
    # Only the auxiliary guard lattice uses this pitch. No change to V6.
    h = min(0.110, np.sqrt((outer * outer - r * r) / 0.8))
    extent = int(np.ceil(outer / h)) + 2
    device = torch.device('cuda', torch.cuda.current_device())
    c = torch.as_tensor(centres, device=device)
    axis = torch.arange(-extent, extent + 1, dtype=torch.int32, device=device)
    offsets = torch.cartesian_prod(axis, axis, axis)
    # Include all eight corners of each potentially sign-changing cell.
    offsets = offsets[offsets.double().norm(dim=1) <= outer/h + 1.5*np.sqrt(3.)]
    origin = torch.round(c / h).int()
    batch = max(1, 1_000_000 // len(offsets))
    # Compress coincident voxels. Reduce squared distances before the sqrt.
    keys = torch.cat([(part[:, None] + offsets).reshape(-1, 3)
                      for part in origin.split(batch)])
    grid = fvdb.Grid.from_ijk(keys, voxel_size=1., origin=0.)
    values = torch.full((grid.num_voxels,), float('inf'), device=device, dtype=torch.float64)
    for i in range(0, len(c), batch):
        k = keys[i*len(offsets):(i+batch)*len(offsets)]
        xyz = k.reshape(-1, len(offsets), 3).double() * h
        sq = (xyz - c[i:i+batch, None]).square().sum(-1)
        values.scatter_reduce_(0, grid.ijk_to_index(k).long().reshape(-1),
                               sq.flatten(), reduce='amin')
    del keys
    phi = (values.sqrt() - outer) / h
    # Avoid the fVDB endpoint snap at lattice coincidences. The sign is
    # preserved and the perturbation is below 0.003 micrometres at the largest pitch.
    phi = torch.where(phi < 0, phi.clamp_max(-2.e-5), phi.clamp_min(2.e-5))
    vertices, faces, _ = deterministic_marching_cubes(grid, grid.ijk, phi.float())
    v = (vertices * h).cpu().numpy()
    f = faces.cpu().numpy().astype(np.int64)
    tri = v[f]
    if np.einsum('ij,ij->', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) < 0:
        f = f[:, ::-1].copy()
    topology = audit_mesh(v, f)
    signed = igl.signed_distance(centres, v, f, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
    margin = float(np.min(-signed) - r)
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError(f"Guard containment failed, minimum clearance {margin} mm")
    if stats is not None:
        stats.update(pitch_mm=float(h), padding_mm=pad, min_clearance_mm=margin,
                     active_nodes=int(grid.num_voxels), topology=topology)
    return v, f


def ensure_input_containment(V_D, F_D, V_A, F_A, z_m, cfg, *,
                             device=None, return_report=False, diagnostic_dir=None):
    points, labels = material_samples(V_A, F_A, z_m, return_labels=True)
    # Use the CPU reference at the A2 threshold, including after CGAL
    # produces triangles with very small aspect ratios near guard seams.
    phi = ExactDQuery(V_D, F_D).signed_distance(points) + cfg.R
    before = _violation_counts(phi, labels, -1e-6)
    before_acceptance = _violation_counts(phi, labels, 1e-6)
    mask = phi > -1e-6
    V, F, roi = V_D, F_D, None
    if mask.any():
        balls_v, balls_f = _guard_balls(points[mask], cfg)
        V, F, roi = boolean_union_D(
            V_D, F_D, balls_v, balls_f, additions_overlap=True, diagnostic_dir=diagnostic_dir
        )
        phi = ExactDQuery(V, F).signed_distance(points) + cfg.R
    after = _violation_counts(phi, labels, -1e-6)
    if after["total"]:
        raise RuntimeError(f"Material guard left {after['total']} repair-threshold violations")
    report = {
        "sample_count": len(points), "before": before, "after": after,
        "before_acceptance_threshold": before_acceptance,
        "roi_bbox_mm": roi.tolist() if roi is not None else None,
    }
    return (V, F, report) if return_report else (V, F)



def _machining_floor_mesh(lo, hi):
    """Tessellate the two planar caps and the matching perimeter walls."""
    # Keep the face diagonals below 4 mm, including on a full-size slab.
    target = 2.8
    nx, ny = np.ceil((hi[:2] - lo[:2]) / target).astype(np.int64)
    x, y = np.meshgrid(np.linspace(lo[0], hi[0], nx + 1),
                       np.linspace(lo[1], hi[1], ny + 1), indexing="ij")
    xy = np.column_stack((x.ravel(), y.ravel()))
    count = len(xy)
    ids = np.arange(count, dtype=np.int64).reshape(nx + 1, ny + 1)
    vertices = np.vstack((np.column_stack((xy, np.full(count, lo[2]))),
                          np.column_stack((xy, np.full(count, hi[2])))))
    a, b = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel()
    c, d = ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()
    cap = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    perimeter = np.concatenate((ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]))
    successor = np.roll(perimeter, -1)
    walls = np.vstack((np.column_stack((perimeter, successor, successor + count)),
                       np.column_stack((perimeter, successor + count, perimeter + count))))
    faces = np.vstack((cap[:, ::-1], cap + count, walls))
    return vertices, faces, [int(nx), int(ny)]


def _cap_summary(vertices, faces, plane):
    tolerance = 256 * np.finfo(float).eps * max(1., np.abs(vertices).max())
    same_plane = np.abs(vertices[:, 2] - plane) <= tolerance
    caps = vertices[faces[same_plane[faces].all(axis=1)]]
    if not len(caps):
        return {"faces": 0, "max_edge_mm": None}
    edges = np.linalg.norm(caps - np.roll(caps, 1, axis=1), axis=2)
    return {"faces": len(caps), "max_edge_mm": float(edges.max())}


def union_machining_floor(V_D, F_D, z_m, cfg, *, diagnostic_dir=None):
    """Union the tessellated backing slab with the material-guarded D.

    An eroded point strictly above the top of the slab lies within the
    original horizontal extent of D. Its radius-R boundary foot cannot
    reach the slab's sides or underside, so the nearest admissible D
    boundary has height at least z_m.
    """
    slab_v, slab_f, floor = _floor_operand(np.asarray(V_D, dtype=np.float64), z_m, cfg)
    v, f, roi = boolean_union_D(V_D, F_D, slab_v, slab_f, diagnostic_dir=diagnostic_dir)
    return v, f, _complete_floor_report(floor, v, f, roi)


def _floor_operand(extent, z_m, cfg):
    if not np.isfinite(z_m) or not np.isfinite(cfg.R) or cfg.R <= 0:
        raise ValueError("Machining plane and a positive ball radius must be finite")
    lo = np.r_[extent[:, :2].min(axis=0) - 5.0 * cfg.R, z_m - 3.0 * cfg.R]
    hi = np.r_[extent[:, :2].max(axis=0) + 5.0 * cfg.R, z_m]
    slab_v, slab_f, cap_grid = _machining_floor_mesh(lo, hi)
    return slab_v, slab_f, {
        "slab_bbox_mm": [lo.tolist(), hi.tolist()],
        "slab_faces": len(slab_f),
        "slab_cap_grid_xy": cap_grid,
        "horizontal_padding_mm": 5.0 * cfg.R,
        "depth_mm": 3.0 * cfg.R,
        "machining_plane_mm": float(z_m),
    }


def _complete_floor_report(report, vertices, faces, roi):
    lo, hi = report["slab_bbox_mm"]
    return {
        **report,
        "post_union_top_cap": _cap_summary(vertices, faces, hi[2]),
        "post_union_bottom_cap": _cap_summary(vertices, faces, lo[2]),
        "roi_bbox_mm": roi.tolist() if roi is not None else None,
        "D_vertices": len(vertices),
        "D_faces": len(faces),
    }


def prepare_machining_D(V_D, F_D, V_A, F_A, z_m, cfg, *, diagnostic_dir=None,
                        query_device=None, return_query=False, boolean_backend="manifold"):
    """Combine the guard shell and slab with full postchecks.

    Slab bounds use the coordinate extremes of the old D and guard operand.
    These are exactly the axis-aligned bounds of their union, so the slab
    dimensions are identical to a staged A2 repair followed by slab union.
    """
    started = perf_counter()
    points, labels = material_samples(V_A, F_A, z_m, return_labels=True)
    phi_before = ExactDQuery(V_D, F_D).signed_distance(points) + cfg.R
    before = _violation_counts(phi_before, labels, -1e-6)
    before_acceptance = _violation_counts(phi_before, labels, 1e-6)
    timing = {"material_input_probe_seconds": perf_counter() - started}
    mask = phi_before > -1e-6

    tick = perf_counter()
    extent = np.vstack((V_D.min(axis=0), V_D.max(axis=0)))
    guard_bbox = None
    guard_v = np.empty((0, 3), dtype=np.float64)
    guard_f = np.empty((0, 3), dtype=np.int64)
    guard_count = 0
    guard_report = {}
    if mask.any():
        guard_points = np.unique(points[mask], axis=0)
        guard_v, guard_f = _guard_balls(guard_points, cfg, stats=guard_report)
        guard_bbox = np.vstack((guard_v.min(axis=0), guard_v.max(axis=0)))
        extent = np.vstack((extent, guard_bbox))
        guard_count = len(guard_points)
    timing["guard_operand_seconds"] = perf_counter() - tick

    tick = perf_counter()
    slab_v, slab_f, floor = _floor_operand(extent, z_m, cfg)
    add_v = np.vstack((guard_v, slab_v))
    add_f = np.vstack((guard_f, slab_f + len(guard_v)))
    timing["floor_operand_seconds"] = perf_counter() - tick

    tick = perf_counter()
    v, f, roi, audit = boolean_union_D(
        V_D, F_D, add_v, add_f, additions_overlap=bool(guard_count),
        diagnostic_dir=diagnostic_dir, return_report=True, backend=boolean_backend,
        guard_shape=(len(guard_v), len(guard_f)))
    timing["combined_boolean_seconds"] = perf_counter() - tick

    tick = perf_counter()
    query = ExactDQuery(v, f, device=query_device, machining_plane_mm=z_m)
    timing["post_union_query_build_seconds"] = perf_counter() - tick
    tick = perf_counter()
    phi_after = query.signed_distance(points) + cfg.R
    reference = phi_after >= -2e-6
    if query_device is not None and np.any(reference):
        cpu = ExactDQuery(v, f, machining_plane_mm=z_m)
        phi_after[reference] = cpu.signed_distance(points[reference]) + cfg.R
    after = _violation_counts(phi_after, labels, -1e-6)
    timing["material_post_union_probe_seconds"] = perf_counter() - tick
    if after["total"]:
        raise RuntimeError(f"Prepared machining D left {after['total']} material violations")

    material = {
        "sample_count": len(points), "before": before, "after": after,
        "before_acceptance_threshold": before_acceptance,
        "guard_ball_count": guard_count,
        "after_acceptance_threshold": _violation_counts(phi_after, labels, 1e-6),
        "guards": dict(guard_report, faces=len(guard_f), original_faces=1280*guard_count),
        "boolean_audit": audit,
        "preparation_times": timing,
        "guard_operand_bbox_mm": guard_bbox.tolist() if guard_bbox is not None else None,
        "roi_bbox_mm": roi.tolist() if roi is not None else None,
        "roi_includes_floor": True,
        "after_geometry": "D union with enclosing guard shell and machining slab",
        "post_union_reference_rechecks": int(reference.sum()) if query_device is not None else 0,
    }
    floor = _complete_floor_report(floor, v, f, roi)
    floor["shares_audited_union_with_material_guards"] = True
    timing["total_seconds"] = perf_counter() - started
    result = (v, f, material, floor, timing)
    return (*result, query) if return_query else result
