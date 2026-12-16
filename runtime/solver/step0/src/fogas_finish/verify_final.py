"""Independent acceptance for the final auxiliary solid and optional mesh."""
from dataclasses import dataclass, replace
from contextlib import nullcontext
from pathlib import Path
import time

import igl
import numpy as np
from scipy.spatial import cKDTree

from .config import CLEAR, COLLIDE
from .d_boolean import audit_mesh
from .exact_geometry import ExactDQuery, material_samples, project_contacts_to_C
from .io_bridge import write_json, write_npz, write_ply
from .optix_two_stage import TwoStageDetector, tool_field

CONTACT_TOL_MM = 1e-6
CENTRE_TOL_MM = 1e-7
MODEL_CUT_MM = 1e-4
BALL_FLOOR_TOL_MM = 1e-6
INCREMENTAL_SITE_TOL_MM = 0.001
FEATHER_PROJECTION_TOL_MM = 1e-7


def region_mask(points, regions):
    mask = np.zeros(len(points), dtype=bool)
    for lo, hi in regions:
        mask |= ((points >= lo) & (points <= hi)).all(axis=1)
    return mask


def tool_reaches_regions(centres, choices, axes, regions, cfg):
    """Conservative world-space overlap of each unbounded withdrawal volume."""
    mask = np.zeros(len(centres), dtype=bool)
    valid = np.flatnonzero((choices >= 0) & np.isfinite(centres).all(axis=1))
    q = centres[valid]
    u = axes[choices[valid]]
    radius = cfg.H + cfg.delta_clear
    radial = radius * np.sqrt(np.maximum(0., 1. - u*u))
    # The centreline starts at q. Inflating the entire centreline by the
    # largest tool radius covers both the shaft and the displaced holder.
    lo = np.where(u < 0., -np.inf, q - radial)
    hi = np.where(u > 0., np.inf, q + radial)
    for a, b in regions:
        candidate = ((lo <= b) & (hi >= a)).all(axis=1)
        mid, half = (a+b)/2., (b-a)/2.
        local = mid - q
        axial = np.einsum('ij,ij->i', local, u)
        rho = np.linalg.norm(local - axial[:, None] * u, axis=1)
        r_box = np.linalg.norm(half)
        candidate &= (axial >= -r_box) & (rho <= radius + r_box)
        mask[valid] |= candidate
    return mask


@dataclass
class Contacts:
    seeds: np.ndarray
    p: np.ndarray
    q: np.ndarray
    normal: np.ndarray
    baseline_id: np.ndarray
    axis: np.ndarray
    status: np.ndarray
    witness: np.ndarray
    site_id: np.ndarray = None

    def __post_init__(self):
        if self.site_id is None:
            self.site_id = np.asarray(self.baseline_id, dtype=np.int64).copy()
        else:
            ids = np.asarray(self.site_id)
            if ids.shape != (len(self.p),) or not np.issubdtype(ids.dtype, np.integer):
                raise ValueError("Persistent contact identifiers must be integer rows")
            self.site_id = ids.astype(np.int64, copy=False)

    def take(self, index):
        return Contacts(*(x[index].copy() for x in vars(self).values()))

    @classmethod
    def concatenate(cls, left, right):
        return cls(*(np.concatenate((a, b)) for a, b in
                     zip(vars(left).values(), vars(right).values())))

    @property
    def valid(self):
        return np.isfinite(self.p).all(axis=1) & np.isfinite(self.q).all(axis=1)

    def save(self, path):
        write_npz(path, compressed=False, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            names = (name for name in cls.__dataclass_fields__ if name != "site_id")
            site_ids = data["site_id"] if "site_id" in data else None
            return cls(*(data[name] for name in names), site_id=site_ids)


def projected_contacts(seeds, d_query, z_m, cfg, baseline_ids=None, *, site_ids=None):
    p, q, n = project_contacts_to_C(seeds, d_query, z_m, cfg.R)
    count = len(seeds)
    ids = np.full(count, -1, dtype=np.int64) if baseline_ids is None else baseline_ids
    return Contacts(seeds, p, q, n, ids, np.full(count, -1, np.int32),
                    np.full(count, COLLIDE, np.int8), np.full((count, 3), np.nan), site_ids)


def _polygon_halfspace(poly, axis, value, above):
    if not len(poly):
        return poly
    signed = (poly[:, axis] - value) * (1 if above else -1)
    result = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if signed[i] >= 0:
            result.append(poly[i])
        if (signed[i] < 0 < signed[j]) or (signed[j] < 0 < signed[i]):
            t = signed[i] / (signed[i] - signed[j])
            point = poly[i] + t * (poly[j] - poly[i])
            point[axis] = value
            result.append(point)
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def _split_triangles(triangles, axis, value, above):
    if not len(triangles):
        return triangles, triangles
    signed = (triangles[:, :, axis] - value) * (1 if above else -1)
    inside = (signed >= 0).all(axis=1)
    outside = (signed <= 0).all(axis=1) & ~inside
    left = [triangles[inside]]
    right = [triangles[outside]]
    for triangle in triangles[~(inside | outside)]:
        for group, side in ((left, above), (right, not above)):
            poly = _polygon_halfspace(triangle, axis, value, side)
            if len(poly) >= 3:
                group.append(np.asarray([[poly[0], poly[i], poly[i+1]]
                                         for i in range(1, len(poly)-1)]))
    return np.concatenate(left), np.concatenate(right)


def _triangle_area(triangles):
    return .5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1)


def sampling_surface(mesh, z_m, regions=None):
    triangles = mesh.vertices[mesh.faces]
    triangles, _ = _split_triangles(triangles, 2, z_m + MODEL_CUT_MM, True)
    total = float(_triangle_area(triangles).sum())
    if regions is None:
        return triangles, total
    result = []
    # Remove the portion already added for each box, so intersections count once.
    for lo, hi in regions:
        candidate = ((triangles.max(axis=1) >= lo) &
                     (triangles.min(axis=1) <= hi)).all(axis=1)
        active = triangles[candidate]
        remainder = [triangles[~candidate]]
        for axis in range(3):
            active, rest = _split_triangles(active, axis, lo[axis], True)
            remainder.append(rest)
            active, rest = _split_triangles(active, axis, hi[axis], False)
            remainder.append(rest)
        result.append(active)
        triangles = np.concatenate(remainder)
    patch = np.concatenate(result) if result else np.empty((0, 3, 3))
    return patch, total


def sample_voronoi(triangles, count, seed, *, relaxation_iters=8):
    """Area-weighted Lloyd relaxation with a float64 nearest-triangle projection."""
    if count == 0:
        return np.empty((0, 3)), {"area_mm2": 0., "count": 0, "seconds": 0.}
    tick = time.perf_counter()
    areas = _triangle_area(triangles)
    triangles = np.ascontiguousarray(triangles[areas > 1e-16])
    areas = areas[areas > 1e-16]
    if not len(areas):
        raise ValueError("A positive Voronoi quota requires a nonempty surface")
    rng = np.random.default_rng(seed)
    prob = areas / areas.sum()

    def draw(n):
        ids = rng.choice(len(triangles), n, p=prob)
        u, v = rng.random((2, n))
        root = np.sqrt(u)
        bary = np.column_stack((1.-root, root*(1.-v), root*v))
        return np.einsum('ni,nij->nj', bary, triangles[ids])

    points = draw(count)
    candidates = draw(8 * count)
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    tree = igl.AABB()
    tree.init(vertices, faces)
    for _ in range(relaxation_iters):
        _, index = cKDTree(points).query(candidates, workers=8)
        sizes = np.bincount(index, minlength=count)
        nonempty = sizes > 0
        targets = points.copy()
        for dim in range(3):
            sums = np.bincount(index, candidates[:, dim], minlength=count)
            targets[nonempty, dim] = sums[nonempty] / sizes[nonempty]
        _, _, points = tree.squared_distance(vertices, faces, targets)
    return points, {"area_mm2": float(areas.sum()), "count": count,
                    "seconds": time.perf_counter() - tick,
                    "relaxation_iters": relaxation_iters, "candidate_multiplier": 8}


def patch_contacts(shells, regions, density, seed, d_query, z_m, cfg, *, quota=None):
    triangles, area = sampling_surface(shells.preview, z_m, regions)
    patch_area = float(_triangle_area(triangles).sum())
    if quota is None:
        quota = max(1, int(np.round(density * patch_area))) if patch_area else 0
    count = quota
    seeds, report = sample_voronoi(triangles, count, seed)
    result = projected_contacts(seeds, d_query, z_m, cfg)
    # Keep the quota and the exterior registrations fixed. Before testing
    # any axes, move a seed whose projection crosses the region boundary
    # toward its closest eligible neighbours on the clipped sampling mesh.
    crossed = result.valid & ~region_mask(result.p, regions)
    good = result.valid & ~crossed
    missing = np.flatnonzero(~good)
    for values in (result.p, result.q, result.normal):
        values[missing] = np.nan
    refilled = 0
    max_seed_shift = 0.
    if len(missing) and np.any(good):
        neighbour_ids = np.flatnonzero(good)
        tree = cKDTree(seeds[neighbour_ids])
        _, closest = tree.query(seeds[missing], k=min(4,len(neighbour_ids)))
        nearby = neighbour_ids[np.asarray(closest).reshape(len(missing), -1)]
        original = seeds[missing].copy()
        for weight in (.08, .22, .45, .7):
            retry = (original[:, None, :] +
                     weight*(seeds[nearby] - original[:, None, :]))
            candidates = projected_contacts(retry.reshape(-1, 3), d_query, z_m, cfg)
            valid = candidates.valid & region_mask(candidates.p, regions)
            valid &= np.linalg.norm(candidates.p - result.p[nearby.ravel()], axis=1) > 1e-9
            valid = valid.reshape(nearby.shape)
            rows = np.flatnonzero(valid.any(axis=1))
            if len(rows):
                columns = np.argmax(valid[rows], axis=1)
                source = rows * nearby.shape[1] + columns
                target = missing[rows]
                for name in ("seeds", "p", "q", "normal"):
                    getattr(result, name)[target] = getattr(candidates, name)[source]
                refilled += len(rows)
                max_seed_shift = max(max_seed_shift, float(np.linalg.norm(
                    candidates.seeds[source]-original[rows],axis=1).max()))
                keep = ~valid.any(axis=1)
                missing, nearby, original = missing[keep], nearby[keep], original[keep]
                if not len(missing):
                    break
    report.update(total_surface_area_mm2=area, density_sites_per_mm2=density,
                  patch_sites_per_mm2=count/patch_area if patch_area else 0.,
                  crossed_region_boundary=int(crossed.sum()),
                  geometry_refilled_slots=refilled, max_refill_seed_shift_mm=max_seed_shift,
                  unresolved_projection_slots=len(missing))
    return result, report



def _validate_incremental_tolerance(tolerance_mm):
    if not np.isfinite(tolerance_mm) or tolerance_mm < CONTACT_TOL_MM:
        raise ValueError("Invalid incremental site tolerance")


def _center_constraints(p, q, signed, z_m, radius, *, tolerance_mm=CONTACT_TOL_MM):
    gap = np.linalg.norm(p - q, axis=1)
    return (np.isfinite(q).all(axis=1) & (q[:, 2] >= z_m)
            & (signed >= -min(CENTRE_TOL_MM, tolerance_mm)) & (signed <= tolerance_mm)
            & (np.abs(gap - radius) <= tolerance_mm))


def _center_validity(p, q, d_query, z_m, radius, *, with_distance=False,
                     tolerance_mm=CONTACT_TOL_MM):
    finite = np.isfinite(q).all(axis=1)
    signed = np.full(len(q), np.nan)
    if finite.any():
        signed[finite] = d_query.signed_distance(q[finite])
    valid = _center_constraints(p, q, signed, z_m, radius, tolerance_mm=tolerance_mm)
    return (valid, signed) if with_distance else valid


def _feather_evidence(contacts, rows, p, q, gap, projected_gap, reasons, original_q_signed):
    def coordinates(values):
        return np.where(np.isfinite(values), values, None).tolist()

    return {
        "site_ids": contacts.site_id[rows].tolist(),
        "p_before_mm": coordinates(contacts.p[rows]),
        "q_before_mm": coordinates(contacts.q[rows]),
        "p_after_mm": coordinates(p),
        "q_after_mm": coordinates(q),
        "phi_before_mm": gap[rows].tolist(),
        "phi_after_mm": projected_gap.tolist(),
        "trigger_reason": reasons[rows].tolist(),
        "q_before_signed_mm": coordinates(original_q_signed[rows]),
    }


def _feather_projections(contacts, rows, d_query, z_m, cfg):
    """Find unconstrained erosion roots with independently measured residual."""
    if not len(rows):
        return (np.empty((0, 3)), np.empty((0, 3)), np.empty(0),
                np.empty(0, dtype=bool), np.empty(0, dtype=bool))
    p, q, _ = project_contacts_to_C(contacts.p[rows], d_query, z_m, cfg.R,
                                    require_above_plane_center=False,
                                    clip_to_machining_plane=False)
    finite = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1)
    gap = np.full(len(rows), np.nan)
    gap[finite] = d_query.signed_distance(p[finite]) + cfg.R
    verified = (finite & (np.abs(gap) <= FEATHER_PROJECTION_TOL_MM)
                & (np.abs(np.linalg.norm(p-q, axis=1)-cfg.R) <= FEATHER_PROJECTION_TOL_MM))
    foot = np.flatnonzero(verified)
    if len(foot):
        verified[foot] &= np.abs(d_query.signed_distance(q[foot])) <= FEATHER_PROJECTION_TOL_MM
    floor = verified & (p[:, 2] <= z_m + MODEL_CUT_MM)

    candidates = np.flatnonzero(verified & ~floor)
    usable = np.zeros(len(rows), dtype=bool)
    if len(candidates):
        guard = 256 * np.finfo(float).eps * max(1., abs(z_m), np.abs(q[candidates]).max())
        snap = candidates[(q[candidates, 2] < z_m) & (q[candidates, 2] >= z_m - guard)]
        q[snap, 2] = z_m
        usable[candidates] = _center_validity(p[candidates], q[candidates], d_query, z_m, cfg.R,
                                               tolerance_mm=FEATHER_PROJECTION_TOL_MM)

    # A failed unconstrained search is not a floor certificate. Try the
    # existing feasible-plane projection for such live feather rows.
    retry = np.flatnonzero(~usable & ~floor)
    if len(retry):
        trial_p, trial_q, _ = project_contacts_to_C(contacts.p[rows[retry]], d_query, z_m, cfg.R)
        finite = np.isfinite(trial_p).all(axis=1) & np.isfinite(trial_q).all(axis=1)
        j = np.flatnonzero(finite)
        trial_gap = d_query.signed_distance(trial_p[j]) + cfg.R
        valid = ((np.abs(trial_gap) <= FEATHER_PROJECTION_TOL_MM)
                 & (trial_p[j, 2] > z_m + MODEL_CUT_MM)
                 & _center_validity(trial_p[j], trial_q[j], d_query, z_m, cfg.R,
                                    tolerance_mm=FEATHER_PROJECTION_TOL_MM))
        target = retry[j[valid]]
        p[target], q[target], gap[target] = trial_p[j[valid]], trial_q[j[valid]], trial_gap[valid]
        usable[target] = True
    return p, q, gap, usable, floor


def retain_geometric_contacts(contacts, d_query, z_m, cfg, *,
                              tolerance_mm=INCREMENTAL_SITE_TOL_MM):
    """Keep stable registrations, reproject the feather band and retire buried sites."""
    _validate_incremental_tolerance(tolerance_mm)
    if (contacts.site_id < 0).any() or len(np.unique(contacts.site_id)) != len(contacts.p):
        raise ValueError("Incremental retention requires unique active site identifiers")
    finite_p = np.isfinite(contacts.p).all(axis=1)
    gap = np.full(len(contacts.p), np.nan)
    gap[finite_p] = d_query.signed_distance(contacts.p[finite_p]) + cfg.R
    if np.any(gap > tolerance_mm):
        row = int(np.nanargmax(gap))
        raise ValueError(
            f"Previous contact {contacts.site_id[row]} now lies outside C by {gap[row]:.9g} mm"
        )
    buried = gap < -tolerance_mm
    shallow = (gap >= -tolerance_mm) & (gap < -CONTACT_TOL_MM)
    contact_valid = ((np.abs(gap) <= CONTACT_TOL_MM)
                     & (contacts.p[:, 2] > z_m + MODEL_CUT_MM))
    tested = np.flatnonzero(shallow | contact_valid)
    original_q_valid = np.zeros(len(contacts.p), dtype=bool)
    original_q_signed = np.full(len(contacts.p), np.nan)
    original_q_valid[tested], original_q_signed[tested] = _center_validity(
        contacts.p[tested], contacts.q[tested], d_query, z_m, cfg.R, with_distance=True,
    )
    invalid_centres = contact_valid & ~original_q_valid
    reasons = np.where(invalid_centres, "invalid_preserved_center", "shallow_contact")
    feather = np.flatnonzero(shallow | invalid_centres)
    p, q, projected_gap, moved, floor = _feather_projections(contacts, feather, d_query, z_m, cfg)
    changed_rows = feather[moved]
    floor_rows = feather[floor]
    retired = buried.copy()
    retired[floor_rows] = True
    retained = contacts.take(~retired)
    old_rows = np.flatnonzero(~retired)
    moved_local = np.searchsorted(old_rows, changed_rows)
    changed = np.zeros(len(retained.p), dtype=bool)
    changed[moved_local] = True
    retained.p[moved_local] = p[moved]
    retained.q[moved_local] = q[moved]
    delta = retained.q[moved_local] - retained.p[moved_local]
    retained.normal[moved_local] = delta / np.linalg.norm(delta, axis=1)[:, None]

    stable = (gap[old_rows] >= -CONTACT_TOL_MM) & ~changed
    eligible = changed | (contact_valid[old_rows] & original_q_valid[old_rows])

    ineligible = ~eligible
    reset = ineligible | changed
    # Both stable and feather branches preserve the original axis. New
    # feather coordinates must be retested with that axis as a warm start.
    retained.status[reset] = COLLIDE
    retained.witness[reset] = np.nan
    stale = np.flatnonzero(stable & ineligible)
    stale_q = retained.q[stale]
    finite = np.isfinite(stale_q).all(axis=1)
    q_gap = np.full(len(stale), np.nan)
    q_gap[finite] = d_query.signed_distance(stale_q[finite])
    preserved_blockers = [
        dict(site_id=int(retained.site_id[i]), p_mm=retained.p[i].tolist(),
             q_mm=np.where(np.isfinite(retained.q[i]), retained.q[i], None).tolist(),
             original_axis=int(retained.axis[i]), phi_before_mm=float(gap[old_rows[i]]),
             q_signed_distance_mm=float(d) if np.isfinite(d) else None)
        for i, d in zip(stale, q_gap)
    ]
    failed = feather[~moved & ~floor]
    repaired_centres = changed_rows[invalid_centres[changed_rows]]
    failed_centres = failed[invalid_centres[failed]]
    report = {
        "previous_active_count": len(contacts.p),
        "retained_count": len(retained.p),
        "buried_count": int(buried.sum()),
        "buried_ids": contacts.site_id[buried].tolist(),
        "retired_ids": contacts.site_id[retired].tolist(),
        "feather_floor_retired_count": int(floor.sum()),
        "feather_floor_retired_ids": contacts.site_id[floor_rows].tolist(),
        "feather_floor_retired": _feather_evidence(
            contacts, floor_rows, p[floor], q[floor], gap, projected_gap[floor],
            reasons, original_q_signed),
        "reprojected_count": int(moved.sum()),
        "reprojected_ids": contacts.site_id[changed_rows].tolist(),
        "reprojected": _feather_evidence(
            contacts, changed_rows, p[moved], q[moved], gap, projected_gap[moved],
            reasons, original_q_signed),
        "rebound_count": int(moved.sum()),
        "rebound_ids": contacts.site_id[changed_rows].tolist(),
        "ineligible_count": int(ineligible.sum()),
        "ineligible_ids": retained.site_id[ineligible].tolist(),
        "shallow_buried_ids": contacts.site_id[failed[shallow[failed]]].tolist(),
        "feather_projection_failed_ids": contacts.site_id[failed].tolist(),
        "invalid_center_requested_ids": contacts.site_id[invalid_centres].tolist(),
        "invalid_center_repaired_ids": contacts.site_id[repaired_centres].tolist(),
        "invalid_center_unresolved_ids": contacts.site_id[failed_centres].tolist(),
        "preserved_a1_blockers": preserved_blockers,
        "tolerance_mm": float(tolerance_mm),
    }
    return retained, changed, report


def _delta_surface_triangles(preview, old_query, new_query, z_m, cfg, regions, tolerance_mm):
    triangles = preview.vertices[preview.faces]
    if regions is not None:
        lo, hi = triangles.min(axis=1), triangles.max(axis=1)
        candidate = np.zeros(len(triangles), dtype=bool)
        # The conservative erosion-support boxes cull distant preview faces.
        # A lattice-cell halo avoids excluding an eligible exact projection
        # merely because the preview face lies on the other side of its box.
        halo = np.sqrt(3.) * cfg.base_h_mm
        for a, b in regions:
            candidate |= ((hi >= a - halo) & (lo <= b + halo)).all(axis=1)
        triangles = triangles[candidate]
    triangles, _ = _split_triangles(triangles, 2, z_m + MODEL_CUT_MM, True)
    positive = _triangle_area(triangles) > 1e-16
    triangles = triangles[positive]
    centres = triangles.mean(axis=1)
    p, q, _ = project_contacts_to_C(centres, new_query, z_m, cfg.R)
    projected = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1)
    eligible = np.zeros(len(triangles), dtype=bool)
    eligible[projected] = old_query.signed_distance(p[projected]) + cfg.R > tolerance_mm
    return triangles[eligible], len(triangles), int((~projected).sum())


def sample_delta_contacts(preview, old_query, new_query, z_m, cfg, density, seed, first_site_id,
                          *, increment_regions=None, tolerance_mm=INCREMENTAL_SITE_TOL_MM):
    """Sample the newly exposed part of the exact current erosion.

    Preview triangle areas set the proposal count. Both the triangle
    centroid and each accepted site are projected onto current C before
    applying the old-D distance criterion. Refill uses geometry alone.
    """
    _validate_incremental_tolerance(tolerance_mm)
    if (not np.isfinite(density) or density <= 0 or
            not isinstance(first_site_id, (int, np.integer)) or first_site_id < 0):
        raise ValueError("Invalid incremental sampling density or first site identifier")
    started = time.perf_counter()
    triangles, candidates, failed_centroids = _delta_surface_triangles(
        preview, old_query, new_query, z_m, cfg, increment_regions, tolerance_mm,
    )
    areas = _triangle_area(triangles)
    area = float(areas.sum())
    target = max(1, int(np.round(density * area))) if area > 0. else 0
    seeds, _ = sample_voronoi(triangles, target, seed)
    accepted = projected_contacts(seeds[:0], new_query, z_m, cfg)
    rng = np.random.default_rng(seed)
    seen = set()
    minimum_old_gap = np.inf
    rejected_geometrically = 0
    attempted = 0
    refill_count = 0
    for attempt in range(9):
        if attempt and len(accepted.p) < target:
            # Use the same area-weighted proposal surface for replacements.
            count = max(16, 3 * (target - len(accepted.p)))
            draw = rng.choice(len(triangles), count, p=areas / area)
            u, v = rng.random((2, count))
            weight = np.sqrt(u)
            bary = np.column_stack((1.-weight, weight*(1.-v), weight*v))
            seeds = np.einsum("ni,nij->nj", bary, triangles[draw])
        if len(accepted.p) == target:
            break
        trial = projected_contacts(seeds, new_query, z_m, cfg)
        attempted += len(seeds)
        valid = np.flatnonzero(trial.valid)
        old_gap = old_query.signed_distance(trial.p[valid]) + cfg.R
        new_in_old = old_gap > tolerance_mm
        rejected_geometrically += len(seeds) - int(new_in_old.sum())
        chosen = []
        for row, gap in zip(valid[new_in_old], old_gap[new_in_old]):
            key = tuple(trial.p[row])
            if key in seen:
                continue
            seen.add(key)
            chosen.append(row)
            minimum_old_gap = min(minimum_old_gap, float(gap))
            if len(accepted.p) + len(chosen) == target:
                break
        accepted = Contacts.concatenate(accepted, trial.take(np.asarray(chosen, dtype=np.int64)))
        refill_count += len(chosen) if attempt else 0

    accepted.site_id[:] = np.arange(first_site_id, first_site_id+len(accepted.p))
    report = {
        "count": len(accepted.p),
        "target_count": target,
        "area_mm2": area,
        "surface_area_kind": "preview triangle area gated by projected exact centroids",
        "candidate_triangles": candidates,
        "delta_triangles": len(triangles),
        "invalid_centroid_projections": failed_centroids,
        "area_density_sites_per_mm2": density,
        "seeds_attempted": attempted,
        "seeds_rejected_geometrically": rejected_geometrically,
        "geometry_refilled_slots": refill_count,
        "unresolved_projection_slots": target - len(accepted.p),
        "minimum_old_phi_at_added_points_mm": (minimum_old_gap if len(accepted.p) else None),
        "tolerance_mm": float(tolerance_mm),
        "seconds": time.perf_counter() - started,
    }
    return accepted, report


def _max_or_none(values):
    return float(np.max(values)) if len(values) else None


def status_counts(status):
    if np.any((status != CLEAR) & (status != COLLIDE)):
        raise ValueError("Collision verdicts must be 0 or 1")
    return dict(clear=int(np.count_nonzero(status == CLEAR)),
                collide=int(np.count_nonzero(status == COLLIDE)))


def query_registered(scene, contacts, mode="nominal", *, eligible=None):
    status = np.full(len(contacts.p), COLLIDE, np.int8)
    witnesses = np.full_like(contacts.p, np.nan)
    valid = contacts.valid if eligible is None else contacts.valid & eligible
    ids = np.flatnonzero(valid & (contacts.axis >= 0))
    if len(ids):
        result = scene.query(contacts.q[ids], contacts.axis[ids], mode=mode)
        status[ids] = result["status"]
        found = result["status"] == COLLIDE
        witnesses[ids[found]] = result["witness"][found]
    return status, witnesses


def _topology(d_query, preview):
    result = audit_mesh(d_query.V, d_query.F, check_self_intersections=True)
    v, f = preview.vertices, preview.faces
    n_components = int(igl.facet_components(f)[0])
    result = dict(result)
    result["preview_components"] = n_components
    result["floating_components"] = max(0, n_components-1)
    return result



def _lineage_geometry(geometry, z_m):
    if geometry is None or hasattr(geometry, "signed_distance"):
        return geometry
    with np.load(geometry, allow_pickle=False) as snapshot:
        return ExactDQuery(snapshot["V_D"], snapshot["F_D"], machining_plane_mm=z_m)


def _audit_feather_evidence(record, active, geometry, z_m, radius, tolerance_mm, *, floor):
    ids = np.asarray(record.get("site_ids", []))
    if ids.ndim != 1 or (len(ids) and not np.issubdtype(ids.dtype, np.integer)):
        raise ValueError("Feather lineage contains invalid site IDs")
    if not len(ids):
        # An empty branch cannot quietly carry unmatched proof rows.
        if any(len(values) for values in record.values()):
            raise ValueError("Feather lineage lists proof rows without site IDs")
        return ids, np.empty((0,3)), np.empty((0,3))
    if z_m is None or len(np.unique(ids)) != len(ids):
        raise ValueError("Feather lineage requires unique identifiers and its machining plane")
    if any(int(site) not in active for site in ids):
        raise ValueError("Feather lineage refers to an inactive site")
    p0, q0, p1, q1 = (np.asarray(record[key], dtype=np.float64) for key in (
        "p_before_mm", "q_before_mm", "p_after_mm", "q_after_mm",
    ))
    if any(a.shape != (len(ids), 3) for a in (p0, q0, p1, q1)):
        raise ValueError("Feather lineage contains a misaligned projection")
    previous = [active[int(site)] for site in ids]
    if any(not np.array_equal(actual, expected, equal_nan=True) for actual, expected in (
        (p0, np.stack([row[0] for row in previous])),
        (q0, np.stack([row[1] for row in previous])),
    )):
        raise ValueError("Feather lineage changed its prior registration")
    old, new = (np.asarray(record[key], dtype=np.float64)
                for key in ("phi_before_mm", "phi_after_mm"))
    reasons = np.asarray(record.get("trigger_reason", ["shallow_contact"] * len(ids)))
    signed_q0 = np.asarray(record.get("q_before_signed_mm", np.full(len(ids), np.nan)),
                           dtype=np.float64)
    if any(values.shape != (len(ids),) for values in (old, new, reasons, signed_q0)):
        raise ValueError("Feather lineage contains misaligned distance evidence")
    shallow = reasons == "shallow_contact"
    stale = reasons == "invalid_preserved_center"
    old_in_band = ((shallow & (old >= -tolerance_mm) & (old < -CONTACT_TOL_MM))
                   | (stale & (np.abs(old) <= CONTACT_TOL_MM)
                      & (p0[:, 2] > z_m + MODEL_CUT_MM)))
    finite_q0 = np.isfinite(q0).all(axis=1)
    old_q_invalid = ~_center_constraints(p0, q0, signed_q0, z_m, radius)
    if (not np.isfinite(p0).all() or not np.isfinite(p1).all() or not np.isfinite(q1).all()
            or not np.isfinite(old).all() or not np.isfinite(new).all()
            or not old_in_band.all() or (stale & ~old_q_invalid).any()
            or (stale & (finite_q0 != np.isfinite(signed_q0))).any()
            or (np.abs(new) > FEATHER_PROJECTION_TOL_MM).any()
            or (np.abs(np.linalg.norm(p1-q1,axis=1)-radius) > FEATHER_PROJECTION_TOL_MM).any()):
        raise ValueError("Feather lineage violates its original band, centre gate or strict projection residual")
    below = p1[:, 2] <= z_m + MODEL_CUT_MM
    if np.any(below != floor) or (not floor and (q1[:, 2] < z_m).any()):
        raise ValueError("Feather lineage does not support the recorded fixture classification")
    if geometry is not None:
        measured_before = geometry.signed_distance(p0) + radius
        measured_after = geometry.signed_distance(p1) + radius
        centre = geometry.signed_distance(q1)
        historical_band = (
            (shallow & (measured_before >= -tolerance_mm) & (measured_before < -CONTACT_TOL_MM))
            | (stale & (np.abs(measured_before) <= CONTACT_TOL_MM))
        )
        stale_ids = np.flatnonzero(stale)
        prior_valid, prior_signed = _center_validity(
            p0[stale_ids], q0[stale_ids], geometry, z_m, radius, with_distance=True,
        )
        measured_centres = np.isfinite(prior_signed)
        if (not historical_band.all() or prior_valid.any()
                or (np.abs(prior_signed[measured_centres]
                           - signed_q0[stale_ids][measured_centres]) > 0.5*FEATHER_PROJECTION_TOL_MM).any()
                or (np.abs(measured_after) > FEATHER_PROJECTION_TOL_MM).any()
                or (np.abs(centre) > FEATHER_PROJECTION_TOL_MM).any()
                or (np.abs(measured_before-old) > 0.5*FEATHER_PROJECTION_TOL_MM).any()
                or (np.abs(measured_after-new) > 0.5*FEATHER_PROJECTION_TOL_MM).any()):
            raise ValueError("Historical exact D does not verify the recorded feather move")
    return ids, p1, q1


def _audit_incremental_lineage(baseline, contacts, lineage, d_query, radius,
                               *, tolerance_mm=INCREMENTAL_SITE_TOL_MM, z_m=None):
    """Rebuild p/q identities, replay feather moves and certify retired sites."""
    _validate_incremental_tolerance(tolerance_mm)

    def record_sites(rows):
        ids = rows.site_id
        if (ids < 0).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("Incremental lineage requires unique nonnegative site IDs")
        return {int(site): row for site, row in zip(
            ids, zip(rows.p, rows.q, rows.seeds, rows.baseline_id)
        )}

    initial = record_sites(baseline)
    active = initial.copy()
    retired = set()
    buried_points = []
    total_added = 0
    total_feather_moves = 0
    total_floor_retirements = 0
    historical_feather_checks = 0
    for event in lineage:
        ids = np.asarray(event["buried_ids"])
        if ids.ndim != 1 or (len(ids) and not np.issubdtype(ids.dtype, np.integer)):
            raise ValueError("Incremental lineage contains invalid buried IDs")
        for site in ids.tolist():
            if site not in active:
                raise ValueError(f"Incremental lineage cannot retire inactive site {site}")
            p, _, _, _ = active.pop(site)
            retired.add(site)
            buried_points.append(p)
        reprojected = event.get("reprojected", {})
        clipped = event.get("feather_floor_retired", {})
        n_process = len(reprojected.get("site_ids", [])) + len(clipped.get("site_ids", []))
        geometry = _lineage_geometry(event.get("geometry"), z_m) if n_process else None
        moves, p, q = _audit_feather_evidence(
            reprojected, active, geometry, z_m, radius, tolerance_mm, floor=False,
        )
        floor_ids, _, _ = _audit_feather_evidence(
            clipped, active, geometry, z_m, radius, tolerance_mm, floor=True,
        )
        if np.intersect1d(moves, floor_ids).size:
            raise ValueError("A feather site cannot move and retire in the same event")
        for site, point, centre in zip(moves.tolist(), p, q):
            _, _, seed, baseline_id = active[site]
            active[site] = (point, centre, seed, baseline_id)
        for site in floor_ids.tolist():
            active.pop(site)
            retired.add(site)
        total_feather_moves += len(moves)
        total_floor_retirements += len(floor_ids)
        historical_feather_checks += n_process if geometry is not None else 0
        added = event["added"]
        if not isinstance(added, Contacts):
            added = Contacts.load(added)
        addition = record_sites(added)
        if addition.keys() & (active.keys() | retired) or (added.baseline_id >= 0).any():
            raise ValueError("Incremental lineage reused an observed site ID")
        if not added.valid.all():
            raise ValueError("Incremental lineage contains an invalid new site")
        active.update(addition)
        total_added += len(addition)

    actual = record_sites(contacts)
    if actual.keys() != active.keys():
        raise ValueError("Final active site IDs differ from the incremental lineage")
    if len(contacts.p):
        sources = [active[int(site)] for site in contacts.site_id]
        for i, key in enumerate(("p", "q", "seeds", "baseline_id")):
            expected = np.asarray([row[i] for row in sources])
            if not np.array_equal(getattr(contacts, key), expected, equal_nan=True):
                raise ValueError(f"Incremental lineage changed retained {key} coordinates")
    if buried_points:
        p = np.asarray(buried_points, dtype=np.float64)
        if not np.isfinite(p).all():
            raise ValueError("Incremental lineage retired an unresolved projection")
        gap = d_query.signed_distance(p) + radius
        if np.any(gap >= -tolerance_mm):
            raise ValueError("Incremental lineage retired a site still exposed on final D")
    return {
        "scheme": "persistent contacts with geometric retirement and delta-only additions",
        "initial_sites": len(initial), "added_sites": total_added, "retired_sites": len(retired),
        "active_sites": len(active), "retired_sites_verified_on_final_D": len(buried_points),
        "feather_reprojection_events": total_feather_moves,
        "feather_floor_retirements": total_floor_retirements,
        "historical_feather_geometry_checks": historical_feather_checks,
        "retired_tolerance_mm": float(tolerance_mm),
    }


def verify_final(case, d_query, shells, contacts, regions, cfg, output, *,
                 baseline, sampling, scene=None, lineage=None):
    """Verify fixed registrations and nominal poses on the last committed D."""
    started = time.perf_counter()
    output = Path(output)
    p, q = contacts.p, contacts.q
    valid = contacts.valid
    finite_centres = np.isfinite(q).all(axis=1)
    below_plane = finite_centres & (q[:, 2] < case.z_m - BALL_FLOOR_TOL_MM)
    eligible = valid & ~below_plane
    old = contacts.baseline_id >= 0
    lineage_report = None
    if lineage is not None:
        lineage_report = _audit_incremental_lineage(
            baseline, contacts, lineage, d_query, cfg.R, z_m=case.z_m,
        )
    else:
        expected_ids = baseline.baseline_id[~region_mask(
            np.where(baseline.valid[:, None], baseline.p, baseline.seeds), regions)]
        if not np.array_equal(contacts.baseline_id[old], expected_ids):
            raise ValueError("Outside-region baseline identities changed")
        if np.any(old):
            for actual, initial in ((p, baseline.p), (q, baseline.q)):
                if not np.array_equal(actual[old], initial[expected_ids], equal_nan=True):
                    raise ValueError("Outside-region coordinates changed")
        if int((~old).sum()) != sampling["count"]:
            raise ValueError("Final patch denominator differs from geometry-defined quota")

    tick = time.perf_counter()
    a2_points, labels = material_samples(case.V_A, case.F_A, case.z_m, return_labels=True)
    exact_reference = ExactDQuery(d_query.V, d_query.F, machining_plane_mm=case.z_m)
    a2_gap = d_query.signed_distance(a2_points) + cfg.R
    material_recheck = a2_gap >= -CONTACT_TOL_MM
    if np.any(material_recheck):
        a2_gap[material_recheck] = exact_reference.signed_distance(
            a2_points[material_recheck]) + cfg.R
    a2_bad = a2_gap > CONTACT_TOL_MM
    material_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    contact_err, radius_err, centre_signed = (np.full(len(p), np.nan) for _ in range(3))
    actual_p, actual_q = p[valid], q[valid]
    p_distance = d_query.signed_distance(actual_p)
    q_distance = d_query.signed_distance(actual_q)
    near_p_gate = np.abs(p_distance + cfg.R) >= CONTACT_TOL_MM / 2
    near_q_gate = np.abs(q_distance) >= CENTRE_TOL_MM / 2
    if np.any(near_p_gate):
        p_distance[near_p_gate] = exact_reference.signed_distance(actual_p[near_p_gate])
    if np.any(near_q_gate):
        q_distance[near_q_gate] = exact_reference.signed_distance(actual_q[near_q_gate])
    contact_err[valid] = np.abs(p_distance + cfg.R)
    radius_err[valid] = np.abs(np.linalg.norm(p[valid]-q[valid], axis=1) - cfg.R)
    centre_signed[valid] = q_distance
    centre_bad = centre_signed < -CENTRE_TOL_MM
    off_d_boundary = np.abs(centre_signed) > CONTACT_TOL_MM
    a1_bad = (~valid | (p[:, 2] <= case.z_m + MODEL_CUT_MM) |
              (contact_err > CONTACT_TOL_MM) | (radius_err > CONTACT_TOL_MM) |
              centre_bad | off_d_boundary | below_plane)
    contact_phi = np.full(len(p), np.nan)
    contact_phi[valid] = p_distance + cfg.R
    p_only = ~valid & np.isfinite(p).all(axis=1)
    if p_only.any():
        contact_phi[p_only] = exact_reference.signed_distance(p[p_only]) + cfg.R
    shallow_a1 = a1_bad & (contact_phi >= -INCREMENTAL_SITE_TOL_MM) & (contact_phi < -CONTACT_TOL_MM)
    eligible &= ~a1_bad
    contact_seconds = time.perf_counter()-tick

    reused = scene is not None
    if reused and (scene.d_query is not d_query or scene.shells is not shells):
        raise ValueError("Reusable collision scene must match the final D and shells")
    detection_tick = time.perf_counter()
    context = nullcontext(scene) if reused else TwoStageDetector(d_query, shells, case.axes, case.z_m, cfg)
    with context as scene:
        build_seconds = 0. if reused else time.perf_counter() - detection_tick
        before = scene.stats("nominal") if reused else {}
        query_tick = time.perf_counter()
        state, witnesses = query_registered(scene, contacts, eligible=eligible)
        # Exhaust the direction table for any eligible point that still needs
        # a clearance certificate, including a failed registered axis.
        missing = np.flatnonzero(eligible & (state == COLLIDE))
        geometric_failure = np.zeros(len(p), dtype=bool)
        budget_failure = np.zeros(len(p), dtype=bool)
        leaf_failure = np.zeros(len(p), dtype=bool)
        witness_axes = np.full(len(p), -1, dtype=np.int32)
        if len(missing):
            result = scene.search(q[missing], contacts.normal[missing],
                                  warm_start=contacts.axis[missing],
                                  mode="nominal", contacts=p[missing])
            state[missing] = result["status"]
            witnesses[missing] = result["witness"]
            contacts.axis[missing] = result["best_direction"]
            failures = result["status"] == COLLIDE
            witness_axes[missing] = result["witness_direction"]
            geometric_failure[missing] = failures & result["geometric_collision"]
            budget_failure[missing] = failures & result["budget_collapsed"]
            leaf_failure[missing] = failures & result["leaf_collapsed"]
        detection_seconds = time.perf_counter() - query_tick
        after = scene.stats("nominal")
        detector_stats = {key: value - before.get(key, 0) for key, value in after.items()}
        if "bnb_max_boxes_per_pose" in after:
            detector_stats["bnb_max_boxes_per_pose"] = after["bnb_max_boxes_per_pose"]
        if "bnb_distance_calls" in detector_stats:
            calls = detector_stats["bnb_distance_calls"]
            detector_stats["bnb_distance_mean_batch"] = (
                detector_stats["bnb_distance_points"] / calls if calls else 0.)
    # Keep the zero-level and tolerant protocols on the same registrations.
    # For a CLEAR pose its tested level is a measured upper bound; for a
    # binary denial it supplies no upper bound.
    strict_state, strict_axes = state.copy(), contacts.axis.copy()
    if cfg.epsilon_tol_mm and eligible.any():
        with TwoStageDetector(d_query, shells, case.axes, case.z_m,
                              replace(cfg, epsilon_tol_mm=0.)) as strict_scene:
            strict_state, _ = query_registered(strict_scene, contacts, eligible=eligible)
            remaining = np.flatnonzero(eligible & (strict_state != CLEAR))
            if len(remaining):
                check = strict_scene.search(q[remaining], contacts.normal[remaining], mode="nominal",
                                            warm_start=strict_axes[remaining], contacts=p[remaining])
                strict_state[remaining] = check["status"]
                strict_axes[remaining] = check["best_direction"]
        stronger = (strict_state == CLEAR) & (state != CLEAR)
        if np.any(stronger & geometric_failure):
            raise RuntimeError("Zero-clear certificate conflicts with tolerant collision witness")
        state[stronger] = CLEAR
        contacts.axis[stronger] = strict_axes[stronger]
        witnesses[stronger] = np.nan
        budget_failure[stronger] = leaf_failure[stronger] = False
    penetration_upper = np.where(strict_state == CLEAR, 0.,
                                 np.where(state == CLEAR, cfg.epsilon_tol_mm, np.nan))
    joint_depth = np.full(len(p), np.nan)
    at = np.flatnonzero(geometric_failure)
    if len(at):
        points = witnesses[at]
        workpiece = np.maximum(d_query.signed_distance(points)+cfg.R, case.z_m-points[:, 2])
        tool = tool_field(points, q[at], case.axes[witness_axes[at]], cfg)
        joint_depth[at] = -np.maximum(workpiece, tool)
        if not np.all(joint_depth[at] > cfg.epsilon_tol_mm):
            raise RuntimeError("Witness failed the physical joint penetration threshold")
    topology_start = time.perf_counter()
    try:
        topology = _topology(d_query, shells.preview)
        topology_pass = topology["floating_components"] == 0
    except (ValueError, RuntimeError) as exc:
        topology = {"error": str(exc)}
        topology_pass = False
        write_ply(output/"topology_failure.ply", d_query.V, d_query.F)
    topology_seconds = time.perf_counter() - topology_start

    a2_summary = {}
    for group in ("vertex", "edge_midpoint", "face_centroid"):
        selected = labels == group
        a2_summary[group] = dict(samples=int(selected.sum()),
                                 violations=int((selected & a2_bad).sum()))
    def bad_rows(mask, coordinates, limit=12):
        return [dict(index=int(i), point_mm=coordinates[i].tolist())
                for i in np.flatnonzero(mask)[:limit]]

    contacts.status[:] = state
    contacts.witness[:] = witnesses
    counts = status_counts(state)
    groups = (("outside_old", old), ("inside_new", ~old)) if lineage is None else (
        ("retained_initial", old), ("incrementally_added", ~old),
    )
    partition = {name: dict(count=int(mask.sum()), **status_counts(state[mask]),
                           a1_failures=int((a1_bad & mask).sum()),
                           below_zm_ball_centers=int((below_plane & mask).sum()),
                           ball_penetrations=int((centre_bad & mask).sum()))
                 for name, mask in groups}
    passed = bool(len(p) and not (a1_bad.any() or a2_bad.any() or
                                   counts["collide"]) and topology_pass)
    write_npz(output/"verification_witnesses.npz", compressed=False,
              p_mm=p, q_mm=q, axis=contacts.axis,
              baseline_id=contacts.baseline_id, site_id=contacts.site_id, nominal_status=state,
              nominal_witness_mm=witnesses, witness_axis=witness_axes,
              witness_joint_depth_mm=joint_depth, strict_zero_status=strict_state, strict_zero_axis=strict_axes,
              certified_penetration_upper_mm=penetration_upper, a1_failure=a1_bad,
              geometric_collision=geometric_failure, budget_collapsed=budget_failure,
              leaf_collapsed=leaf_failure,
              below_zm_ball_center=below_plane,
              contact_residual_mm=contact_err, contact_signed_phi_mm=contact_phi,
              ball_radius_residual_mm=radius_err,
              centre_signed_distance_mm=centre_signed, material_violations_mm=a2_points[a2_bad],
              material_violation_depth_mm=a2_gap[a2_bad])
    return dict(accepted=passed, geometry_accepted=passed,
                authority="float64 auxiliary triangle mesh D; exact-distance erosion and machining half-space",
                physical_units="mm", machining_plane_mm=case.z_m,
                below_zm_ball_centers=int(below_plane.sum()),
                denominator=int(len(p)), partition=partition, sampling=sampling,
                **({"incremental_lineage": lineage_report} if lineage_report is not None else {}),
                collision=dict(mode="nominal", **counts, detector=detector_stats,
                               epsilon_tol_mm=cfg.epsilon_tol_mm,
                               strict_zero_clear=int((strict_state == CLEAR).sum()),
                               strict_zero_fraction=float((strict_state == CLEAR).mean()) if len(p) else None,
                               maximum_certified_penetration_upper_mm=(float(penetration_upper.max())
                                   if len(p) and np.isfinite(penetration_upper).all() else None),
                               maximum_witness_joint_depth_mm=_max_or_none(joint_depth[at]),
                               confirmed_collision_points=int(geometric_failure.sum()),
                               budget_collapsed_points=int(budget_failure.sum()),
                               leaf_collapsed_points=int(leaf_failure.sum()),
                               ineligible_points=int((~eligible).sum()),
                               fixture_exclusion_mm=MODEL_CUT_MM,
                               clear_fraction=counts["clear"]/len(p) if len(p) else None,
                               sample_failures=bad_rows(state != CLEAR,
                                   np.where(valid[:, None], p, contacts.seeds))),
                a1=dict(samples=int(len(p)), failures=int(a1_bad.sum()),
                        shallow_a1_failures=int(shallow_a1.sum()),
                        shallow_a1_witnesses=bad_rows(shallow_a1, p),
                        projection_failures=int((~valid).sum()),
                        ball_penetrations=int(centre_bad.sum()),
                        below_zm_ball_centers=int(below_plane.sum()),
                        distance_reference_rechecks=int(near_p_gate.sum()+near_q_gate.sum()),
                        ball_center_floor_tolerance_mm=BALL_FLOOR_TOL_MM,
                        min_ball_center_z_mm=(float(q[finite_centres, 2].min())
                                              if np.any(finite_centres) else None),
                        below_zm_witnesses=bad_rows(below_plane, q),
                        max_contact_error_mm=_max_or_none(contact_err[valid]),
                        max_radius_error_mm=_max_or_none(radius_err[valid]),
                        sample_failures=bad_rows(a1_bad,
                            np.where(valid[:, None], p, contacts.seeds))),
                a2=dict(samples=int(len(a2_points)), violations=int(a2_bad.sum()),
                        distance_reference_rechecks=int(material_recheck.sum()),
                        max_violation_mm=float(np.maximum(0, a2_gap).max(initial=0)),
                        groups=a2_summary, sample_failures=bad_rows(a2_bad, a2_points)),
                topology=dict(passed=topology_pass, **topology),
                timing=dict(independent_scene_build_seconds=build_seconds,
                            scene_reused=reused,
                            nominal_material_seconds=material_seconds,
                            nominal_contact_seconds=contact_seconds,
                            nominal_detection_seconds=detection_seconds,
                            topology_seconds=topology_seconds,
                            verification_seconds=time.perf_counter()-started))


def verify_export_mesh(case, d_query, registrations, cfg, output):
    """Register and test the explicit mesh on its own triangle geometry."""
    from dataclasses import replace
    from .dual_shell import build_dual_shells
    from .optix_two_stage import open_nominal_scene

    started = time.perf_counter()
    output = Path(output)
    mesh = build_dual_shells(d_query, case.z_m, replace(cfg, shell_subdiv=2)).preview
    write_ply(output/"M_final.ply", mesh.vertices, mesh.faces)
    triangles, area = sampling_surface(mesh, case.z_m)
    seeds, sampling = sample_voronoi(triangles, len(registrations.p), 20261203)
    mesh_query = ExactDQuery(mesh.vertices, mesh.faces, device=cfg.device)
    _, p, face = mesh_query.signed_distance_and_closest(seeds)
    tri = mesh.vertices[mesh.faces[face]]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    q = p + cfg.R * normals
    ball_distance, _, recovered_faces = mesh_query.signed_distance_and_closest(q)
    # The owner triangle supplies a tangent witness by construction. An
    # indistinguishable closest triangle other than the owner is unresolved.
    roundoff = 4096 * np.finfo(float).eps * max(1., float(np.abs(mesh.vertices).max()))
    ball_penetration = ball_distance < cfg.R - roundoff
    ball_uncertain = ((np.abs(ball_distance-cfg.R) <= roundoff) &
                      (recovered_faces != face)) | (p[:, 2] <= case.z_m + MODEL_CUT_MM)
    below_plane = q[:, 2] < case.z_m - BALL_FLOOR_TOL_MM
    state = np.full(len(p), COLLIDE, np.int8)
    choices = np.full(len(p), -1, np.int32)
    witnesses = np.full_like(p, np.nan)
    eligible = ~(ball_penetration | ball_uncertain | below_plane)
    pending = np.flatnonzero(eligible)
    order = np.argsort(-(normals[pending] @ case.axes.T), axis=1)
    scene = open_nominal_scene(mesh.vertices, mesh.faces, cfg, axes=case.axes)
    try:
        for rank in range(len(case.axes)):
            active = np.flatnonzero(choices[pending] < 0)
            if not len(active):
                break
            ids = pending[active]
            axes = order[active, rank]
            results = scene.query(q[ids], axes)
            status = results["status"]
            ok = status == CLEAR
            choices[ids[ok]] = axes[ok]
            bad = (status == COLLIDE) & np.isfinite(results["witness"]).all(axis=1)
            witnesses[ids[bad]] = results["witness"][bad]
    finally:
        scene.close()
    state[choices >= 0] = CLEAR
    try:
        topology = audit_mesh(mesh.vertices, mesh.faces, check_self_intersections=True)
        topology_pass = True
    except (RuntimeError, ValueError) as exc:
        topology_pass = False
        topology = {"error": str(exc)}
    counts = status_counts(state)
    report = dict(accepted=bool(len(p) and counts["clear"] == len(p) and topology_pass),
                  geometry="explicit exported mesh", spacing_mm=cfg.base_h_mm/2.,
                  denominator=len(p), sampling=dict(sampling, area_mm2=area),
                  below_zm_ball_centers=int(below_plane.sum()),
                  ball_penetrations=int(ball_penetration.sum()),
                  ball_uncertain=int(ball_uncertain.sum()), **counts,
                  topology=dict(passed=topology_pass, **topology),
                  seconds=time.perf_counter()-started)
    write_npz(output/"mesh_verification_witnesses.npz", p_mm=p, q_mm=q, axis=choices,
              status=state, witness_mm=witnesses, ball_distance_mm=ball_distance)
    write_json(output/"mesh_acceptance_report.json", report)
    return report
