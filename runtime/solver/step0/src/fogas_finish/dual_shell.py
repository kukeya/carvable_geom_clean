"""Sparse, Lipschitz-certified marching-cubes proxies of the D erosion."""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from skimage.measure import marching_cubes


# Each active tile has eight cells on each side. Coarse tiles rule out distant
# space before any fine-grid samples are allocated.
_BLOCK_CELLS = 8
_COARSE_BLOCKS = 4
_FINE_OFFSETS = np.asarray(list(product(range(_BLOCK_CELLS + 1), repeat=3)))
_CHILD_OFFSETS = np.asarray(list(product(range(_COARSE_BLOCKS), repeat=3)))
_SAMPLE_BATCH = 262_144


@dataclass(frozen=True)
class ShellMesh:
    vertices: np.ndarray
    faces: np.ndarray

    @property
    def bounds(self):
        return np.stack((self.vertices.min(axis=0), self.vertices.max(axis=0)))


@dataclass(frozen=True)
class _Tile:
    # Field-centre bounds are retained even when the tile has no shell facets.
    center_field: float
    meshes: tuple


@dataclass(frozen=True)
class DualShells:
    outer: ShellMesh
    inner: ShellMesh
    preview: ShellMesh
    epsilon_mm: float
    h_mm: float
    z_m: float
    cfg: object
    tiles: dict
    coarse: dict
    changed_tiles: int
    origin_mm: object = None
    lattice: object = None


@dataclass(frozen=True)
class _Lattice:
    field: np.ndarray
    origin: np.ndarray
    lower_node: np.ndarray
    h_mm: float
    z_m: float

    def extract(self, level, *, exact_cap=False):
        h = self.h_mm
        plane = -h * (self.lower_node[2] + np.arange(self.field.shape[2]))
        values = np.empty(self.field.shape, dtype=np.float32)
        np.subtract(self.field, level, out=values)
        if exact_cap:
            values[:, :, plane > 0.] = h
        else:
            np.maximum(values, (plane - level).astype(np.float32)[None, None, :], out=values)
        values[values == 0.] = 64 * np.finfo(np.float32).eps * h
        if values.min() >= 0. or values.max() <= 0.:
            return ShellMesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
        v, f, _, _ = marching_cubes(values, 0., gradient_direction='descent',
                                    allow_degenerate=False)
        vertices = self.origin + h * (v.astype(np.float64) + self.lower_node)
        if exact_cap:
            vertices[:, 2] = np.maximum(vertices[:, 2], self.z_m)
        return ShellMesh(vertices, np.ascontiguousarray(f, dtype=np.int64))


def _sample_lattice(query, z_m, spacing, radius, extent, *, xy_origin):
    """Sample only nodes that can affect a requested level.

    All other cells have a certified constant sign at the requested levels.
    A contiguous array lets marching cubes visit the complete boundary once
    instead of starting a separate extractor for every eight-cell tile.
    """
    h = float(spacing)
    origin = np.array([xy_origin, xy_origin, z_m])
    coarse_cells = _COARSE_BLOCKS * _BLOCK_CELLS
    width = coarse_cells * h
    low, high = query.V.min(axis=0), query.V.max(axis=0)
    low[2] = max(low[2], z_m)
    coarse_low = np.floor((low - origin - extent - h) / width).astype(np.int64)
    coarse_high = np.ceil((high - origin + extent + h) / width).astype(np.int64)
    coarse_shape = coarse_high - coarse_low
    if np.any(coarse_shape < 1):
        raise ValueError('no workpiece intersects the machining half-space')
    coarse_keys = _grid_keys(coarse_low, coarse_high)
    coarse_values = _workpiece_field(query, origin + (coarse_keys + .5) * width, z_m, radius)
    coarse_radius = np.sqrt(3.) * width / 2
    coarse_active = np.abs(coarse_values) <= extent + coarse_radius
    keys = (coarse_keys[coarse_active, None, :] * _COARSE_BLOCKS
            + _CHILD_OFFSETS).reshape(-1, 3)
    tile_width = _BLOCK_CELLS * h
    centers = _workpiece_field(query, origin + (keys + .5) * tile_width, z_m, radius)
    tile_radius = np.sqrt(3.) * tile_width / 2
    relevant = np.abs(centers) <= extent + tile_radius

    cells = coarse_shape * coarse_cells
    field = np.full(tuple(cells + 1), extent + h, dtype=np.float64)
    lower_node = coarse_low * coarse_cells
    # Fill unsampled nodes with a certified same-side centre value.
    view_shape = tuple(np.column_stack((coarse_shape, np.full(3, coarse_cells))).ravel())
    view = field[:-1, :-1, :-1].reshape(view_shape)
    view[:] = coarse_values.reshape(tuple(coarse_shape))[:, None, :, None, :, None]
    yz = field.shape[1] * field.shape[2]
    strides = np.array([yz, field.shape[2], 1], np.int64)
    flat = field.ravel()
    offsets = (_FINE_OFFSETS[np.all(_FINE_OFFSETS < _BLOCK_CELLS, axis=1)] @ strides)
    starts = (keys * _BLOCK_CELLS - lower_node) @ strides
    for first in range(0, len(keys), 512):
        sl = slice(first, first + 512)
        flat[starts[sl, None] + offsets] = centers[sl, None]
    needed = np.zeros(flat.size, dtype=bool)
    offsets = _FINE_OFFSETS @ strides
    active_starts = starts[relevant]
    for first in range(0, len(active_starts), 512):
        needed[active_starts[first:first+512, None] + offsets] = True
    packed = np.flatnonzero(needed)
    for first in range(0, len(packed), _SAMPLE_BATCH):
        ids = packed[first:first+_SAMPLE_BATCH]
        nodes = np.column_stack((ids // yz, (ids // field.shape[2]) % field.shape[1],
                                 ids % field.shape[2]))
        pts = origin + (nodes + lower_node) * h
        flat[ids] = query.signed_distance(pts) + radius

    lattice = _Lattice(field, origin, lower_node, h, z_m)
    tiles = {tuple(key): _Tile(float(value), ()) for key, value in
             zip(keys[relevant], centers[relevant])}
    return lattice, tiles, len(keys)


def _build_dense(query, z_m, cfg, preview):
    h = cfg.hp_mm
    eps = np.sqrt(3.) * h
    guard = max(1e-10, 4096 * np.finfo(float).eps *
                max(1., np.abs(query.V).max(), abs(z_m), cfg.R))
    lattice, tiles, visited = _sample_lattice(query, z_m, h, cfg.R, eps + guard,
                                              xy_origin=-cfg.norm_to_mm)
    outer = lattice.extract(eps + guard)
    inner = lattice.extract(-eps - guard)
    return DualShells(outer, inner, preview, eps, h, z_m, cfg, tiles, {}, visited,
                      lattice.origin, lattice)


def _workpiece_field(query, points, z_m, radius):
    parts = []
    for start in range(0, len(points), _SAMPLE_BATCH):
        batch = points[start:start + _SAMPLE_BATCH]
        signed = query.signed_distance(batch)
        parts.append(np.maximum(signed + radius, z_m - batch[:, 2]))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def _grid_keys(low, high):
    return np.asarray(list(product(*(range(lo, hi) for lo, hi in zip(low, high)))), dtype=np.int64)


def _eligible(keys, previous, roi, width):
    if previous is None:
        return np.ones(len(keys), dtype=bool)
    if roi is None:
        return np.asarray([tuple(key) not in previous for key in keys], dtype=bool)
    lo = keys * width
    hi = lo + width
    intersects = np.all((lo <= roi[1]) & (hi >= roi[0]), axis=1)
    retained = np.asarray([tuple(key) in previous for key in keys], dtype=bool)
    return intersects | ~retained


def _extract(field, level, origin, h):
    shifted = field - level
    # Give a lattice-aligned zero a deterministic exterior sign. Preserve
    # the nonzero signs while keeping interpolants off coincident grid nodes
    # by more than the float32 local-coordinate ulp used by Lewiner MC.
    tie = 64 * np.finfo(np.float32).eps * h
    small = np.abs(shifted) < tie
    shifted[small] = np.where(shifted[small] < 0, -tie, tie)
    if np.min(shifted) > 0 or np.max(shifted) < 0:
        return None
    # Passing a zero level makes the sign test stable for the tiny numerical
    # guard used at the two bounding levels. Interpolated vertices remain in
    # their source lattice cells.
    values = shifted.reshape((_BLOCK_CELLS + 1,) * 3)
    local, faces, _, _ = marching_cubes(
        values,
        level=0.0, gradient_direction='descent', allow_degenerate=False,
    )
    local = local.astype(np.float64)
    # Compute shared lattice-edge vertices from the same ordered samples on
    # both sides of a tile boundary. MC's float32 reverse interpolation can
    # differ by one ulp on that edge. Its cell-interior ambiguity vertices
    # are local to a single tile and need no such canonicalization.
    base = np.floor(local).astype(np.int64)
    off_grid = local != base
    on_edge = np.flatnonzero(np.sum(off_grid, axis=1) == 1)
    if len(on_edge):
        axis = off_grid[on_edge].argmax(axis=1)
        lo = base[on_edge]
        hi = lo.copy()
        hi[np.arange(len(hi)), axis] += 1
        fa, fb = values[tuple(lo.T)], values[tuple(hi.T)]
        assert np.all((fa < 0) != (fb < 0))
        local[on_edge, axis] = lo[np.arange(len(lo)), axis] + fa / (fa - fb)
    return local + origin, faces.astype(np.int64, copy=False)


def _weld_tiles(tiles, mesh_index, h):
    vertices = []
    faces = []
    offset = 0
    for tile in tiles.values():
        mesh = tile.meshes[mesh_index]
        if mesh is None:
            continue
        vertices.append(mesh[0])
        faces.append(mesh[1] + offset)
        offset += len(mesh[0])
    if not vertices:
        return ShellMesh(np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64))
    coordinates = np.concatenate(vertices)
    # Every overlap is on a tile plane. Preserve all unique interior vertices;
    # weld only boundaries shared by adjacent marching-cubes calls.
    on_tile_plane = np.any(np.remainder(coordinates, _BLOCK_CELLS) == 0, axis=1)
    boundary_ids = np.flatnonzero(on_tile_plane)
    _, unique_ids, inverse = np.unique(
        coordinates[on_tile_plane], axis=0, return_index=True, return_inverse=True,
    )
    canonical_ids = np.arange(len(coordinates))
    canonical_ids[boundary_ids] = boundary_ids[unique_ids[inverse]]
    keep = canonical_ids == np.arange(len(coordinates))
    vertex_ids = np.cumsum(keep, dtype=np.int64) - 1
    combined = vertex_ids[canonical_ids[np.concatenate(faces)]]
    valid = (combined[:, 0] != combined[:, 1]) & (combined[:, 1] != combined[:, 2]) & (combined[:, 2] != combined[:, 0])
    vertices = coordinates[keep]
    faces = np.ascontiguousarray(combined[valid])
    _audit_tile_seams(vertices, faces)
    return ShellMesh(np.ascontiguousarray(vertices * h), faces)


def _audit_tile_seams(vertices, faces):
    """Require each edge lying on an inter-tile plane to have two incidences."""
    if len(vertices) >= 2**32:
        raise ValueError('shell seam audit interleaved index limit exceeded')
    planes = np.remainder(vertices, _BLOCK_CELLS) == 0
    boundary = planes.any(axis=1)
    edges = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = faces[:, i], faces[:, j]
        candidates = boundary[a] & boundary[b]
        a, b = a[candidates], b[candidates]
        same_plane = np.any(planes[a] & planes[b] & (vertices[a] == vertices[b]), axis=1)
        a, b = a[same_plane], b[same_plane]
        edges.append((np.minimum(a, b).astype(np.uint64) << np.uint64(32)) | np.maximum(a, b).astype(np.uint64))
    _, counts = np.unique(np.concatenate(edges), return_counts=True)
    if np.any(counts != 2):
        raise RuntimeError('dual-shell extraction has unmatched inter-tile edges')


def _build(query, z_m, cfg, previous=None, roi=None, preview=None):
    h = float(cfg.base_h_mm) / cfg.shell_subdiv
    eps = np.sqrt(3.0) * h
    extent = max(1.0, np.abs(query.V).max(), abs(z_m), cfg.R)
    # Strictly larger than a cell diameter, by arithmetic roundoff. This also
    # handles points exactly on the opposite-corner distance bound.
    guard = max(1e-10, 4096 * np.finfo(np.float64).eps * extent)
    coarse_width = _COARSE_BLOCKS * _BLOCK_CELLS * h
    low = query.V.min(axis=0)
    high = query.V.max(axis=0)
    low[2] = max(low[2], z_m)
    # C is bounded by D, and the full coarse-cell border is strictly outside
    # the two requested offset levels.
    lo_key = np.floor((low - eps - h) / coarse_width).astype(np.int64)
    hi_key = np.ceil((high + eps + h) / coarse_width).astype(np.int64)
    coarse_keys = _grid_keys(lo_key, hi_key)
    coarse_old = None if previous is None else previous.coarse
    coarse_changed = _eligible(coarse_keys, coarse_old, roi, coarse_width)
    sampled = _workpiece_field(query, (coarse_keys[coarse_changed] + .5) * coarse_width, z_m, cfg.R)
    if coarse_old is None:
        coarse_values = sampled
    else:
        coarse_values = np.empty(len(coarse_keys), dtype=np.float64)
        coarse_values[coarse_changed] = sampled
        coarse_values[~coarse_changed] = [coarse_old[tuple(key)] for key in coarse_keys[~coarse_changed]]
    coarse = {tuple(key): value for key, value in zip(coarse_keys, coarse_values)}
    # Bands down to -2ε are also useful to the exact verifier when the complete
    # inner-shell tool test certifies its interior clear.
    coarse_active = (coarse_values <= eps + guard + np.sqrt(3) * coarse_width / 2) & (
        coarse_values >= -2 * eps - guard - np.sqrt(3) * coarse_width / 2
    )
    if not np.any(coarse_active):
        empty = _weld_tiles({}, 0, h)
        return DualShells(empty, empty, preview if preview is not None else empty,
                          eps, h, z_m, cfg, {}, coarse, 0)

    keys = (coarse_keys[coarse_active, None, :] * _COARSE_BLOCKS + _CHILD_OFFSETS).reshape(-1, 3)
    tile_width = _BLOCK_CELLS * h
    tile_radius = np.sqrt(3) * tile_width / 2
    tile_old = None if previous is None else previous.tiles
    # The cache contains fine tiles in the potential guard band only. Omitted
    # fine tiles in a previously processed coarse tile can be skipped if their
    # entire coarse parent remains outside the affected ROI.
    fine_changed = _eligible(keys, tile_old, roi, tile_width)
    if previous is not None:
        coarse_sampling = {tuple(key) for key in coarse_keys[coarse_changed]}
        was_active = {tuple(key) for key in coarse_keys[coarse_active] if tuple(key) not in coarse_sampling}
        reuse_empty = np.asarray([
            tuple(key // _COARSE_BLOCKS) in was_active and tuple(key) not in tile_old for key in keys
        ], dtype=bool)
        fine_changed &= ~reuse_empty
    changed = keys[fine_changed]
    centers = _workpiece_field(query, (changed + .5) * tile_width, z_m, cfg.R)
    tiles = {}
    if previous is not None:
        tiles = {tuple(key): tile_old[tuple(key)] for key in keys[~fine_changed] if tuple(key) in tile_old}

    relevant = (centers - tile_radius <= eps + guard) & (centers + tile_radius >= -2 * eps - guard)
    changed = changed[relevant]
    centers = centers[relevant]
    possible_mesh = centers + tile_radius >= -eps - guard
    for key, value in zip(changed[~possible_mesh], centers[~possible_mesh]):
        tiles[tuple(key)] = _Tile(float(value), (None, None, None))
    mesh_keys = changed[possible_mesh]
    mesh_centers = centers[possible_mesh]
    batch_tiles = max(1, _SAMPLE_BATCH // len(_FINE_OFFSETS))
    levels = (eps + guard, -eps - guard, 0.0) if preview is None else (eps + guard, -eps - guard)
    for start in range(0, len(mesh_keys), batch_tiles):
        origins = mesh_keys[start:start + batch_tiles] * _BLOCK_CELLS
        nodes = (origins[:, None, :] + _FINE_OFFSETS).reshape(-1, 3)
        unique, restore = np.unique(nodes, axis=0, return_inverse=True)
        values = _workpiece_field(query, unique * h, z_m, cfg.R)[restore].reshape(len(origins), -1)
        for key, origin, field, center in zip(mesh_keys[start:], origins, values, mesh_centers[start:]):
            meshes = tuple(_extract(field, level, origin, h) for level in levels)
            tiles[tuple(key)] = _Tile(float(center), meshes)
    outer, inner = (_weld_tiles(tiles, index, h) for index in range(2))
    if preview is None:
        preview = _weld_tiles(tiles, 2, h)
    return DualShells(outer, inner, preview, eps, h, z_m, cfg, tiles, coarse, int(fine_changed.sum()))


def build_dual_shells(d_query, z_m, cfg, *, preview=None):
    """Build inner/outer guards and a sampling-only zero-level preview.

    A cell containing a point of C has all outer samples strictly inside; a
    cell containing a point outside int(C) has all inner samples strictly
    outside. This follows from the 1-Lipschitz max of the signed-distance and
    plane terms and the bounding offset exceeding the cell diagonal.
    """
    if preview is not None:
        return _build_dense(d_query, float(z_m), cfg, preview)
    return _build(d_query, float(z_m), cfg)


def joint_penetration_shells(query, z_m, cfg, preview):
    """Proxies and exact root values for max(d_D+R,z_m-z)+epsilon."""
    e = cfg.epsilon_tol_mm
    return _build_dense(query, z_m + e, replace(cfg, R=cfg.R + e), preview)


def update_dual_shells_roi(previous, d_query, roi_bbox, *, preview=None):
    """Refresh tiles whose shell can be affected by a proven D-space edit ROI."""
    box = np.asarray(roi_bbox, dtype=np.float64)
    if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] < box[0]):
        raise ValueError('D change ROI must be a finite ordered (2, 3) bounding box')
    if preview is not None:
        return _build_dense(d_query, previous.z_m, previous.cfg, preview)
    halo = previous.cfg.R + 4 * previous.epsilon_mm
    return _build(d_query, previous.z_m, previous.cfg, previous,
                  box + np.asarray([[-halo], [halo]]), preview=preview)


def build_zero_surface(query, z_m, spacing, radius, *, xy_origin=0.):
    """Extract an erosion preview clipped exactly at the machining plane.

    The lattice has a slice at the plane. The only cells with zero crossings
    below it touch this slice and form its cap. Align the cap vertices to the
    plane after welding, keeping the erosion interpolation above it.
    """
    lattice, _, _ = _sample_lattice(query, z_m, spacing, radius, 1e-9, xy_origin=xy_origin)
    return lattice.extract(0., exact_cap=True)


def build_drop_obstacle(query, shells):
    """Extract h/2 M0 on demand, reusing the current shell distances."""
    h = shells.cfg.base_h_mm / 2
    if shells.lattice is not None and shells.h_mm == h:
        return shells.lattice.extract(0., exact_cap=True), True
    return (build_zero_surface(query, shells.z_m, h, shells.cfg.R,
                               xy_origin=-shells.cfg.norm_to_mm), False)


def project_drop_obstacle(mesh, query, z_m, radius):
    """Make one exact-distance projection step on the non-cap obstacle vertices."""
    vertices, faces = mesh.vertices, mesh.faces
    cut = z_m + 1e-4
    ids = np.flatnonzero(vertices[:, 2] > cut)
    if not len(ids):
        return mesh, dict(projected_vertices=0, eligible_vertices=0)
    start = vertices[ids]
    signed, nearest, _ = query.signed_distance_and_closest(start)
    offset = start - nearest
    distance = np.linalg.norm(offset, axis=1)
    # Move to the radius-R point on the interior normal ray from the foot.
    direction = np.divide(offset, distance[:, None], out=np.zeros_like(offset),
                          where=distance[:, None] > 1e-14)
    trial = nearest - np.copysign(radius, signed)[:, None] * direction
    moved_ids = np.flatnonzero((distance > 1e-14) & (trial[:, 2] > cut)
                               & (np.abs(signed + radius) > 1e-9))
    residual = signed + radius
    trial_residual = query.signed_distance(trial[moved_ids]) + radius
    improves = np.abs(trial_residual) < np.abs(residual[moved_ids])
    proposed = moved_ids[improves]
    step = vertices.copy()
    step[ids[proposed]] = trial[proposed]
    moved = np.zeros(len(vertices), dtype=bool)
    moved[ids[proposed]] = True
    affected = faces[moved[faces].any(axis=1)]
    original = vertices[affected]
    normal = np.cross(original[:, 1] - original[:, 0], original[:, 2] - original[:, 0])
    # Keep the indexed surface and the exact machining cap. Revert local
    # steps that would flatten or flip a triangle.
    for _ in range(6):
        current = step[affected]
        new_normal = np.cross(current[:, 1] - current[:, 0], current[:, 2] - current[:, 0])
        invalid = (np.einsum("ij,ij->i", normal, new_normal) <= 0.) & moved[affected].any(axis=1)
        if not np.any(invalid):
            break
        revert = np.unique(affected[invalid])
        moved[revert] = False
        step[revert] = vertices[revert]
    else:
        step = vertices
        moved[:] = False
    elected = moved[ids[proposed]]
    kept_residual = residual.copy()
    kept_residual[proposed[elected]] = trial_residual[improves][elected]
    # A sampled triangle-interior residual is distinct from the maximum
    # signed vertex residual. Neither is a global surface inclusion bound.
    samples = step[faces[::max(1, len(faces) // 8192)]].mean(axis=1)
    samples = samples[samples[:, 2] > cut]
    interior = query.signed_distance(samples) + radius
    return ShellMesh(step, faces), dict(
        eligible_vertices=len(ids), projected_vertices=int(moved.sum()),
        max_inward_vertex_residual_before_mm=float(np.maximum(-residual,0.).max(initial=0.)),
        max_inward_vertex_residual_after_mm=float(np.maximum(-kept_residual,0.).max(initial=0.)),
        sampled_triangle_count=len(samples),
        max_inward_sampled_triangle_residual_mm=float(np.maximum(-interior,0.).max(initial=0.)))
