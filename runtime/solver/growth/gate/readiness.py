"""A causal entry rule for a local, fixed-tool finishing pass."""
from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class LocalityPolicy:
    # The first is a numerical resolution floor. The second is a locality
    # budget, expressed through an equivalent disk radius.
    minimum_change_grid_cells: float = 2.0
    max_component_tool_diameters: float = 1.0

    def __post_init__(self):
        values = self.minimum_change_grid_cells, self.max_component_tool_diameters
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError('Positive finite locality scales required')


def temporal_candidate(decision):
    long = decision['long_window']
    short = decision['short_window']
    if long['candidate']:
        return 'long'
    trend = max(long.get('trend_change', 0.0), long.get('block_change', 0.0))
    deteriorating = long['state'] == 'DETERIORATING' or trend > long.get('tolerance', 0.0)
    if short['candidate'] and not deteriorating:
        return 'short'
    return None


def residual_areas(mesh, points, status, base_shadow, scale, cut):
    """Estimate machining-surface areas with the current registered sites.

    A face is included by its centroid at the machining sampler's plane
    cutoff. It is assigned to its closest non-shadow observation. Marked
    faces connect through shared edges.
    """
    points, status = np.asarray(points), np.asarray(status)
    model = ~np.asarray(base_shadow, bool)
    if len(points) != len(status) or model.shape != status.shape or not model.any():
        raise ValueError('A current model-surface observation is required')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite model scale required')

    centers = mesh.triangles_center
    area = mesh.area_faces / scale**2
    domain = np.ones(len(area), bool)
    if cut is not None:
        domain = centers[:, 2] > cut
    active = np.flatnonzero(domain)
    if not len(active):
        raise ValueError('The observed machining surface is empty')

    nearest = cKDTree(points[model]).query(centers[active])[1]
    owned_by_bad = status[model][nearest] != 0
    marked = np.zeros(len(area), bool)
    marked[active[owned_by_bad]] = True
    number = int(marked.sum())
    weights = np.empty(0)
    if number:
        shared = mesh.face_adjacency
        edges = shared[marked[shared].all(axis=1)]
        ids = np.full(len(area), -1, int)
        ids[marked] = np.arange(number)
        i, j = ids[edges].T
        graph = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(number, number))
        _, membership = connected_components(graph, directed=False)
        weights = np.bincount(membership, weights=area[marked])

    return dict(surface_mm2=float(area[domain].sum()),
                total_residual_mm2=float(weights.sum()),
                largest_component_mm2=float(weights.max()) if len(weights) else 0.0,
                residual_components=len(weights))


def qualify(decision, measure, pitch_mm, radius_mm, policy=LocalityPolicy()):
    """Qualify immediately on this committed round if all gates hold."""
    candidate = temporal_candidate(decision)
    if candidate is None:
        return dict(eligible=False, candidate_window=None, reasons=['no_stable_window'])
    if not all(np.isfinite(v) and v > 0 for v in (pitch_mm, radius_mm)):
        raise ValueError('Positive finite tool and field scales required')

    areas = measure()
    resolution_floor = pi * (policy.minimum_change_grid_cells * pitch_mm)**2
    component_limit = pi * (policy.max_component_tool_diameters * 2 * radius_mm)**2
    reasons = []
    short_progress = None
    short = decision['short_window']
    if 'predicted_gain' in short:
        gain = areas['surface_mm2'] * max(short['predicted_gain'], short['block_gain'])
        actionable_gain = min(gain, areas['total_residual_mm2'])
        noise_limit = areas['surface_mm2'] * short['tolerance']
        effective_limit = max(noise_limit, resolution_floor)
        short_progress = dict(projected_drop_mm2=gain, actionable_drop_mm2=actionable_gain,
                              noise_limit_mm2=noise_limit,
                              effective_limit_mm2=effective_limit, state=short['state'])
        # The old hysteresis can display TRIGGER while the current count
        # window already has a significant negative trend.
        if actionable_gain > effective_limit:
            reasons.append('short_window_still_descending')
    if areas['largest_component_mm2'] > component_limit:
        reasons.append('residual_component_too_large')

    return dict(eligible=not reasons, candidate_window=candidate, reasons=reasons,
                short_progress=short_progress, areas=areas,
                resolution_floor_mm2=resolution_floor,
                largest_component_limit_mm2=component_limit)
