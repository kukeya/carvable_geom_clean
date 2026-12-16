"""Surface response copied to nearby grid nodes from the current raw field.

The zero-surface edge graph is built from the current trilinear field, once per
macro step.  It separates neighbouring surface sheets without certifying an
auxiliary cylinder.  Newton is only a coordinate refinement.  If it stalls,
an actual zero of a sign-changing grid edge supplies the coordinate instead;
no failed query is replaced by an invented zero response.
"""
from itertools import product
import math

import numpy as np
from scipy.ndimage import binary_dilation

from .state_geometry import project_to_zero

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda function: function


@njit(cache=True)
def _same_local_component(points, indptr, neighbors, first, last, spacing):
    """Check graph connection in the surrounding raw-cell neighbourhood.

    This only decides whether to use a Newton refinement or its known-zero
    seed.  It never discards a source or leaves a voxel unresolved.  The graph
    walk exhausts a finite local neighbourhood rather than hitting a budget.
    """
    result = np.zeros(len(first), dtype=np.bool_)
    for row in range(len(first)):
        source = first[row]
        target = last[row]
        if source == target:
            result[row] = True
            continue
        lower = np.minimum(points[source], points[target]) - spacing
        upper = np.maximum(points[source], points[target]) + spacing
        pending = [source]
        visited = set()
        visited.add(source)
        position = 0
        while position < len(pending):
            node = pending[position]
            position += 1
            for slot in range(indptr[node], indptr[node+1]):
                other = neighbors[slot]
                if other in visited:
                    continue
                point = points[other]
                inside = True
                for axis in range(3):
                    if point[axis] < lower[axis] or point[axis] > upper[axis]:
                        inside = False
                        break
                if not inside:
                    continue
                if other == target:
                    result[row] = True
                    break
                visited.add(other)
                pending.append(other)
            if result[row]:
                break
    return result


def _local_support_band(state, kernel, halo):
    cells = np.asarray(kernel.zero_cells, dtype=int).reshape(-1, 3)
    if not len(cells):
        return None
    first = np.maximum(cells.min(axis=0) - halo, 0)
    last = np.minimum(cells.max(axis=0) + 1 + halo, np.asarray(state.shape) - 1)
    seed = np.zeros(tuple(last - first + 1), dtype=bool)
    for corner in product((0, 1), repeat=3):
        seed[tuple((cells + corner - first).T)] = True
    selected = (binary_dilation(seed, structure=np.ones((3, 3, 3), bool),
                               iterations=halo) if halo else seed.copy())
    return {"first": first, "last": last, "mask": selected,
            "seed_nodes": int(seed.sum()), "cells": cells, "kernel": kernel}


def conservative_surface_band(state, kernels, alpha=1., total_time=1., *, return_owners=False):
    """Select support cells plus the travel and first-order stencil halo.

    The halo is a numerical domain derived from the actual displacement and
    grid spacing, not a source rejection threshold or a kernel radius change.
    """
    from .kernels import NeedsGeometryError
    if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(total_time) or total_time <= 0:
        raise ValueError("nonnegative alpha and positive macro time required")
    selected = np.zeros(state.shape, dtype=bool)
    owners = []
    displacement = 0.
    halo = 0
    if kernels and alpha > 0:
        displacement = float(alpha) * max(float(k.amplitude) for k in kernels)
        halo = int(math.ceil(displacement / float(np.min(state.spacing)))) + 1
        for kernel in kernels:
            if kernel.state_identity != id(state) or kernel.state_revision != state.revision:
                raise NeedsGeometryError("surface kernel belongs to a different or stale raw-field snapshot")
            if not kernel.chart.get("valid"):
                raise NeedsGeometryError("surface kernel has no current zero-surface patch")
            owner = _local_support_band(state, kernel, halo)
            if owner is None:
                raise NeedsGeometryError("nonzero surface kernel has no raw zero-crossing cell")
            owners.append(owner)
            slices = tuple(slice(int(owner["first"][a]), int(owner["last"][a]) + 1)
                           for a in range(3))
            selected[slices] |= owner["mask"]
    diagnostic = {
        "band_nodes": int(selected.sum()),
        "seed_nodes_sum": sum(o["seed_nodes"] for o in owners),
        "pde_halo_grid_nodes": halo,
        "displacement_budget": displacement,
        "band_construction": "current raw zero-patch cells plus displacement and PDE stencil halo",
        "kernel_radii_changed": False,
        "kernel_amplitudes_changed": False,
        "surface_support_cell_coverage": "zero-edge local connected patches; analytic q determines the final response",
    }
    return (selected, diagnostic, owners) if return_owners else (selected, diagnostic)


def resolve_surface_coordinates(state, world, graph, *, seed_in_query_cell=False, projection=None):
    """Refine nearby coordinates, retaining a genuine zero for every query.

    A nearest raw-grid edge zero is always available when a zero surface
    exists.  The Newton result is used only when it converges locally.  The
    one-cell-diagonal locality allowance is grid resolution, not a physical
    shape parameter.  A failed Newton calculation cannot veto the iteration.
    """
    from .kernels import NeedsGeometryError
    world = np.asarray(world, dtype=float).reshape(-1, 3)
    if seed_in_query_cell:
        # Surface samples have a known containing raw MC cell. Use its sampled
        # zero patch for source repair, never a different nearby sheet selected
        # by a global nearest-neighbor search. This is the same exact-zero seed
        # mechanism as volume extension, with the source's cell information.
        node_ids = np.asarray(graph.surface_node_ids(world), dtype=np.int64)
        if np.any(node_ids < 0):
            raise NeedsGeometryError("source query has no zero edge in its own current raw cell patch")
        nearest = graph.points[node_ids]
        distances = np.linalg.norm(nearest-world, axis=1)
    else:
        nearest, node_ids, distances = graph.nearest(world)
    nearest = np.asarray(nearest, dtype=float).reshape(-1, 3)
    node_ids = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    distances = np.asarray(distances, dtype=float).reshape(-1)
    if (nearest.shape != world.shape or not np.all(np.isfinite(nearest))
            or np.any(node_ids < 0) or not np.all(np.isfinite(distances))):
        raise NeedsGeometryError("current raw field has no finite zero-edge coordinate for a selected query")
    refined = project_to_zero(state, world) if projection is None else projection
    valid = np.asarray(refined["valid"], dtype=bool)
    candidate = np.asarray(refined.get("points", nearest), dtype=float)
    local = (valid & np.all(np.isfinite(candidate), axis=1)
             & (np.linalg.norm(candidate - world, axis=1)
                <= distances + float(np.linalg.norm(state.spacing))))
    nonlocal_replaced = int((valid & ~local).sum())
    checked = np.flatnonzero(local)
    branch_replaced = 0
    if len(checked):
        representative = np.asarray(graph.surface_node_ids(candidate[checked]), dtype=np.int64)
        represented = representative >= 0
        connected = np.zeros(len(checked), dtype=bool)
        if represented.any():
            connected[represented] = _same_local_component(
                graph.points, graph.adjacency.indptr, graph.adjacency.indices,
                node_ids[checked[represented]], representative[represented], state.spacing)
        local[checked[~connected]] = False
        branch_replaced = int((~connected).sum())
    roots = nearest.copy()
    roots[local] = candidate[local]
    fallback = ~local
    return roots, {
        "newton_resolved": int(local.sum()),
        "zero_seed_fallback_queries": int(fallback.sum()),
        "newton_unresolved": int((~valid).sum()),
        "nonlocal_newton_replaced": nonlocal_replaced,
        "different_patch_newton_replaced": branch_replaced,
        "fallback_max_query_distance": float(distances[fallback].max()) if fallback.any() else 0.,
        "fallback_coordinate_rule": ("nearest exact zero in the source query's current raw cell patch"
            if seed_in_query_cell else "nearest exact current raw-grid edge zero; grid-resolution surface approximation"),
        "source_query_cell_seed": bool(seed_in_query_cell),
    }


def extend_velocity(state, kernels, alpha=1., total_time=1., *, chunk_size=50000,
                    surface_values=None, surface_values_raw=None, return_raw=False,
                    band_fn=None, witnesses=None):
    """Freeze this macro step's surface response and copy it to grid nodes."""
    from .kernels import evaluate_envelope, get_surface_graph, branch_membership
    from scipy.spatial import cKDTree
    if int(chunk_size) < 1:
        raise ValueError("chunk_size must be positive")
    speed = np.zeros(state.shape, dtype=np.float64)
    raw_speed = np.zeros(state.shape, dtype=np.float64) if return_raw else None
    selected, diagnostic, owners = (band_fn or conservative_surface_band)(
        state, kernels, alpha, total_time, return_owners=True)
    diagnostic.update(
        status="OK", requires_candidate_rejection=False, projection_failures=0,
        newton_resolved=0, zero_seed_fallback_queries=0, newton_unresolved=0,
        nonlocal_newton_replaced=0, fallback_max_query_distance=0.,
        different_patch_newton_replaced=0,
        raw_positive_queries=0, smoothed_approx_positive_queries=0,
        raw_preserved_query_count=0, raw_preserved_maximum_difference=0.,
        same_branch_validation="current raw zero-edge local connectivity; normals are diagnostics only",
        independent_query_cylinder_certificates=0,
        per_source_sampled_coverage_is_gate=False, source_must_win_max=False,
        frozen=True, total_time=float(total_time), alpha=float(alpha),
        root_path_domain="raw grid domain; no auxiliary cylinder or selected-band path certificate",
    )
    graph = get_surface_graph(state) if selected.any() or surface_values is not None else None
    if surface_values is not None:
        surface_values = np.asarray(surface_values, dtype=float)
        if (surface_values.shape != (len(graph.points),) or np.any(surface_values < 0)
                or not np.all(np.isfinite(surface_values))):
            raise ValueError("surface values must be finite nonnegative current-graph node values")
        if surface_values_raw is None:
            surface_values_raw = surface_values
        surface_values_raw = np.asarray(surface_values_raw, dtype=float)
        if (surface_values_raw.shape != surface_values.shape or np.any(surface_values_raw < 0)
                or not np.all(np.isfinite(surface_values_raw))):
            raise ValueError("raw surface values must share the finite current-graph node layout")
        # Surface smoothing can reach nodes outside the original kernel
        # patches.  Derive the extra numerical domain from those actual node
        # values, rather than truncating them back to the old source support.
        positive_nodes = np.flatnonzero(surface_values > 0)
        patch_ids = []
        for node in positive_nodes:
            patch_ids.extend(graph.node_patch_ids[
                graph.node_patch_offsets[node]:graph.node_patch_offsets[node+1]])
        cell_ids = np.unique(np.asarray(patch_ids, dtype=np.int64)//12)
        if len(cell_ids):
            cells = graph.cells[cell_ids]
            seed = np.zeros(state.shape, dtype=bool)
            for corner in product((0, 1), repeat=3):
                seed[tuple((cells+corner).T)] = True
            halo = diagnostic["pde_halo_grid_nodes"]
            if halo:
                seed = binary_dilation(seed, structure=np.ones((3,3,3),bool), iterations=halo)
            selected |= seed
        diagnostic["smoothed_surface_positive_nodes"] = int(len(positive_nodes))
        diagnostic["smoothed_surface_cells"] = int(len(cell_ids))
        diagnostic["band_nodes"] = int(selected.sum())
        diagnostic["node_surface_values_used"] = True
        diagnostic["surface_field_interpolation"] = "convex inverse-squared-distance interpolation within the same raw-cell surface patch"
        diagnostic["off_node_raw_field_is_analytic_kernel_evaluation"] = True
        diagnostic["raw_grid_baseline"] = "original analytic kernel envelope evaluated at the actual resolved surface coordinate"
        diagnostic["smoothed_grid_rule"] = "max(analytic raw envelope, interpolated smoothed node field)"
        diagnostic["interpolation_support_extension"] = "same-cell surface patch interpolation can extend support by at most its grid-cell width"
        diagnostic["band_construction"] += "; includes every actually positive smoothed surface node and its PDE halo"
    else:
        diagnostic["node_surface_values_used"] = False
    if not selected.any():
        diagnostic.update(active_nodes=0, max_speed=0., per_source_sampled_coverage={},
                          sources_without_nonzero_query=[int(k.source_index) for k in kernels])
        return (speed, raw_speed, diagnostic) if return_raw else (speed, diagnostic)
    indices = np.argwhere(selected)
    resolved_coordinates = np.empty((len(indices), 3), dtype=float)
    for start in range(0, len(indices), int(chunk_size)):
        chunk = indices[start:start + int(chunk_size)]
        world = state.min_bound + chunk * state.spacing
        roots, info = resolve_surface_coordinates(state, world, graph)
        resolved_coordinates[start:start + len(chunk)] = roots
        if surface_values is None:
            values = evaluate_envelope(roots, kernels, state=state)
            raw_values = values
        else:
            raw_values = evaluate_envelope(roots, kernels, state=state)
            smoothed_approx = graph.interpolate(surface_values, roots)
            values = np.maximum(raw_values, smoothed_approx)
            preserved = raw_values > smoothed_approx
            diagnostic["raw_preserved_query_count"] += int(preserved.sum())
            if preserved.any():
                diagnostic["raw_preserved_maximum_difference"] = max(
                    diagnostic["raw_preserved_maximum_difference"],
                    float((raw_values[ preserved ]-smoothed_approx[ preserved ]).max()))
            diagnostic["smoothed_approx_positive_queries"] += int(np.count_nonzero(smoothed_approx))
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("surface envelope returned a nonfinite or negative response")
        speed[tuple(chunk.T)] = float(alpha) / float(total_time) * values
        diagnostic["raw_positive_queries"] += int(np.count_nonzero(raw_values))
        if return_raw:
            raw_speed[tuple(chunk.T)] = float(alpha) / float(total_time) * raw_values
        for key in ("newton_resolved", "zero_seed_fallback_queries", "newton_unresolved", "nonlocal_newton_replaced",
                    "different_patch_newton_replaced"):
            diagnostic[key] += info[key]
        diagnostic["fallback_max_query_distance"] = max(
            diagnostic["fallback_max_query_distance"], info["fallback_max_query_distance"])
    source_coverage = {}
    query_tree = cKDTree(resolved_coordinates)
    for owner in owners:
        kernel = owner["kernel"]
        if witnesses is not None and id(kernel) in witnesses:
            source_coverage[int(kernel.source_index)] = True
            continue
        radius = (math.sqrt(9*float(np.max(kernel.radii))**2
                            + float(kernel.chart.get("normal_height", 0.))**2)
                  + float(np.linalg.norm(state.spacing)))
        nearby = np.asarray(query_tree.query_ball_point(kernel.centre, radius), dtype=int)
        points = resolved_coordinates[nearby]
        q2 = np.sum((((points-kernel.centre)@kernel.tangents)/kernel.radii)**2, axis=1)
        observed = bool(kernel.amplitude > 0 and np.any(
            (q2 < 9.) & branch_membership(points, kernel, state, zero_validated=True)))
        source_coverage[int(kernel.source_index)] = observed
    diagnostic.update(
        active_nodes=int(np.count_nonzero(speed)), max_speed=float(speed.max()),
        per_source_sampled_coverage=source_coverage,
        sources_without_nonzero_query=[source for source, covered in source_coverage.items() if not covered],
        fallback_coordinate_rule="nearest exact current raw-grid edge zero; grid-resolution surface approximation",
    )
    return (speed, raw_speed, diagnostic) if return_raw else (speed, diagnostic)
