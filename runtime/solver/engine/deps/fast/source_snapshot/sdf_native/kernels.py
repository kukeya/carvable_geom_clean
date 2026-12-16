"""Continuous V3.2 kernel formulas with a sampled raw-SDF branch graph.

Each true unreachable source gets its own continuous-curvature kernel.  Kernel
radii are never reduced to satisfy a support proof.  Local branch membership is
represented by raw zero-edge topology, explicitly at the grid resolution.
"""
from dataclasses import dataclass
import math
import numpy as np
from .surface_graph import get_surface_graph

class NeedsGeometryError(RuntimeError):
    pass


@dataclass(frozen=True)
class KernelPolicy:
    ell: float
    theta_g: float
    g_max: float

    def __post_init__(self):
        for name in ("ell", "theta_g", "g_max"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name + " must be finite and positive")


@dataclass
class Kernel:
    centre: np.ndarray
    normal: np.ndarray
    tangents: np.ndarray
    curvature: np.ndarray
    initial_radii: np.ndarray
    radii: np.ndarray
    Q: np.ndarray
    requested: float
    capacity: float
    amplitude: float
    source_index: int
    support_scale: float
    chart: dict
    state_identity: int
    state_revision: int

    @property
    def certificate(self):
        return self.chart

    @property
    def curvatures(self):
        return self.curvature

    @property
    def zero_cells(self):
        return np.asarray(self.chart["zero_cells"], dtype=np.int64).reshape(-1, 3)

    def contains_zero_points(self, points, state):
        return branch_membership(points, self, state)


def radii_from_curvature(curvatures, ell, theta_g):
    curvature = np.asarray(curvatures, dtype=np.float64)
    return float(ell) / np.hypot(1.0, float(ell) * curvature / float(theta_g))


def geometric_capacity(radii, g_max):
    return math.sqrt(math.e) * float(g_max) * float(np.min(radii))


def radial_profile(q, order=0):
    q = np.asarray(q, dtype=np.float64)
    t = np.clip(q - 2.0, 0.0, 1.0)
    transition = (q > 2.0) & (q < 3.0)
    taper = np.where(q <= 2.0, 1.0, np.where(q >= 3.0, 0.0,
                     (1.0-t)**3 * (1.0+3.0*t+6.0*t*t)))
    first = np.where(transition, -30.0*t*t*(1.0-t)**2, 0.0)
    second = np.where(transition, -60.0*t*(1.0-t)*(1.0-2.0*t), 0.0)
    gaussian = np.exp(-0.5*q*q)
    if order == 0:
        return gaussian*taper
    if order == 1:
        return gaussian*(first-q*taper)
    if order == 2:
        return gaussian*(second-2.0*q*first+(q*q-1.0)*taper)
    raise ValueError("order must be 0, 1 or 2")



def _geometry(cache, points):
    method = getattr(cache, "geometry", None)
    return method(points) if method is not None else cache.query(points)


def build_kernels(state, cache, requests, task_length, policy, progress=None, workers=1):
    from .state_geometry import project_to_zero
    requests = np.asarray(requests, dtype=np.float64).reshape(-1, 3)
    tasks = np.broadcast_to(np.asarray(task_length, dtype=np.float64), (len(requests),)).copy()
    if np.any(~np.isfinite(tasks)) or np.any(tasks < 0):
        raise ValueError("finite nonnegative task lengths required")
    revision = int(state.revision)
    projection = project_to_zero(state, requests, max_distance=float(np.linalg.norm(state.spacing)))
    graph = get_surface_graph(state)
    source_zero_seed_fallback = np.zeros(len(requests), dtype=bool)
    source_original_projection_status = projection["status"].copy()
    source_fallback_distance = np.zeros(len(requests), dtype=float)
    # Keep every successful source root exactly as computed. Only failed
    # Newton queries reuse D1's already-defined current-zero seed fallback,
    # restricted here to the source sample's own raw-grid cell patch.
    failed = np.flatnonzero(~np.asarray(projection["valid"]))
    if len(failed):
        from .velocity import resolve_surface_coordinates
        for index in failed:
            existing = dict(valid=projection["valid"][index:index+1],
                            points=projection["points"][index:index+1])
            try:
                roots, info = resolve_surface_coordinates(state, requests[index:index+1], graph,
                                      seed_in_query_cell=True, projection=existing)
            except NeedsGeometryError:
                continue
            values, gradients = state.sample_with_gradient(roots)
            norms = np.linalg.norm(gradients, axis=1)
            projection["points"][index] = roots[0]
            projection["valid"][index] = True
            projection["status"][index] = "OK:CURRENT_CELL_ZERO_SEED"
            projection["residual"][index] = abs(values[0])
            projection["distance_residual"][index] = (abs(values[0])/norms[0]
                    if norms[0] > 0. else 0. if values[0] == 0. else np.inf)
            source_zero_seed_fallback[index] = True
            source_fallback_distance[index] = float(np.linalg.norm(roots[0]-requests[index]))
    geometry = _geometry(cache, projection["points"])
    prepared = np.asarray(projection["valid"]) & np.asarray(geometry["valid"])
    source_patches = np.full(len(requests), -1, dtype=np.int64)
    source_patches[prepared] = graph.locate_patches(projection["points"][prepared])
    attached = prepared & (source_patches >= 0)
    source_nodes = np.full(len(requests), -1, dtype=np.int64)
    source_nodes[attached] = graph.attach_sources(projection["points"][attached])
    kernels = []
    records = []
    if progress is not None:
        progress(dict(completed_sources=0, source_count=len(requests), kernel_count=0))
    for index, point in enumerate(requests):
        record = dict(source_index=index, requested_point=point.tolist(), status="NEEDS_GEOMETRY")
        if not projection["valid"][index]:
            record.update(reason="source_zero_retraction_failed", projection_status=str(projection["status"][index]))
            records.append(record)
            continue
        if not geometry["valid"][index]:
            record.update(reason="source_geometry_unavailable", geometry_status=str(geometry.get("statuses", geometry.get("status", ["NEEDS_GEOMETRY"]*len(requests)))[index]))
            records.append(record)
            continue
        if source_nodes[index] < 0:
            record.update(reason="source_raw_zero_patch_unavailable")
            records.append(record)
            continue
        centre = np.asarray(projection["points"][index], dtype=float)
        normal = np.asarray(geometry["normal"][index], dtype=float)
        tangents = np.asarray(geometry["tangents"][index], dtype=float)
        curvature = np.asarray(geometry["curvature"][index], dtype=float)
        radii = radii_from_curvature(curvature, policy.ell, policy.theta_g)
        capacity = geometric_capacity(radii, policy.g_max)
        if np.any(~np.isfinite(radii)) or np.any(radii <= 0) or not np.isfinite(capacity) or capacity <= 0:
            record.update(reason="radius_or_capacity_arithmetic_unrepresentable")
            records.append(record)
            continue
        amplitude = capacity*math.tanh(float(tasks[index])/capacity)
        Q = tangents@np.diag(1./radii**2)@tangents.T
        if not np.isfinite(amplitude) or np.any(~np.isfinite(Q)):
            record.update(reason="kernel_arithmetic_unrepresentable")
            records.append(record)
            continue
        try:
            chart = graph.source_patch(centre, normal, tangents, radii, source_nodes[index])
        except RuntimeError as error:
            record.update(reason="source_raw_zero_patch_unavailable", detail=str(error))
            records.append(record)
            continue
        kernel = Kernel(centre, normal, tangents, curvature, radii.copy(), radii,
                        Q, float(tasks[index]), capacity, amplitude, index, 1.,
                        chart, id(state), revision)
        kernels.append(kernel)
        record.update(status="OK", centre=centre.tolist(), normal=normal.tolist(), tangents=tangents.tolist(),
                      curvature=curvature.tolist(), initial_radii=radii.tolist(), radii=radii.tolist(),
                      support_scale=1., capacity=capacity, d_geom=capacity, amplitude=amplitude,
                      chart=chart, source_support_shrink=False)
        record.update(source_zero_seed_fallback=bool(source_zero_seed_fallback[index]),
                      source_original_projection_status=str(source_original_projection_status[index]),
                      source_fallback_distance=float(source_fallback_distance[index]))
        for key in ("estimation_scale", "fallback_reason", "relative_residual", "raw_interface_crease"):
            if key in geometry:
                value = geometry[key][index]
                record[key] = value.item() if hasattr(value, "item") else value
        record["raw_interface_crease_is_source_gate"] = False
        records.append(record)
        if progress is not None and (index+1)%500 == 0:
            progress(dict(completed_sources=index+1, source_count=len(requests), kernel_count=len(kernels)))
    if int(state.revision) != revision:
        raise NeedsGeometryError("raw field changed during frozen kernel construction")
    complete = len(kernels) == len(requests)
    if progress is not None:
        progress(dict(completed_sources=len(requests), source_count=len(requests), kernel_count=len(kernels)))
    return kernels, dict(status="OK" if complete else "NEEDS_GEOMETRY", source_count=len(requests),
                         kernel_count=len(kernels), unresolved_source_count=len(requests)-len(kernels),
                         rejected_source_count=len(requests)-len(kernels), complete_source_coverage=complete,
                         requires_candidate_rejection=not complete, records=records,
                         policy=dict(ell=policy.ell, theta_g=policy.theta_g, g_max=policy.g_max),
                         composition="max", numerical_radius_floor=False, geometric_source_fallback=False,
                         support_shrink=False, branch_representation="sampled_raw_zero_edge_graph",
                         graph=graph.diagnostics, continuous_branch_proof=False,
                         metric="max(tangent_q, sampled_intrinsic_distance/r_max)",
                         normal_gating=False,
                         source_zero_seed_fallback_count=int(np.count_nonzero(source_zero_seed_fallback)),
                         source_zero_seed_fallback_rule="shared D1 exact current zero seed in own sampled raw cell patch",
                         execution=dict(workers=1, requested_workers=int(workers), mode="shared_snapshot_graph"))

def _check_snapshot(kernel,state):
    if id(state)!=kernel.state_identity or int(state.revision)!=kernel.state_revision:
        raise NeedsGeometryError("kernel chart belongs to another or stale raw-field snapshot")


def _zero_layer_mask(points,state):
    if not len(points):return np.empty(0,dtype=bool)
    values=state.sample(points);gradients=state.gradient(points)
    norm=np.linalg.norm(gradients,axis=1)
    exact_zero=np.isfinite(values)&(values==0)
    distance=np.full(len(points),np.inf)
    distance[exact_zero]=0.0
    regular=(~exact_zero)&np.isfinite(values)&np.isfinite(norm)&(norm>0)
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        distance[regular]=np.abs(values[regular])/norm[regular]
    scale=max(float(np.max(state.max_bound-state.min_bound)),float(np.max(np.abs(points))),np.finfo(float).tiny)
    tolerance=math.sqrt(np.finfo(float).eps)*scale
    # A root already known exactly does not need a nonzero gradient merely to
    # read F=0 on an undriven zero branch. Positive source responses have their
    # own strict chart transversality proof. Nonzero phi never uses this bypass.
    return exact_zero|(regular&np.isfinite(distance)&(distance<=tolerance))


def kernel_q(points, kernel, state, *, patches=None):
    _check_snapshot(kernel, state)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    graph = get_surface_graph(state)
    if patches is None:
        patches = graph.locate_patches(points)
    allowed = np.asarray(kernel.chart["patch_ids"], dtype=np.int64)
    uv = (points-kernel.centre)@kernel.tangents
    q_tangent = np.sqrt(np.sum((uv/kernel.radii)**2, axis=1))
    belongs = (q_tangent < 3.) & np.isin(patches, allowed)
    q = np.full(len(points), np.inf)
    if not np.any(belongs):
        return q
    selected = np.flatnonzero(belongs)
    if kernel.chart["sampled_planar_shortcut"]:
        distances = np.linalg.norm(points[selected]-kernel.centre, axis=1)
    else:
        order = getattr(kernel, "_graph_node_order", None)
        if order is None:
            node_ids = np.asarray(kernel.chart["root_node_ids"], dtype=np.int64)
            distance_values = np.asarray(kernel.chart["root_node_distances"], dtype=float)
            sort = np.argsort(node_ids)
            order = (node_ids[sort], distance_values[sort])
            kernel._graph_node_order = order
        ids, node_distance = order
        distances = np.full(len(selected), np.inf)
        for patch, rows in graph._groups(patches[selected]):
            nodes = graph.patch_node_ids(patch)
            offsets = np.searchsorted(ids, nodes)
            available = offsets < len(ids)
            available[available] &= ids[offsets[available]] == nodes[available]
            nodes = nodes[available]
            offsets = offsets[available]
            if len(nodes):
                lengths = np.linalg.norm(points[selected[rows], None]-graph.points[nodes], axis=2)
                distances[rows] = np.min(lengths+node_distance[offsets], axis=1)
    q[selected] = np.maximum(q_tangent[selected], distances/float(np.max(kernel.radii)))
    return q


def branch_membership(points, kernel, state, *, zero_validated=False):
    belongs = kernel_q(points, kernel, state) < 3.
    return belongs if zero_validated else belongs & _zero_layer_mask(points, state)


def evaluate_envelope(points,kernels,state=None):
    points=np.asarray(points,dtype=float).reshape(-1,3)
    if state is None:raise ValueError("current raw field is required for branch evaluation")
    if np.any(~np.isfinite(points)):raise NeedsGeometryError("nonfinite envelope query")
    for kernel in kernels:_check_snapshot(kernel,state)
    if len(points):
        if np.any(~_zero_layer_mask(points,state)):
            raise NeedsGeometryError("envelope query has not reached the current zero layer")
    result=np.zeros(len(points),dtype=np.float64)
    tree=None
    if len(points)*len(kernels)>100000:
        from scipy.spatial import cKDTree
        tree=cKDTree(points)
    for kernel in kernels:
        if tree is None:indices=np.arange(len(points))
        else:
            radius=3.*float(np.max(kernel.radii))
            indices=np.asarray(tree.query_ball_point(kernel.centre,radius),dtype=int)
        if not len(indices):continue
        q=kernel_q(points[indices],kernel,state)
        selected=q<3.
        if np.any(selected):
            indices=indices[selected]
            result[indices]=np.maximum(result[indices],kernel.amplitude*radial_profile(q[selected]))
    return result
