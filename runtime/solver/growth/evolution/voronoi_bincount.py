"""Preserved Voronoi-relaxation implementation, copied without algorithm edits.

Source is recorded in sampler_provenance.json. The wrapper supplies the existing
open-surface projection, fixed 80k quota and zero coverage-refinement budget.
"""
from typing import Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d

def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalize 3D vectors with safe zero handling."""
    arr = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return arr / norms


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    norms[norms < 1e-15] = 1.0
    return fn / norms


def _triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    tri_vertices = vertices[triangles]
    return 0.5 * np.linalg.norm(
        np.cross(tri_vertices[:, 1] - tri_vertices[:, 0], tri_vertices[:, 2] - tri_vertices[:, 0]),
        axis=1,
    )


def _random_barycentric(count: int, rng: np.random.Generator) -> np.ndarray:
    uv = rng.random((int(count), 2), dtype=np.float64)
    sqrt_u = np.sqrt(uv[:, 0])
    return np.stack([1.0 - sqrt_u, sqrt_u * (1.0 - uv[:, 1]), sqrt_u * uv[:, 1]], axis=1)


def _sample_surface_by_area(
    vertices: np.ndarray,
    triangles: np.ndarray,
    triangle_areas: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = int(count)
    if count <= 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float64),
        )
    probabilities = np.asarray(triangle_areas, dtype=np.float64)
    total = float(np.sum(probabilities))
    if total <= 0.0:
        raise ValueError("Cannot sample a mesh with zero total area")
    probabilities = probabilities / total
    face_ids = rng.choice(len(triangles), size=count, replace=True, p=probabilities)
    bary = _random_barycentric(count, rng)
    tri_vertices = vertices[triangles[face_ids]]
    points = np.einsum("ni,nij->nj", bary, tri_vertices)
    return points.astype(np.float64, copy=False), face_ids.astype(np.int64, copy=False), bary.astype(np.float64, copy=False)


def _closest_point_on_triangle(point: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a

    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab

    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return a + ab * v + ac * w


def _project_points_to_mesh_bruteforce(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    tri_vertices = vertices[triangles]
    projected = np.zeros_like(points, dtype=np.float64)
    face_ids = np.zeros((len(points),), dtype=np.int64)
    for point_idx, point in enumerate(points):
        best_dist2 = float("inf")
        best_point = tri_vertices[0, 0]
        best_face = 0
        for face_idx, tri in enumerate(tri_vertices):
            candidate = _closest_point_on_triangle(point, tri[0], tri[1], tri[2])
            dist2 = float(np.sum((candidate - point) ** 2))
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_point = candidate
                best_face = face_idx
        projected[point_idx] = best_point
        face_ids[point_idx] = best_face
    return projected, face_ids


def _deduplicate_points(points: np.ndarray, normals: np.ndarray, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return points, normals
    scale = max(float(tolerance), 1e-12)
    keys = np.round(np.asarray(points, dtype=np.float64) / scale).astype(np.int64)
    _unique, unique_indices = np.unique(keys, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)
    return points[unique_indices], normals[unique_indices]


def _resolve_surface_site_spacing(
    area_total: float,
    target_count: Optional[int],
    site_spacing: Optional[float],
    cutter_radius: Optional[float],
) -> float:
    if site_spacing is not None and float(site_spacing) > 0.0:
        return float(site_spacing)
    if cutter_radius is None or float(cutter_radius) <= 0.0:
        if target_count is None or int(target_count) <= 0:
            raise ValueError("Either site_spacing, cutter_radius, or target_count must be provided")
        return float(np.sqrt(float(area_total) / (0.8660254037844386 * float(target_count))))

    tool_spacing = 0.75 * float(cutter_radius)
    if target_count is None or int(target_count) <= 0:
        return min(tool_spacing, float(cutter_radius))
    budget_spacing = float(np.sqrt(float(area_total) / (0.8660254037844386 * float(target_count))))
    return min(max(budget_spacing, 0.6 * float(cutter_radius)), float(cutter_radius))


def sample_triangle_mesh_voronoi_relaxation_with_normals(
    vertices: np.ndarray,
    triangles: np.ndarray,
    target_count: Optional[int] = None,
    max_count: Optional[int] = None,
    site_spacing: Optional[float] = None,
    cutter_radius: Optional[float] = None,
    relaxation_iters: int = 8,
    candidate_multiplier: int = 8,
    seed: int = 0,
    coverage_audit: bool = True,
    coverage_sample_count: int = 200000,
    refine_max_points: int = 10000,
    project_fn=None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Generate DeepMill-style Voronoi-relaxed surface sites from mesh arrays."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
    if len(vertices) == 0 or len(triangles) == 0:
        raise ValueError("Cannot sample an empty triangle mesh")

    triangle_areas = _triangle_areas(vertices, triangles)
    valid_faces = triangle_areas > 1e-16
    if not np.any(valid_faces):
        raise ValueError("Cannot sample a mesh with zero total area")
    if not np.all(valid_faces):
        triangles = triangles[valid_faces]
        triangle_areas = triangle_areas[valid_faces]

    area_total = float(np.sum(triangle_areas))
    resolved_spacing = _resolve_surface_site_spacing(area_total, target_count, site_spacing, cutter_radius)
    if target_count is None or int(target_count) <= 0:
        target_count = int(np.ceil(area_total / (0.8660254037844386 * resolved_spacing * resolved_spacing)))
    target_count = max(1, int(target_count))
    if max_count is not None:
        target_count = min(target_count, max(1, int(max_count)))

    rng = np.random.default_rng(int(seed))
    face_normals = _face_normals(vertices, triangles)
    sites, _site_faces, _site_bary = _sample_surface_by_area(vertices, triangles, triangle_areas, target_count, rng)
    candidate_count = max(target_count, int(candidate_multiplier) * target_count)
    candidates, _candidate_faces, _candidate_bary = _sample_surface_by_area(
        vertices,
        triangles,
        triangle_areas,
        candidate_count,
        rng,
    )

    projector = project_fn
    if projector is None:
        projector = lambda query: _project_points_to_mesh_bruteforce(query, vertices, triangles)

    site_faces = np.zeros((len(sites),), dtype=np.int64)
    for _iter_idx in range(max(0, int(relaxation_iters))):
        if cKDTree is not None:
            tree = cKDTree(sites)
            _distances, assign = tree.query(candidates, k=1, workers=8)
        else:
            distances = np.linalg.norm(candidates[:, None, :] - sites[None, :, :], axis=2)
            assign = np.argmin(distances, axis=1)

        counts = np.bincount(assign, minlength=len(sites))
        new_sites = np.column_stack([np.bincount(assign, weights=candidates[:,axis], minlength=len(sites)) for axis in range(3)])
        valid = counts > 0
        new_sites[valid] /= counts[valid, None]
        new_sites[~valid] = sites[~valid]
        sites, site_faces = projector(new_sites)
        site_faces = np.clip(np.asarray(site_faces, dtype=np.int64), 0, len(face_normals) - 1)

    normals = normalize_vectors(face_normals[np.asarray(site_faces, dtype=np.int64)])

    coverage_max = None
    coverage_p95 = None
    coverage_p99 = None
    refined_count = 0
    if bool(coverage_audit) and int(coverage_sample_count) > 0:
        audit_points, audit_faces, _audit_bary = _sample_surface_by_area(
            vertices,
            triangles,
            triangle_areas,
            int(coverage_sample_count),
            rng,
        )
        if cKDTree is not None:
            tree = cKDTree(sites)
            distances, _nearest = tree.query(audit_points, k=1, workers=8)
        else:
            distances = np.min(np.linalg.norm(audit_points[:, None, :] - sites[None, :, :], axis=2), axis=1)
        coverage_max = float(np.max(distances)) if len(distances) else None
        coverage_p95 = float(np.percentile(distances, 95)) if len(distances) else None
        coverage_p99 = float(np.percentile(distances, 99)) if len(distances) else None

        refine_budget = max(0, int(refine_max_points))
        if refine_budget > 0 and len(distances) > 0:
            bad_indices = np.flatnonzero(distances > resolved_spacing)
            remaining_budget = refine_budget
            if max_count is not None:
                remaining_budget = min(remaining_budget, max(0, int(max_count) - len(sites)))
            if len(bad_indices) > 0 and remaining_budget > 0:
                order = bad_indices[np.argsort(distances[bad_indices])[::-1]]
                selected = order[:remaining_budget]
                sites = np.concatenate([sites, audit_points[selected]], axis=0)
                normals = np.concatenate([normals, face_normals[audit_faces[selected]]], axis=0)
                refined_count = int(len(selected))
                sites, normals = _deduplicate_points(sites, normalize_vectors(normals), tolerance=resolved_spacing * 1e-3)
                if max_count is not None and len(sites) > int(max_count):
                    sites = sites[: int(max_count)]
                    normals = normals[: int(max_count)]

                if cKDTree is not None:
                    tree = cKDTree(sites)
                    distances, _nearest = tree.query(audit_points, k=1, workers=8)
                else:
                    distances = np.min(np.linalg.norm(audit_points[:, None, :] - sites[None, :, :], axis=2), axis=1)
                coverage_max = float(np.max(distances)) if len(distances) else None
                coverage_p95 = float(np.percentile(distances, 95)) if len(distances) else None
                coverage_p99 = float(np.percentile(distances, 99)) if len(distances) else None

    report = {
        "sampling_mode": "voronoi_relaxation",
        "reference": "DeepMill-style Voronoi-relaxed surface sites",
        "seed": int(seed),
        "rng_policy": "fresh_generator_same_fixed_seed_per_iteration",
        "area_total": area_total,
        "target_count": int(target_count),
        "actual_count": int(len(sites)),
        "max_count": int(max_count) if max_count is not None else None,
        "cutter_radius": float(cutter_radius) if cutter_radius is not None else None,
        "site_spacing_target": float(resolved_spacing),
        "relaxation_iters": int(relaxation_iters),
        "candidate_multiplier": int(candidate_multiplier),
        "candidate_count": int(candidate_count),
        "coverage_audit_count": int(coverage_sample_count) if bool(coverage_audit) else 0,
        "coverage_max_dist": coverage_max,
        "coverage_p95_dist": coverage_p95,
        "coverage_p99_dist": coverage_p99,
        "refined_count": refined_count,
    }
    return sites.astype(np.float64, copy=False), normalize_vectors(normals), report


def _make_open3d_projector(mesh, face_normals: np.ndarray):
    try:
        tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tensor_mesh)
    except Exception as exc:  # pragma: no cover - depends on Open3D tensor runtime
        raise RuntimeError("Open3D tensor RaycastingScene is required for Voronoi surface projection") from exc

    def project(query_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        query = o3d.core.Tensor(np.asarray(query_points, dtype=np.float32))
        closest = scene.compute_closest_points(query)
        projected = closest["points"].numpy().astype(np.float64)
        face_ids = closest["primitive_ids"].numpy().astype(np.int64)
        face_ids = np.clip(face_ids, 0, len(face_normals) - 1)
        return projected, face_ids

    return project
