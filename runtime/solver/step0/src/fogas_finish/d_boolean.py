"""Audited union of oriented closed meshes and geometric monotonicity checks."""
from pathlib import Path
from time import perf_counter

import igl
import numpy as np
from scipy.spatial import cKDTree

from .io_bridge import write_json, write_ply


BOOLEAN_AREA_EPS_MM2 = 1e-26
MERGE_EPS_MM = 1e-12
COLLAPSE_LIMIT_MM = 1e-9
MONOTONIC_TOLERANCE_MM = 1e-7
MICRO_INTERSECTION_BOUND_MM = 1e-5
_RETRY_XY_MM = ((2e-8, 3e-8, 0.), (-2e-8, -3e-8, 0.),
                (6e-8, -4e-8, 0.), (-6e-8, 4e-8, 0.))


class _SelfIntersection(ValueError):
    def __init__(self, vertices, faces, pair):
        super().__init__(f"Self-intersection between faces {pair.tolist()}")
        self.vertices = vertices
        self.faces = faces


def _mesh_arrays(V, F):
    V = np.asarray(V, dtype=np.float64, order="C")
    F = np.asarray(F, dtype=np.int64, order="C")
    if (V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3
            or not len(F) or not np.isfinite(V).all() or F.min() < 0 or F.max() >= len(V)):
        raise ValueError("Expected finite vertices and a nonempty triangle index array")
    return V, F


def _cgal():
    from igl.copyleft import cgal
    return cgal


def _check_closed_topology(V, F):
    half = np.concatenate((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    edges = np.sort(half, axis=1)
    _, mapping, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    inconsistent = int(np.count_nonzero(np.bincount(
        mapping, weights=np.where(half[:, 0] < half[:, 1], 1, -1)
    )))
    if boundary or nonmanifold or inconsistent:
        raise ValueError(f"Invalid topology: {boundary} boundary, {nonmanifold} nonmanifold, "
                         f"{inconsistent} inconsistently wound edges")
    manifold_vertices = igl.is_vertex_manifold(F)
    if len(manifold_vertices) != len(V) or not manifold_vertices.all():
        raise ValueError("Mesh contains unused or nonmanifold vertices")


def audit_mesh(V, F, check_self_intersections=True):
    """Validate an embedded, oriented closed mesh or raise with a counterexample."""
    V, F = _mesh_arrays(V, F)
    tri = V[F]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.any((normals == 0).all(axis=1)):
        face = int(np.flatnonzero((normals == 0).all(axis=1))[0])
        raise ValueError(f"Degenerate triangle {face}")
    _check_closed_topology(V, F)
    center = V.mean(axis=0)
    volume = float(np.einsum("ij,ij->", normals, tri[:, 0] - center) / 6)
    if volume <= 0:
        raise ValueError(f"Expected positive signed volume, received {volume}")
    if check_self_intersections:
        hits = _cgal().remesh_self_intersections(V, F, detect_only=True, first_only=True)[2]
        if len(hits):
            raise _SelfIntersection(V, F, hits[0])
    return {
        "watertight": True, "winding_consistent": True, "boundary_edges": 0,
        "degenerate_faces": 0, "nonmanifold_edges": 0,
        "self_intersections": 0 if check_self_intersections else None,
        "self_intersections_checked": bool(check_self_intersections), "volume_mm3": volume,
        "vertex_count": len(V), "face_count": len(F),
    }


def _face_metrics(triangles):
    ab = triangles[:, 1] - triangles[:, 0]
    ac = triangles[:, 2] - triangles[:, 0]
    bc = triangles[:, 2] - triangles[:, 1]
    normal = np.cross(ab, ac)
    sq = np.column_stack([np.einsum("ij,ij->i", edge, edge) for edge in (ab, bc, ac)])
    return normal, sq


def _defect_mask(V, F, area_eps):
    normals, lengths = _face_metrics(V[F])
    area_sq4 = np.einsum("ij,ij->i", normals, normals)
    small = area_sq4 <= (2 * area_eps)**2
    short = lengths.min(axis=1) <= MERGE_EPS_MM**2
    return small | short, {
        "zero_area_faces": int(np.count_nonzero(area_sq4 == 0.)),
        "small_area_faces": int(small.sum()),
        "short_edge_faces": int(short.sum()),
        "degenerate_faces": int((small | short).sum()),
    }


def _compact(V, F):
    used, locations = np.unique(F, return_inverse=True)
    return V[used], locations.reshape(F.shape)


def _inside_box(V, box):
    return ((V >= box[0]) & (V <= box[1])).all(axis=1)


def _topology_signature(V, F):
    _check_closed_topology(V, F)
    _, labels = igl.facet_components(F)
    owner = np.empty(len(V), dtype=np.int64)
    owner[F.ravel()] = np.repeat(labels, 3)
    return np.sort(np.bincount(owner) - np.bincount(labels) // 2)


def _check_normal_changes(V, before, after, area_eps):
    old, _ = _face_metrics(V[before])
    new, _ = _face_metrics(V[after])
    old_size = np.linalg.norm(old, axis=1)
    new_size = np.linalg.norm(new, axis=1)
    # At roundoff-scale area, the old normal can be ill-conditioned.
    # The closed oriented links still define its surface orientation.
    stable = old_size > 2 * max(area_eps, 1e-20)
    if np.any(stable & ((new_size <= 2 * area_eps) |
                        (np.einsum("ij,ij->i", new, old) <= 0.))):
        return False
    return True


def _weld_rounding_vertices(V, F, inside, tolerance, area_eps):
    """Keep exterior vertices pinned when a weld touches the ROI boundary."""
    rows = np.arange(len(V))
    pairs = cKDTree(V[rows]).query_pairs(tolerance, output_type="ndarray")
    if not len(pairs):
        return V, F, 0, 0, 0.
    pairs = rows[pairs]
    parent = {}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in pairs:
        if not (inside[i] or inside[j]):
            continue
        parent.setdefault(i,i)
        parent.setdefault(j,j)
        parent[find(i)] = find(j)
    groups = {}
    for i in parent:
        groups.setdefault(find(i),[]).append(i)
    mapping = np.arange(len(V))
    for members in groups.values():
        pinned = [i for i in members if not inside[i]]
        if len(pinned) > 1:
            continue
        principal = pinned[0] if pinned else min(members,key=lambda idx: (*V[idx],idx))
        if np.max(np.linalg.norm(V[members]-V[principal],axis=1)) <= MERGE_EPS_MM:
            mapping[members] = principal
    altered = mapping != np.arange(len(V))
    drift = np.max(np.linalg.norm(V[altered] - V[mapping[altered]], axis=1), initial=0.)
    if drift > MERGE_EPS_MM:
        raise ValueError("Boolean weld exceeded the vertex displacement limit")
    compact_faces = mapping[F]
    repeated = ((compact_faces[:, 0] == compact_faces[:, 1]) |
                (compact_faces[:, 1] == compact_faces[:, 2]) |
                (compact_faces[:, 2] == compact_faces[:, 0]))
    touched = altered[F].any(axis=1) & ~repeated
    if np.any(touched) and not _check_normal_changes(V, F[touched], compact_faces[touched], area_eps):
        raise ValueError("Boolean weld flipped or flattened a stable face")
    compact_faces = compact_faces[~repeated]
    # A rounded zero-thickness strip can leave opposed copies of a triangle.
    # Removing those copies cancels their oriented boundary exactly.
    ordered = np.sort(compact_faces, axis=1)
    _, group, counts = np.unique(ordered, axis=0, return_inverse=True, return_counts=True)
    extra = np.flatnonzero(counts[group] > 1)
    keep = np.ones(len(compact_faces), dtype=bool)
    cancellation = 0
    if len(extra):
        for key in np.unique(group[extra]):
            ids = extra[group[extra] == key]
            face = compact_faces[ids]
            positive = np.zeros(len(ids), dtype=bool)
            for shift in range(3):
                positive |= (face == np.roll(face[0], shift)).all(axis=1)
            opposite = ids[~positive]
            same = ids[positive]
            count = min(len(opposite), len(same))
            if abs(len(opposite)-len(same)) > 1:
                raise ValueError("Boolean weld left same-sided duplicate faces")
            keep[opposite[:count]] = keep[same[:count]] = False
            cancellation += 2 * count
    compact_faces = compact_faces[keep]
    v, f = _compact(V, compact_faces)
    return v, f, int(altered.sum()), int(repeated.sum())+cancellation, float(drift)


class _LocalRepair:
    def __init__(self, V, F, inside, area_eps):
        self.v, self.f, self.inside, self.area_eps = V, F.copy(), inside, area_eps
        self.max_displacement = 0.
        self.incident = [set() for _ in V]
        for i, face in enumerate(F):
            for vertex in face:
                self.incident[vertex].add(i)

    def update(self, ids, faces):
        for index, face in zip(ids, faces):
            for vertex in self.f[index]:
                self.incident[vertex].remove(index)
            self.f[index] = face
            for vertex in face:
                if vertex >= 0:
                    self.incident[vertex].add(index)

    def collapse(self, discard, keep):
        if not self.inside[discard]:
            return ()
        # Link of the edge must equal the intersection of the two vertex links.
        shared = self.incident[discard] & self.incident[keep]
        if len(shared) != 2:
            return ()
        edge_link = set(self.f[list(shared)].ravel()) - {discard, keep}
        left = set(self.f[list(self.incident[discard])].ravel())
        right = set(self.f[list(self.incident[keep])].ravel())
        if len(edge_link) != 2 or ((left & right) - {discard, keep}) != edge_link:
            return ()
        ids = sorted(self.incident[discard] - shared)
        before = self.f[ids]
        after = np.where(before == discard, keep, before)
        if not _check_normal_changes(self.v, before, after, self.area_eps):
            return ()
        existing = {tuple(sorted(self.f[i])) for i in self.incident[keep] - shared}
        if existing.intersection(map(tuple, np.sort(after, axis=1))):
            return ()
        removed = sorted(shared)
        self.update(ids+removed, list(after)+[(-1,-1,-1)]*2)
        self.max_displacement = max(self.max_displacement,
                                     float(np.linalg.norm(self.v[keep]-self.v[discard])))
        return ids or removed

    def flip_cap(self, index, a, b, c):
        other = (self.incident[a] & self.incident[b]) - {index}
        if len(other) != 1:
            return ()
        neighbor = next(iter(other))
        d = next(v for v in self.f[neighbor] if v not in (a,b))
        if c == d or not self.inside[d] or self.incident[c] & self.incident[d]:
            return ()
        p, end, tip = self.v[[a,b,c]]
        direction = end - p
        fraction = np.dot(tip-p, direction) / np.dot(direction,direction)
        if not 0. < fraction < 1. or np.linalg.norm(tip-(p+fraction*direction)) > COLLAPSE_LIMIT_MM:
            return ()
        before = self.f[[index,neighbor]]
        after = np.array([[b,c,d], [c,a,d]])
        normals, _ = _face_metrics(self.v[after])
        reference, _ = _face_metrics(self.v[before[1:]])
        if (np.any(np.linalg.norm(normals,axis=1) <= 2*self.area_eps)
                or np.any(normals @ reference[0] <= 0.)
                or not _check_normal_changes(self.v,before,after,self.area_eps)):
            return ()
        self.update([index,neighbor], after)
        return (index,neighbor)


def sanitize_boolean_mesh(V, F, area_eps=BOOLEAN_AREA_EPS_MM2, *,
                          roi_bbox=None, protected_vertices=None, return_report=False):
    """Repair float64 seam degeneracy while preserving the closed surface."""
    V, F = _mesh_arrays(V, F)
    if not np.isfinite(area_eps) or area_eps <= 0.:
        raise ValueError("Boolean cleanup requires a positive finite area threshold")
    box = np.stack((V.min(axis=0), V.max(axis=0))) if roi_bbox is None else np.asarray(roi_bbox)
    if box.shape != (2,3) or not np.isfinite(box).all() or np.any(box[0] > box[1]):
        raise ValueError("Invalid Boolean cleanup ROI")
    defects, before = _defect_mask(V, F, area_eps)
    report = {"before": before, "after": before.copy(), "welded_vertices": 0,
              "discarded_faces": 0, "collapses": 0, "cap_flips": 0,
              "max_vertex_displacement_mm": 0., "area_eps_mm2": area_eps,
              "roi_outside_vertices_unchanged": True}
    if not np.any(defects):
        result = (V,F,report)
        return result if return_report else result[:2]

    original_signature = _topology_signature(V,F)
    inside = _inside_box(V,box)
    pinned = np.empty((0,3))
    if protected_vertices is not None:
        protected = np.asarray(protected_vertices,dtype=bool)
        inside &= ~protected
        pinned = V[protected]
    outside_coords = V[~inside]
    pinned_tree = cKDTree(pinned)
    # Prefer a roundoff-scale weld. It still precedes the local edge edits,
    # but each candidate quotient must have the original manifold topology.
    last_error = None
    for tolerance in (1e-14, 1e-13, MERGE_EPS_MM):
        try:
            v, f, welded, removed, drift = _weld_rounding_vertices(
                V, F, inside, tolerance, area_eps)
            if not np.array_equal(_topology_signature(v,f), original_signature):
                raise ValueError("Boolean weld changed topology")
            editable = _inside_box(v,box)
            if len(pinned):
                editable &= pinned_tree.query(v,distance_upper_bound=MERGE_EPS_MM)[0] != 0
            lab = _LocalRepair(v,f,editable,area_eps)
            remaining, _ = _defect_mask(v,f,area_eps)
            pending = set(np.flatnonzero(remaining))
            collapses = flips = 0
            while pending:
                progress = False
                for i in sorted(pending):
                    face = lab.f[i]
                    if face[0] < 0:
                        pending.discard(i)
                        continue
                    bad, _ = _defect_mask(v,face[None],area_eps)
                    if not bad[0]:
                        pending.discard(i)
                        continue
                    _, lengths = _face_metrics(v[face][None])
                    length = np.sqrt(lengths[0])
                    short = int(length.argmin())
                    touched = ()
                    if (length[short] <= MERGE_EPS_MM or
                        length[short] <= min(COLLAPSE_LIMIT_MM,1e-8 * length.max())):
                        a,b = face[short], face[(short+1)%3]
                        touched = lab.collapse(a,b) or lab.collapse(b,a)
                        collapses += bool(touched)
                    if not touched and np.all(lab.inside[face]):
                        long = int(length.argmax())
                        touched = lab.flip_cap(i,*np.roll(face,-long))
                        flips += bool(touched)
                    if touched:
                        pending.update(touched)
                        progress = True
                if not progress and pending:
                    raise ValueError(f"No topology-preserving repair for face {min(pending)}")
            v, f = _compact(v,lab.f[lab.f[:,0] >= 0])
            _, after = _defect_mask(v,f,area_eps)
            if after["degenerate_faces"]:
                raise ValueError("Boolean cleanup left a degenerate face")
            protected = ~_inside_box(v,box)
            if len(pinned):
                protected |= pinned_tree.query(v,distance_upper_bound=MERGE_EPS_MM)[0] == 0
            if not np.array_equal(outside_coords,v[protected]):
                raise ValueError("Boolean cleanup changed a vertex outside its ROI")
            if not np.array_equal(_topology_signature(v,f),original_signature):
                raise ValueError("Boolean cleanup changed topology")
            topology = audit_mesh(v,f)
            report.update(after=after, welded_vertices=welded, discarded_faces=removed,
                          collapses=collapses, cap_flips=flips,
                          max_vertex_displacement_mm=max(drift,lab.max_displacement),
                          weld_tolerance_mm=tolerance, topology=topology)
            return (v,f,report) if return_report else (v,f)
        except ValueError as exc:
            last_error = exc
    raise ValueError(f"Boolean cleanup rejected {before['degenerate_faces']} defective faces: "
                     f"{last_error}") from last_error


def _outside_coordinates(V, F, lo, hi):
    tri = V[F]
    outside = ((tri.max(axis=1) < lo) | (tri.min(axis=1) > hi)).any(axis=1)
    return tri[outside]


def _ordered_triangles(triangles):
    records = np.ascontiguousarray(triangles).view(
        np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8")])
    ).reshape(-1, 3)
    ordered = np.sort(records, axis=1)
    return np.sort(ordered.view(np.dtype([
        ("a", records.dtype), ("b", records.dtype), ("c", records.dtype)
    ])).reshape(-1))


def _audit_outside(V, F, U, G, lo, hi):
    """Check unchanged triangles disjoint from the addition box by coordinates.

    CGAL can retriangulate intersecting old faces. Outside the operand's
    closed box the exact set union cannot create a surface. A disjoint face
    must retain its coordinates bit for bit. A closest-point centroid audit
    alone is unstable for the very thin triangles of the frozen inputs.
    """
    old_tri = _ordered_triangles(_outside_coordinates(V, F, lo, hi))
    new_tri = _ordered_triangles(_outside_coordinates(U, G, lo, hi))
    if not np.array_equal(old_tri, new_tri):
        raise ValueError("Boolean displaced surface geometry outside the addition box")


def _change_box(V, F, U, G, provenance):
    new_coords = U[G[provenance >= len(F)]].reshape(-1,3)
    retained_old = provenance[provenance < len(F)]
    removed = np.ones(len(F), dtype=bool)
    removed[retained_old] = False
    changed = np.concatenate((new_coords, V[F[removed]].reshape(-1,3)))
    return np.stack((changed.min(axis=0), changed.max(axis=0))) if len(changed) else None


def _audit_roi_coordinates(V, U, roi):
    if roi is None:
        return
    a, b = V[~_inside_box(V,roi)], U[~_inside_box(U,roi)]
    if len(a) != len(b):
        raise ValueError("Boolean changed vertex count outside its ROI")
    a_order = np.lexsort(a.T)
    b_order = np.lexsort(b.T)
    if not np.array_equal(a[a_order],b[b_order]):
        raise ValueError("Boolean moved a vertex outside its ROI")


def _intersection_scale(error):
    """Bound the support of every exact intersection by intersected AABBs."""
    while error is not None and not isinstance(error, _SelfIntersection):
        error = error.__cause__
    if error is None:
        return None
    vertices, faces = error.vertices, error.faces
    hits = _cgal().remesh_self_intersections(
        vertices, faces, detect_only=True, first_only=False
    )[2]
    if not len(hits):
        return None
    triangles = vertices[faces[hits]]
    lo = triangles.min(axis=2).max(axis=1)
    hi = triangles.max(axis=2).min(axis=1)
    diagonals = np.linalg.norm(np.maximum(0., hi - lo), axis=1)
    maximum = float(diagonals.max())
    return {
        "pair_count": len(hits),
        "max_intersection_aabb_diagonal_mm": maximum,
        "micro_limit_mm": MICRO_INTERSECTION_BOUND_MM,
        "all_intersections_microscopic": maximum <= MICRO_INTERSECTION_BOUND_MM,
        "sample_face_pairs": hits[:8].tolist(),
        "sample_triangle_points_mm": triangles[:2].tolist(),
    }


def _audit_monotonicity(vertices, candidate_v, candidate_f, label, *, winding=False):
    distance = igl.signed_distance(
        vertices, candidate_v, candidate_f, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )[0]
    if winding:
        # Only signs outside the tolerance band affect this audit. Recompute
        # them using the signed winding test, independent of thin-facet normals.
        exterior_test = np.abs(distance) > MONOTONIC_TOLERANCE_MM
        if exterior_test.any():
            points = vertices[exterior_test]
            signed, _, closest, _ = igl.signed_distance(
                points, candidate_v, candidate_f, igl.SIGNED_DISTANCE_TYPE_WINDING_NUMBER
            )
            distance[exterior_test] = np.copysign(np.linalg.norm(points - closest, axis=1), signed)
    if np.any(distance > MONOTONIC_TOLERANCE_MM):
        raise ValueError(f"Boolean removed {label} vertex {int(np.argmax(distance))}, "
                         f"{distance.max():.9g} mm")
    return float(distance.max())


def _manifold_union(V, F, A, B, guard_shape):
    """Mesh64 only. Keep the two overlapping additives separate until union."""
    import manifold3d as m

    def operand(v, f, first):
        ids = np.arange(first, first + len(f), dtype=np.uint64)
        solid = m.Manifold(m.Mesh64(np.ascontiguousarray(v, dtype=np.float64),
                                   np.ascontiguousarray(f, dtype=np.uint64), face_id=ids))
        if solid.status() != m.Error.NoError:
            raise ValueError(f"Invalid Mesh64 operand: {solid.status()}")
        # Preserve coordinates, winding and source face IDs, including coplanar faces.
        roundtrip = solid.to_mesh64()
        mapped = np.asarray(roundtrip.face_id, dtype=np.int64) - first
        if not np.array_equal(np.sort(mapped), np.arange(len(f))):
            raise ValueError("Mesh64 lost input faces")
        if not np.array_equal(roundtrip.vert_properties[roundtrip.tri_verts], v[f[mapped]]):
            raise ValueError("Mesh64 changed input triangle coordinates")
        return solid

    nv, nf = guard_shape
    result = operand(V, F, 0)
    if nf:
        result = result + operand(A[:nv], B[:nf], len(F))
    if nf < len(B):
        result = result + operand(A[nv:], B[nf:] - nv, len(F) + nf)
    if result.status() != m.Error.NoError or result.is_empty():
        raise ValueError(f"Manifold union failed: {result.status()}")
    mesh = result.to_mesh64()
    provenance = np.asarray(mesh.face_id, dtype=np.int64)
    if (len(provenance) != len(mesh.tri_verts) or np.any(provenance < 0)
            or np.any(provenance >= len(F) + len(B))):
        raise ValueError("Missing Boolean face provenance")
    return (np.array(mesh.vert_properties, dtype=np.float64, order="C"),
            np.array(mesh.tri_verts, dtype=np.int64, order="C"), provenance)


def _union_candidate(V, F, A, B, old, previous, increment, state, backend, guard_shape):
    start = perf_counter()
    if backend == "manifold":
        U, G, provenance = _manifold_union(V, F, A, B, guard_shape)
    elif backend == "cgal":
        U, G, provenance = _cgal().mesh_boolean(V, F, A, B, "union")
    else:
        raise ValueError(f"Unsupported Boolean backend {backend}")
    seconds = perf_counter() - start
    state.update(vertices=U, faces=G)
    roi = _change_box(V, F, U, G, provenance)
    lo, hi = A.min(axis=0), A.max(axis=0)
    if roi is None:
        bad, counts = _defect_mask(U, G, BOOLEAN_AREA_EPS_MM2)
        state["before"] = counts
        if bad.any():
            raise ValueError("Degenerate CGAL output without a change ROI")
        cleanup = dict(before=counts, after=counts.copy(), welded_vertices=0,
                       discarded_faces=0, collapses=0, cap_flips=0,
                       roi_outside_vertices_unchanged=True)
    else:
        candidate_tri = U[G]
        unchanged = ((candidate_tri.max(axis=1) < lo)
                     | (candidate_tri.min(axis=1) > hi)).any(axis=1)
        pinned = np.zeros(len(U), dtype=bool)
        pinned[G[unchanged]] = True
        U, G, cleanup = sanitize_boolean_mesh(U, G, roi_bbox=roi, protected_vertices=pinned,
                                               return_report=True)
    state.update(vertices=U, faces=G, cleanup=cleanup)
    result = cleanup.pop("topology", None) or audit_mesh(U, G)
    _audit_outside(V, F, U, G, lo, hi)
    _audit_roi_coordinates(V, U, roi)
    recorded_roi = None if roi is None else roi.tolist()
    if result["volume_mm3"] < old["volume_mm3"] - 1e-8:
        raise ValueError("Boolean reduced mesh volume")
    cleanup.update(topology=result, old_vertices_max_signed_distance_mm=
                   _audit_monotonicity(V, U, G, "old", winding=previous is not None))
    if previous is not None:
        P, Q, prior = previous
        # This box is supplied by the latest addition. The audit applies to
        # the committed geometry, independently of the immutable union base.
        try:
            _audit_outside(P, Q, U, G, *increment)
            _audit_roi_coordinates(P, U, increment)
        except ValueError as exc:
            raise ValueError(f"Previous committed D outside increment audit: {exc}") from exc
        previous_distance = _audit_monotonicity(P, U, G, "previous committed", winding=True)
        if result["volume_mm3"] < prior["volume_mm3"] - 1e-8:
            raise ValueError("Boolean reduced previous committed mesh volume")
        cleanup.update(previous_vertices_max_signed_distance_mm=previous_distance,
                       previous_mesh_vertex_count=len(P),
                       previous_mesh_volume_mm3=prior["volume_mm3"],
                       previous_outside_increment_unchanged=True,
                       immutable_base_change_bbox_mm=recorded_roi,
                       allowed_increment_bbox_mm=increment.tolist())
        # An identical triangle set cannot change geometry. Avoid sorting
        # the whole candidate on the common, measurably growing path.
        same_volume = abs(result["volume_mm3"] - prior["volume_mm3"]) <= 1e-8
        same_surface = same_volume and _same_triangles_in_box(P, Q, U, G, increment)
        roi = None if same_surface else increment
    cleanup.update(backend=backend, engine_seconds=seconds, input_faces=[len(F), len(B)],
                   old_volume_mm3=old["volume_mm3"], outside_unchanged=True,
                   roi_coordinates_checked=True, volume_nondecreasing=True,
                   monotonicity_checked=True)
    cleanup["change_bbox_mm"] = roi.tolist() if roi is not None else None
    return U, G, roi, cleanup


def _same_triangles_in_box(V, F, U, G, box):
    def chosen(vertices, faces):
        triangles = vertices[faces]
        intersects = ((triangles.max(axis=1) >= box[0])
                      & (triangles.min(axis=1) <= box[1])).all(axis=1)
        return _ordered_triangles(triangles[intersects])
    return np.array_equal(chosen(V, F), chosen(U, G))


def boolean_union_D(V_D, F_D, V_add, F_add, *, diagnostic_dir=None,
                    additions_overlap=False, return_report=False,
                    previous_mesh=None, increment_bbox=None,
                    retry_micro_intersections=False, backend="cgal", guard_shape=(0, 0)):
    """Union D and material additions with hard closed-surface audits.

    A fresh union against an immutable D0 also accepts the previous committed
    mesh and the latest increment box. Both old surfaces are checked. The
    optional recovery translates the complete additive operand in XY and is
    available only after a numerically microscopic self-intersection.
    """
    V, F = _mesh_arrays(V_D, F_D)
    A, B = _mesh_arrays(V_add, F_add)
    state = {}
    attempts = []
    attempted = A
    try:
        old = audit_mesh(V, F)
        audit_mesh(A, B, check_self_intersections=not additions_overlap)
        if (previous_mesh is None) != (increment_bbox is None):
            raise ValueError("Previous committed D and its allowed increment box must be supplied together")
        previous = increment = None
        if previous_mesh is not None:
            P, Q = _mesh_arrays(*previous_mesh)
            increment = np.asarray(increment_bbox, dtype=np.float64)
            if increment.shape != (2, 3) or not np.isfinite(increment).all() or np.any(increment[0] > increment[1]):
                raise ValueError("Invalid previous-mesh increment box")
            previous = (P, Q, audit_mesh(P, Q))
        initial_cause = None
        for i, translation in enumerate(((0., 0., 0.),) + _RETRY_XY_MM):
            state = {}
            attempted = A
            displacement = 0.
            if i:
                attempted = A.copy()
                attempted[:, :2] += translation[:2]
                displacement = float(np.linalg.norm(attempted[:, :2] - A[:, :2], axis=1).max())
            entry = dict(attempt=i + 1, translation_mm=list(translation),
                         max_additive_displacement_mm=displacement, passed=False)
            attempts.append(entry)
            try:
                if i:
                    audit_mesh(attempted, B, check_self_intersections=not additions_overlap)
                U, G, roi, cleanup = _union_candidate(
                    V, F, attempted, B, old, previous, increment, state, backend, guard_shape)
            except (ValueError, RuntimeError) as exc:
                entry["error"] = str(exc)
                if i == 0 and retry_micro_intersections:
                    scale = _intersection_scale(exc)
                    entry["intersection_scale"] = scale
                    if scale is not None and scale["all_intersections_microscopic"]:
                        initial_cause = str(exc)
                        continue
                if i == 0 or i == len(_RETRY_XY_MM):
                    raise
                continue
            entry["passed"] = True
            cleanup.update(boolean_attempts=attempts, retry_used=i > 0,
                           retry_cause=initial_cause, applied_translation_mm=list(translation),
                           max_additive_displacement_mm=displacement)
            output = (U, G, roi)
            return (*output, cleanup) if return_report else output
    except Exception as exc:
        if diagnostic_dir is not None:
            directory = Path(diagnostic_dir)
            write_ply(directory / "boolean_old_mm.ply", V, F)
            write_ply(directory / "boolean_add_mm.ply", A, B)
            if attempted is not A:
                write_ply(directory / "boolean_retry_add_mm.ply", attempted, B)
            failed_v, failed_f = state.get("vertices"), state.get("faces")
            details = dict(state.get("cleanup", {}))
            if failed_v is not None and len(failed_f):
                write_ply(directory / "boolean_failed_mm.ply", failed_v, failed_f)
                if "before" not in details:
                    _, details["before"] = _defect_mask(failed_v, failed_f, BOOLEAN_AREA_EPS_MM2)
            write_json(directory / "boolean_cleanup_failure.json",
                       dict(details, error=str(exc), boolean_attempts=attempts))
        raise
