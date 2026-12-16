"""Uniform feature proposals for the continuous erosion Phi=sd_D+radius.

The immutable D triangles, their edge normal arcs and vertex spherical normal
cones generate every positive-area boundary feature. Candidate points are never
moved. Exact D distance, material sign and the proposed closest witness reject
occluded/convex features. Gnomonic vertex proposals include their spherical
Jacobian in rejection; all three accepted proposal densities are therefore one
common constant per unit true-C area. Wide/uncertain vertex cones fall back to
the full sphere instead of disappearing. Nodal caches and MC C are not used.

Finite pools measure coverage; they do not prove a finite sample hits every
connected surface region. The feature-generation argument supplies support,
subject to the declared floating numerical tolerances and manifold assumptions.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import trimesh
from numba import njit

@njit(cache=True)
def _vertex_cones(faces, normals, vertex_count):
    """Small per-vertex 2D monotone hulls, with no Qhull precision fallback."""
    sizes = np.zeros(vertex_count, np.int64)
    for face in faces:
        for v in face:
            sizes[v] += 1
    ptr = np.zeros(vertex_count + 1, np.int64)
    ptr[1:] = np.cumsum(sizes)
    ids = np.empty(ptr[-1], np.int64)
    cursor = ptr[:-1].copy()
    for f in range(len(faces)):
        for v in faces[f]:
            ids[cursor[v]] = f
            cursor[v] += 1
    base = np.zeros((vertex_count, 3))
    basis_u = np.zeros((vertex_count, 3))
    basis_v = np.zeros((vertex_count, 3))
    modes = np.zeros(vertex_count, np.int8)  # 0 zero, 1 gnomonic, 2 full sphere
    area = np.zeros(vertex_count)
    hull_size = np.zeros(vertex_count, np.int64)
    hull = np.zeros((ptr[-1], 2))
    for v in range(vertex_count):
        start, end = ptr[v], ptr[v + 1]
        ns = normals[ids[start:end]]
        mean = np.zeros(3)
        for n in ns:
            mean += n
        norm = np.sqrt(np.sum(mean * mean))
        if norm < 1e-12:
            modes[v], area[v] = 2, 4 * np.pi
            continue
        b = mean / norm
        base[v] = b
        axis = np.zeros(3)
        axis[np.argmin(np.abs(b))] = 1.
        u = np.cross(b, axis)
        u /= np.sqrt(np.sum(u * u))
        w = np.cross(b, u)
        basis_u[v], basis_v[v] = u, w
        min_dot = 1.
        for n in ns:
            min_dot = min(min_dot, np.sum(n * b))
        # A full sphere is a complete, better-conditioned proposal for wide cones.
        if min_dot <= .05:
            modes[v], area[v] = 2, 4 * np.pi
            continue
        xy = np.zeros((len(ns), 2))
        for i in range(len(ns)):
            z = np.sum(ns[i] * b)
            xy[i, 0], xy[i, 1] = np.sum(ns[i] * u) / z, np.sum(ns[i] * w) / z
        # Valence is small; insertion lexicographic sort avoids global allocations.
        for i in range(1, len(xy)):
            xx, yy, j = xy[i, 0], xy[i, 1], i - 1
            while j >= 0:
                if xy[j, 0] < xx or (xy[j, 0] == xx and xy[j, 1] <= yy):
                    break
                xy[j + 1] = xy[j]
                j -= 1
            xy[j + 1, 0], xy[j + 1, 1] = xx, yy
        unique = np.empty_like(xy)
        count = 0
        for xy_i in xy:
            if count == 0 or np.sum((xy_i - unique[count - 1]) ** 2) > 1e-28:
                unique[count] = xy_i
                count += 1
        if count < 3:
            continue
        h = np.empty((2 * count + 1, 2))
        k = 0
        for i in range(count):
            while k >= 2:
                a, b2 = h[k - 1] - h[k - 2], unique[i] - h[k - 2]
                if a[0] * b2[1] - a[1] * b2[0] > 0:
                    break
                k -= 1
            h[k] = unique[i]
            k += 1
        lower = k + 1
        for i in range(count - 2, -1, -1):
            while k >= lower:
                a, b2 = h[k - 1] - h[k - 2], unique[i] - h[k - 2]
                if a[0] * b2[1] - a[1] * b2[0] > 0:
                    break
                k -= 1
            h[k] = unique[i]
            k += 1
        k -= 1
        a2 = 0.
        for i in range(k):
            j = (i + 1) % k
            a2 += h[i, 0] * h[j, 1] - h[j, 0] * h[i, 1]
        planar_area = abs(a2) / 2
        if planar_area <= 1e-26:
            continue
        modes[v], area[v], hull_size[v] = 1, planar_area, k
        hull[start:start + k] = h[:k]
    return ptr, base, basis_u, basis_v, modes, area, hull_size, hull


@njit(cache=True)
def _sample_vertex_normals(vertex_ids, randoms, ptr, base, basis_u, basis_v, modes, hull_size, hull):
    out = np.zeros((len(vertex_ids), 3))
    jacobian = np.ones(len(vertex_ids))
    for row in range(len(vertex_ids)):
        v = vertex_ids[row]
        if modes[v] == 2:
            z = 1 - 2 * randoms[row, 0]
            a = 2 * np.pi * randoms[row, 1]
            rr = math.sqrt(max(0., 1 - z * z))
            out[row] = np.array([rr * math.cos(a), rr * math.sin(a), z])
            continue
        h = hull[ptr[v]:ptr[v] + hull_size[v]]
        # A fan about vertex 0 triangulates the convex polygon without overlap.
        total = 0.
        for j in range(1, len(h) - 1):
            a, b = h[j] - h[0], h[j + 1] - h[0]
            total += abs(a[0] * b[1] - a[1] * b[0])
        wanted = randoms[row, 0] * total
        cumulative = 0.
        selected = len(h) - 2
        for j in range(1, len(h) - 1):
            a, b = h[j] - h[0], h[j + 1] - h[0]
            cumulative += abs(a[0] * b[1] - a[1] * b[0])
            if cumulative >= wanted:
                selected = j
                break
        s = math.sqrt(randoms[row, 1])
        x = (1 - s) * h[0] + s * (1 - randoms[row, 2]) * h[selected] + s * randoms[row, 2] * h[selected + 1]
        norm = math.sqrt(1 + np.sum(x * x))
        out[row] = (base[v] + x[0] * basis_u[v] + x[1] * basis_v[v]) / norm
        jacobian[row] = 1 / norm ** 3
    return out, jacobian


class FeatureSurfaceSampler:
    """Area-density mixture on continuous C; accepts ContinuousClosingState."""

    def __init__(self, state, *, distance_tolerance=None, witness_tolerance=None):
        started = time.perf_counter()
        self.state = state
        self.original_vertices, self.original_faces = len(state.V), len(state.F)
        # MC can encode a zero-width seam using bit-identical duplicated
        # vertices and zero-area triangles. Canonicalize this parameterization
        # only; every exact-distance/sign query still uses immutable original D.
        # Coincident vertices must share one proposal or spherical patches would
        # be multiply counted and the nominally uniform mixture would be biased.
        self.V, inverse = np.unique(np.asarray(state.V), axis=0, return_inverse=True)
        self.F = inverse[np.asarray(state.F)]
        initial_tri = self.V[self.F]
        initial_cross = np.cross(initial_tri[:, 1] - initial_tri[:, 0], initial_tri[:, 2] - initial_tri[:, 0])
        nonzero = np.linalg.norm(initial_cross, axis=1) > 0
        self.removed_zero_area_faces = int((~nonzero).sum())
        self.F = self.F[nonzero]
        self.merged_identical_vertices = self.original_vertices - len(self.V)
        self.radius = float(state.Rclose)
        self.mesh = trimesh.Trimesh(self.V, self.F, process=False)
        if not self.mesh.is_watertight or not self.mesh.is_winding_consistent:
            raise ValueError('Closed consistently oriented manifold D required after exact-coordinate seam canonicalization')
        self.extent = max(1., float(np.linalg.norm(np.ptp(self.V, axis=0))))
        self.distance_tolerance = float(distance_tolerance or 8192 * np.finfo(float).eps * self.extent)
        self.witness_tolerance = float(witness_tolerance or 64 * self.distance_tolerance)
        tri = self.V[self.F]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        cross_length = np.linalg.norm(cross, axis=1)
        if np.any(cross_length <= 0):
            raise ValueError('Degenerate D faces cannot define a complete proposal')
        self.face_normals = cross / cross_length[:, None]
        self.face_area = cross_length / 2
        edges = np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), axis=1)
        edge_faces = np.tile(np.arange(len(self.F)), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges, edge_faces = edges[order], edge_faces[order]
        start = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)]
        starts = np.flatnonzero(start)
        if np.any(np.diff(np.r_[starts, len(edges)]) != 2):
            raise ValueError('Every edge must have exactly two incident faces')
        self.edges = edges[starts]
        self.edge_faces = np.c_[edge_faces[starts], edge_faces[starts + 1]]
        self.edge_n0, n1 = self.face_normals[self.edge_faces[:, 0]], self.face_normals[self.edge_faces[:, 1]]
        dot = np.clip(np.einsum('ij,ij->i', self.edge_n0, n1), -1, 1)
        # atan2 resolves tiny coplanar angles more reliably than arccos.
        sine = np.linalg.norm(np.cross(self.edge_n0, n1), axis=1)
        self.edge_theta = np.arctan2(sine, dot)
        self.edge_tangent = np.zeros_like(n1)
        ordinary = sine > 1e-12
        self.edge_tangent[ordinary] = (n1[ordinary] - dot[ordinary, None] * self.edge_n0[ordinary]) / sine[ordinary, None]
        fallback = (~ordinary) & (dot < 0)
        if fallback.any():
            axis = self.V[self.edges[fallback, 1]] - self.V[self.edges[fallback, 0]]
            axis /= np.linalg.norm(axis, axis=1)[:, None]
            self.edge_tangent[fallback] = np.cross(axis, self.edge_n0[fallback])
            self.edge_theta[fallback] = 2 * np.pi
        self.edge_fallback_count = int(fallback.sum())
        length = np.linalg.norm(self.V[self.edges[:, 1]] - self.V[self.edges[:, 0]], axis=1)
        self.edge_area = length * self.radius * self.edge_theta
        (self.vertex_ptr, self.vertex_base, self.vertex_u, self.vertex_v, self.vertex_mode,
         solid_proposal_area, self.vertex_hull_size, self.vertex_hull) = _vertex_cones(self.F, self.face_normals, len(self.V))
        self.vertex_area = solid_proposal_area * self.radius ** 2
        self.patch_areas = np.array([self.face_area.sum(), self.edge_area.sum(), self.vertex_area.sum()])
        self.total_proposal_area = float(self.patch_areas.sum())
        self.feature_cdfs = [np.cumsum(a) for a in [self.face_area, self.edge_area, self.vertex_area]]
        self.build_seconds = time.perf_counter() - started

    def metadata(self):
        return dict(authority='Phi(x)=sd_D(x)+erosion_radius', nodal_or_MC_geometry_used=False,
                    radius=self.radius, vertices=len(self.V), faces=len(self.F), edges=len(self.edges),
                    original_vertices=self.original_vertices, original_faces=self.original_faces,
                    merged_bit_identical_vertices=self.merged_identical_vertices,
                    removed_zero_area_faces=self.removed_zero_area_faces,
                    canonicalization_scope='Proposal parameterization only; original D remains exact distance/sign authority; no coordinate moved.',
                    vertex_gnomonic=int((self.vertex_mode == 1).sum()), vertex_full_sphere=int((self.vertex_mode == 2).sum()),
                    vertex_zero_area=int((self.vertex_mode == 0).sum()), edge_full_circle=self.edge_fallback_count,
                    proposal_area_by_type=dict(zip(['face', 'edge', 'vertex'], self.patch_areas.tolist())),
                    total_proposal_area=self.total_proposal_area, distance_tolerance=self.distance_tolerance,
                    witness_tolerance=self.witness_tolerance, build_seconds=self.build_seconds,
                    sign_policy=getattr(self.state, 'sign_policy', 'state_query'),
                    coverage_support='All D faces, all shortest edge normal arcs (antipodal full circle), all incident-normal convex vertex cones (wide cones full sphere). Exact D sign/distance/witness rejects invalid candidates. No feature class is omitted; finite coverage remains statistical.')

    def propose(self, count, rng):
        kinds = np.searchsorted(np.cumsum(self.patch_areas), rng.random(count) * self.total_proposal_area, side='right')
        feature = np.empty(count, np.int64)
        witnesses, normals = np.empty((count, 3)), np.empty((count, 3))
        jacobian = np.ones(count)
        for kind in range(3):
            where = np.flatnonzero(kinds == kind)
            if not len(where):
                continue
            ids = np.searchsorted(self.feature_cdfs[kind], rng.random(len(where)) * self.patch_areas[kind], side='right')
            feature[where] = ids
            if kind == 0:
                tri = self.V[self.F[ids]]
                uv = rng.random((len(ids), 2)); a = np.sqrt(uv[:, 0])
                bary = np.c_[1 - a, a * (1 - uv[:, 1]), a * uv[:, 1]]
                witnesses[where] = np.einsum('ijk,ij->ik', tri, bary)
                normals[where] = self.face_normals[ids]
            elif kind == 1:
                u, a = rng.random((2, len(ids)))
                ends = self.V[self.edges[ids]]
                witnesses[where] = ends[:, 0] + u[:, None] * (ends[:, 1] - ends[:, 0])
                angle = a * self.edge_theta[ids]
                normals[where] = np.cos(angle)[:, None] * self.edge_n0[ids] + np.sin(angle)[:, None] * self.edge_tangent[ids]
            else:
                witnesses[where] = self.V[ids]
                normals[where], jacobian[where] = _sample_vertex_normals(ids, rng.random((len(ids), 3)), self.vertex_ptr, self.vertex_base, self.vertex_u, self.vertex_v, self.vertex_mode, self.vertex_hull_size, self.vertex_hull)
        points = witnesses - self.radius * normals
        return dict(points=points, normals=normals, witnesses=witnesses, patch_types=kinds.astype(np.int8), feature_ids=feature, jacobian=jacobian)

    def sample(self, count, *, seed=20261030, min_z=None, batch_size=131072, max_proposals=50000000, progress=None):
        """Return exactly count samples; min_z is a declared domain restriction.

        Geometry acceptance and Jacobian are independent of the optional domain.
        Rejected candidates are discarded, never projected onto another patch.
        """
        started = time.perf_counter()
        rng = np.random.default_rng(seed)
        chunks, returned = [], 0
        proposed = np.zeros(3, np.int64)
        jacobian_kept = np.zeros(3, np.int64)
        geometric_kept = np.zeros(3, np.int64)
        domain_kept = np.zeros(3, np.int64)
        total = 0
        maximum_phi, maximum_witness_error = 0., 0.
        while returned < count:
            batch = min(batch_size, max_proposals - total)
            if batch <= 0:
                raise RuntimeError('Proposal budget exhausted: ' + str(dict(returned=returned, requested=count, proposed=total)))
            candidate = self.propose(batch, rng)
            total += batch
            kinds = candidate['patch_types']
            proposed += np.bincount(kinds, minlength=3)
            jac = rng.random(batch) < candidate['jacobian']
            jacobian_kept += np.bincount(kinds[jac], minlength=3)
            query_ids = np.flatnonzero(jac)
            p = candidate['points'][query_ids]
            q = self.state._query(p)
            phi = q['signed_distance'] + self.radius
            witness_error = np.linalg.norm(q['closest_point'] - candidate['witnesses'][query_ids], axis=1)
            good = q['inside'] & (np.abs(phi) <= self.distance_tolerance) & (witness_error <= self.witness_tolerance)
            ids = query_ids[good]
            geometric_kept += np.bincount(kinds[ids], minlength=3)
            if len(ids):
                maximum_phi = max(maximum_phi, float(np.abs(phi[good]).max()))
                maximum_witness_error = max(maximum_witness_error, float(witness_error[good].max()))
            if min_z is not None:
                ids = ids[candidate['points'][ids, 2] > min_z]
            domain_kept += np.bincount(kinds[ids], minlength=3)
            keep = ids[:count - returned]
            if len(keep):
                chunks.append({key: candidate[key][keep] for key in ['points', 'normals', 'witnesses', 'patch_types', 'feature_ids']})
                returned += len(keep)
            if progress:
                progress(dict(returned=returned, requested=count, proposals=total, seconds=time.perf_counter() - started))
        out = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
        by_type = {}
        labels = ['face', 'edge', 'vertex']
        for k, label in enumerate(labels):
            fraction = float(geometric_kept[k] / proposed[k]) if proposed[k] else 0.
            by_type[label] = dict(proposed=int(proposed[k]), after_jacobian=int(jacobian_kept[k]), geometry_accepted=int(geometric_kept[k]),
                                  domain_accepted=int(domain_kept[k]), returned=int((out['patch_types'] == k).sum()),
                                  geometry_acceptance_fraction=fraction, estimated_area=float(self.patch_areas[k] * fraction),
                                  estimated_domain_area=float(self.patch_areas[k] * domain_kept[k] / proposed[k]) if proposed[k] else 0.)
        probability = float(geometric_kept.sum() / total)
        area = self.total_proposal_area * probability
        area_se = self.total_proposal_area * math.sqrt(probability * (1 - probability) / total)
        out['report'] = dict(count=count, seed=seed, min_z=min_z, proposals=total, acceptance_fraction=float(domain_kept.sum() / total),
                             geometry_acceptance_fraction=probability, estimated_no_floor_area=area, estimated_no_floor_area_standard_error=area_se,
                             estimated_domain_area=float(self.total_proposal_area * domain_kept.sum() / total), by_patch_type=by_type,
                             max_abs_phi=maximum_phi, max_witness_error=maximum_witness_error, points_moved=False,
                             seconds=time.perf_counter() - started, sampler=self.metadata())
        return out


def head_geometry_audit(state, samples, tool_radius=2 / 30, guard=None):
    """Analytic continuous head clearance, retaining exact proposed contact p."""
    p, n, q = (samples[k] for k in ['points', 'normals', 'witnesses'])
    # This also checks both equivalent center constructions, without serialization.
    c = q - (state.Rclose - tool_radius) * n
    touch = np.abs(np.linalg.norm(c - p, axis=1) - tool_radius)
    phi_c = np.asarray(state.value(c))
    if guard is None:
        gpu = getattr(state, '_scene', None)
        scene_guard = getattr(gpu, 'roundoff', 0.)
        place_guard = 16 * np.finfo(np.float32).eps * max(1., float(np.max(np.abs(p))) + tool_radius)
        guard = scene_guard + place_guard
    upper = np.maximum(0., tool_radius - phi_c + guard)
    um = 30000.
    return dict(count=len(p), tool_radius=tool_radius, guard_um=float(guard * um),
                max_touch_error=float(touch.max()), max_equivalent_center_error=float(np.linalg.norm(c - p - tool_radius * n, axis=1).max()),
                head_gap_upper_um_quantiles=np.quantile(upper * um, [0, .5, .9, .99, 1]).tolist(),
                over_5um=int((upper * um > 5).sum()), phi_center_quantiles=np.quantile(phi_c, [0, .5, .9, .99, 1]).tolist(),
                authority='same continuous Phi for target and head; 1-Lipschitz bound; finite sampled contacts')


def coverage_comparison(reference, independent_pool):
    from scipy.spatial import cKDTree
    p, pool = reference['points'], independent_pool['points']
    distance, closest = cKDTree(p).query(pool, workers=4)
    return dict(reference_count=len(p), independent_pool_count=len(pool), pool_has_no_collision_filter=True,
                distance_to_reference_mm_quantiles=np.quantile(distance * 30, [0, .5, .9, .99, 1]).tolist(),
                by_patch_type={name: dict(count=int((independent_pool['patch_types'] == k).sum()),
                                         distance_mm_quantiles=np.quantile(distance[independent_pool['patch_types'] == k] * 30, [0, .5, .9, .99, 1]).tolist() if np.any(independent_pool['patch_types'] == k) else None,
                                         covered_reference_points=int(len(np.unique(closest[independent_pool['patch_types'] == k]))))
                               for k, name in enumerate(['face', 'edge', 'vertex'])},
                scope='Independent random feature-area geometry pool; nearest-neighbor spacing is statistical coverage evidence, not a continuum no-miss proof.')


def _save_samples(path, samples):
    np.savez_compressed(path, **{key: value for key, value in samples.items() if key != 'report'})


