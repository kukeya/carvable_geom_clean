"""A sampled zero-surface graph built directly from one frozen raw SDF.

Nodes are the exact linear roots on grid edges.  A grid face joins its edge
roots according to its bilinear interpolant (including the asymptotic face
decider).  Connected boundary contours in each cell define sampled patches.
No mesh triangles, smoothed scalar field, or whole-cylinder proof is used.

This is a discrete branch representation, not a proof of the continuous
trilinear topology inside an ambiguous cell.  Its resolution is the raw grid.
"""
from dataclasses import dataclass
import heapq

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda function: function


# Corner order is x*4+y*2+z; edge directions are x, then y, then z.
_EDGE_CORNERS = np.array([
    [0,4], [1,5], [2,6], [3,7],
    [0,2], [1,3], [4,6], [5,7],
    [0,1], [2,3], [4,5], [6,7]], dtype=np.int64)
_FACE_EDGES = np.array([
    [4,9,5,8], [6,11,7,10],
    [0,10,1,8], [2,11,3,9],
    [0,6,2,4], [1,7,3,5]], dtype=np.int64)
_FACE_CORNERS = np.array([
    [0,2,3,1], [4,6,7,5],
    [0,4,5,1], [2,6,7,3],
    [0,4,6,2], [1,5,7,3]], dtype=np.int64)


@njit(cache=True)
def _cell_components(raw, nodes):
    """Local face contours; return per-edge local patch labels and stars."""
    count = len(nodes)
    labels = np.full((count, 12), -1, dtype=np.int64)
    links = np.empty((count*66, 2), dtype=np.int64)
    used = 0
    ambiguous_faces = 0
    singular_faces = 0
    for row in range(count):
        parent = np.arange(12)
        for face in range(6):
            active = np.empty(4, dtype=np.int64)
            number = 0
            for j in range(4):
                e = _FACE_EDGES[face, j]
                if nodes[row, e] >= 0:
                    active[number] = j
                    number += 1
            if number == 2:
                left = _FACE_EDGES[face, active[0]]
                right = _FACE_EDGES[face, active[1]]
                while parent[left] != left:
                    left = parent[left]
                while parent[right] != right:
                    right = parent[right]
                parent[right] = left
            elif number == 4:
                ambiguous_faces += 1
                corners = _FACE_CORNERS[face]
                determinant = raw[row, corners[0]]*raw[row, corners[2]] - raw[row, corners[1]]*raw[row, corners[3]]
                if determinant == 0.:
                    # At the bilinear saddle the four branches really meet.
                    singular_faces += 1
                    pair_count = 3
                    first = np.array([0, 0, 0])
                    second = np.array([1, 2, 3])
                elif determinant > 0.:
                    pair_count = 2
                    first = np.array([0, 2])
                    second = np.array([1, 3])
                else:
                    pair_count = 2
                    first = np.array([0, 1])
                    second = np.array([3, 2])
                for pair in range(pair_count):
                    left = _FACE_EDGES[face, first[pair]]
                    right = _FACE_EDGES[face, second[pair]]
                    while parent[left] != left:
                        left = parent[left]
                    while parent[right] != right:
                        right = parent[right]
                    parent[right] = left
        for edge in range(12):
            node = nodes[row, edge]
            if node < 0:
                continue
            root = edge
            while parent[root] != root:
                root = parent[root]
            labels[row, edge] = root
        # Complete local patch links improve the sampled intrinsic metric.
        # Chords approximate surface paths only at the raw-cell resolution.
        for first in range(12):
            if nodes[row, first] < 0:
                continue
            for second in range(first+1, 12):
                if labels[row, first] == labels[row, second]:
                    links[used, 0] = nodes[row, first]
                    links[used, 1] = nodes[row, second]
                    used += 1
    return labels, links[:used], ambiguous_faces, singular_faces


@njit(cache=True)
def _support_walk(points, indptr, neighbors, seed, limit):
    """Finite-radius local Dijkstra, no full-graph work or iteration budget."""
    distance = {seed: 0.}
    pending = [(0., seed)]
    while pending:
        value, node = heapq.heappop(pending)
        if value != distance[node]:
            continue
        for slot in range(indptr[node], indptr[node+1]):
            other = np.int64(neighbors[slot])
            offset = points[other]-points[node]
            proposal = value + np.sqrt(np.dot(offset, offset))
            previous = distance.get(other, np.inf)
            if proposal <= limit and proposal < previous:
                distance[other] = proposal
                heapq.heappush(pending, (proposal, other))
    nodes = np.array(list(distance.keys()), dtype=np.int64)
    values = np.empty(len(nodes), dtype=np.float64)
    for index in range(len(nodes)):
        values[index] = distance[nodes[index]]
    return nodes, values


@njit(cache=True, fastmath=False)
def _nearest_in_patch(points, vertices, patches, keys, offsets, nodes):
    """Keep the first (lowest ID) node on exact ties, like argmin."""
    result = np.full(len(points), -1, dtype=np.int64)
    for i in range(len(points)):
        patch = patches[i]
        if patch < 0:
            continue
        pos = np.searchsorted(keys, patch)
        if pos >= len(keys) or keys[pos] != patch:
            raise ValueError("missing surface patch")
        best = np.inf
        for j in range(offsets[pos], offsets[pos+1]):
            node = nodes[j]
            x = points[i, 0] - vertices[node, 0]
            y = points[i, 1] - vertices[node, 1]
            z = points[i, 2] - vertices[node, 2]
            d = (x*x + y*y) + z*z
            if result[i] == -1 or d < best:
                best, result[i] = d, node
    return result


@dataclass
class SurfaceGraph:
    state_identity: int
    state_revision: int
    points: np.ndarray
    normals: np.ndarray
    cells: np.ndarray
    cell_lookup: np.ndarray
    cell_nodes: np.ndarray
    local_labels: np.ndarray
    adjacency: object
    tree: object
    node_patch_offsets: np.ndarray
    node_patch_ids: np.ndarray
    diagnostics: dict
    state: object
    source_node_ids: object = None
    _patch_csr: object = None

    def patch_csr(self):
        """Transpose the incidence list once per immutable graph snapshot."""
        if self._patch_csr is None:
            patches = self.node_patch_ids
            ids = np.repeat(np.arange(len(self.points), dtype=np.int64),
                            np.diff(self.node_patch_offsets))
            order = np.argsort(patches, kind="stable")
            p, n = patches[order], ids[order]
            if len(p):
                keep = np.r_[True, (p[1:] != p[:-1]) | (n[1:] != n[:-1])]
                p, n = p[keep], n[keep]
            keys, starts = np.unique(p, return_index=True)
            self._patch_csr = (keys, np.r_[starts, len(n)], n)
        return self._patch_csr

    def patch_node_ids(self, patch):
        keys, offsets, nodes = self.patch_csr()
        i = np.searchsorted(keys, patch)
        if i == len(keys) or keys[i] != patch:
            return nodes[:0]
        return nodes[offsets[i]:offsets[i+1]]

    @staticmethod
    def _groups(patches):
        order = np.argsort(patches, kind="stable")
        ordered = patches[order]
        breaks = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1])+1, len(order)]
        for start, stop in zip(breaks[:-1], breaks[1:]):
            if stop > start:
                yield int(ordered[start]), order[start:stop]

    def surface_node_ids(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        patches = self.locate_patches(points)
        return _nearest_in_patch(points, self.points, patches, *self.patch_csr())

    def interpolate(self, values, points):
        """Convex local interpolation of one field on the same sampled patch.

        Exact nodes, including every virtual source, retain their exact value.
        Off-node weights are inverse squared Euclidean distances to nodes in
        the already selected local patch.  This is a discrete interpolation,
        without a claim of continuous differentiability or global nearestness.
        """
        values = np.asarray(values, dtype=float).reshape(-1)
        if len(values) != len(self.points):
            raise ValueError("surface field must have one value per graph node")
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        patches = self.locate_patches(points)
        if np.any(patches < 0):
            raise RuntimeError("zero-surface query has no local sampled cell patch")
        result = np.empty(len(points), dtype=float)
        for patch, rows in self._groups(patches):
            nodes = self.patch_node_ids(patch)
            distance2 = np.sum((points[rows, None]-self.points[nodes])**2, axis=2)
            exact = distance2 == 0.
            exact_rows = np.any(exact, axis=1)
            if np.any(exact_rows):
                result[rows[exact_rows]] = values[nodes[np.argmax(exact[exact_rows], axis=1)]]
            other = ~exact_rows
            if np.any(other):
                # Normalize by the minimum first to avoid huge reciprocal
                # weights near a root, without changing convexity.
                d2 = distance2[other]
                weights = np.min(d2, axis=1)[:, None]/d2
                result[rows[other]] = (weights@values[nodes])/weights.sum(axis=1)
        return result

    def attach_sources(self, centres):
        """Augment once per macro with true zero-source virtual graph nodes."""
        centres = np.asarray(centres, dtype=float).reshape(-1, 3)
        if self.source_node_ids is not None:
            if len(centres) != len(self.source_node_ids) or not np.array_equal(self.points[self.source_node_ids], centres):
                raise RuntimeError("source graph already frozen with other source centres")
            return self.source_node_ids
        patches = self.locate_patches(centres)
        if np.any(patches < 0):
            raise RuntimeError("one or more source roots lack a sampled cell patch")
        self.patch_csr()  # freeze original incidence before appending sources
        initial = len(self.points)
        ids = np.arange(initial, initial+len(centres), dtype=np.int64)
        self.points = np.vstack((self.points, centres))
        gradients = self.state.gradient(centres)
        lengths = np.linalg.norm(gradients, axis=1)
        normals = np.divide(gradients, lengths[:, None], out=np.zeros_like(gradients), where=lengths[:, None]>0.)
        self.normals = np.vstack((self.normals, normals))
        links = []
        for patch, rows in self._groups(patches):
            original = self.patch_node_ids(patch)
            new = ids[rows]
            for local, node in enumerate(new):
                # All same-cellpatch chords, including other virtual sources,
                # are present; nearby sources do not need a detour via a corner.
                targets = np.r_[original, new[:local]]
                links.extend((node, target) for target in targets)
        raw = self.adjacency.tocoo()
        if links:
            links = np.asarray(links, dtype=np.int64)
            first = np.r_[raw.row, links[:,0], links[:,1]]
            second = np.r_[raw.col, links[:,1], links[:,0]]
        else:
            first, second = raw.row, raw.col
        self.adjacency = coo_matrix((np.ones(len(first), dtype=np.int8), (first, second)),
                                    shape=(len(self.points), len(self.points))).tocsr()
        self.adjacency.sum_duplicates()
        self.adjacency.data[:] = 1
        # Each virtual source belongs only to its selected raw-cell patch.
        self.node_patch_ids = np.r_[self.node_patch_ids, patches]
        self.node_patch_offsets = np.r_[self.node_patch_offsets,
                                        self.node_patch_offsets[-1]+np.arange(1, len(centres)+1)]
        self._patch_csr = None  # includes virtual sources on the next lookup
        self.source_node_ids = ids
        self.tree = cKDTree(self.points)
        self.diagnostics.update(virtual_source_nodes=len(centres), node_count_with_sources=len(self.points),
                                source_node_attach="true_phi_zero_in_own_sampled_cell_patch",
                                intrinsic_metric="Euclidean chord edges within raw cell patches")
        return ids

    def nearest(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        distance, ids = self.tree.query(points)
        ids = np.asarray(ids, dtype=np.int64)
        return self.points[ids], ids, np.asarray(distance)

    def check(self, state):
        if id(state) != self.state_identity or int(state.revision) != self.state_revision:
            raise RuntimeError("zero graph belongs to a different or stale raw SDF")

    def locate_patches(self, points):
        """Choose the closest local cell contour, with exact edge-node roots."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        lower, _, inside = self.state._cell_coordinates(points)
        cell_ids = self.cell_lookup[tuple(lower.T)]
        result = np.full(len(points), -1, dtype=np.int64)
        rows = np.flatnonzero(inside & (cell_ids >= 0))
        if len(rows):
            ids = self.cell_nodes[cell_ids[rows]]
            available = ids >= 0
            distances = np.sum((self.points[np.maximum(ids, 0)]-points[rows, None])**2, axis=2)
            distances[~available] = np.inf
            edge = np.argmin(distances, axis=1)
            label = self.local_labels[cell_ids[rows], edge]
            valid = label >= 0
            result[rows[valid]] = cell_ids[rows[valid]]*12+label[valid]
        # Closed-cell membership at a grid face differs from the interpolator's
        # one-sided convention.  A plane exactly on a node layer may have edge
        # roots only in the adjacent cell; examine that same closed face.
        missing = np.flatnonzero(inside & (result < 0))
        if len(missing):
            scaled = (points[missing]-self.state.min_bound)/self.state.spacing
            face = np.abs(scaled-np.rint(scaled)) <= 32*np.finfo(float).eps*np.maximum(1., np.abs(scaled))
            best = np.full(len(missing), np.inf)
            for code in range(1, 8):
                shift = -np.array([code//4, (code//2)%2, code%2])
                legal = np.all((shift == 0)|face, axis=1)
                cells = lower[missing]+shift
                legal &= np.all((cells >= 0)&(cells < np.asarray(self.cell_lookup.shape)), axis=1)
                valid_rows = np.flatnonzero(legal)
                if not len(valid_rows):
                    continue
                candidate_ids = self.cell_lookup[tuple(cells[valid_rows].T)]
                valid_rows = valid_rows[candidate_ids >= 0]
                candidate_ids = candidate_ids[candidate_ids >= 0]
                if not len(valid_rows):
                    continue
                ids = self.cell_nodes[candidate_ids]
                distances = np.sum((self.points[np.maximum(ids, 0)]-points[missing[valid_rows], None])**2, axis=2)
                distances[ids < 0] = np.inf
                edge = np.argmin(distances, axis=1)
                distance = distances[np.arange(len(edge)), edge]
                better = distance < best[valid_rows]
                chosen = valid_rows[better]
                result[missing[chosen]] = candidate_ids[better]*12+self.local_labels[candidate_ids[better], edge[better]]
                best[chosen] = distance[better]
        # An exactly-zero grid vertex may be stored in an adjacent all-positive
        # cell with no crossing edges.  Use its nearest exact-zero graph node.
        missing = np.flatnonzero(inside & (result < 0))
        if len(missing):
            _, node_ids, distances = self.nearest(points[missing])
            tolerance = 32*np.finfo(float).eps*max(1., float(np.max(np.abs(points))))
            exact = distances <= tolerance
            for row, node in zip(missing[exact], node_ids[exact]):
                start = self.node_patch_offsets[node]
                if self.node_patch_offsets[node+1] > start:
                    result[row] = self.node_patch_ids[start]
        return result

    def source_patch(self, centre, normal, tangents, radii, source_node=None, *, walk=None, gather=None, anchors=None):
        """Sample local same-sheet support without shrinking any kernel."""
        patch = (anchors[id(centre)] if anchors is not None and id(centre) in anchors else
                 int(self.locate_patches(np.asarray(centre).reshape(1, 3))[0]))
        if patch < 0:
            raise RuntimeError("source root has no sampled raw-grid zero patch")
        if source_node is None:
            raise RuntimeError("source centre must be attached as an exact-zero virtual graph node")
        # A local cell's representation may lie beyond the continuous support;
        # a one-cell halo retains the partial cell. Actual q_eff is evaluated
        # without this representation halo at every queried surface point.
        padding = float(np.linalg.norm(self.state.spacing))
        physical_radius = 3.*float(np.max(radii))
        nodes, distances = (walk or _support_walk)(self.points, self.adjacency.indptr, self.adjacency.indices,
                                        int(source_node), physical_radius+padding)
        offsets = self.node_patch_offsets[nodes]
        lengths = self.node_patch_offsets[nodes+1]-offsets
        ids = (gather(self.node_patch_ids, offsets, lengths) if gather else
               np.concatenate([self.node_patch_ids[a:a+b] for a, b in zip(offsets, lengths)]))
        # Each node can touch several cell patches.  They share the exact same
        # surface point, so traversing the node retains all adjacent patches.
        patches = np.unique(np.r_[patch, ids])
        cell_ids = np.unique(patches//12)
        samples = self.points[nodes]
        uv = (samples-centre)@tangents
        q_tangent = np.sqrt(np.sum((uv/radii)**2, axis=1))
        # On an exactly sampled planar patch use its Euclidean intrinsic
        # distance; graph routing on a Cartesian lattice otherwise adds a
        # spurious planar direction bias. This shortcut never changes which
        # disconnected cell patch can be reached.
        offset = samples-centre
        height = offset@normal
        scale = max(1., float(np.max(np.abs(samples))))
        planar = bool(np.all(np.abs(height) <= 128*np.finfo(float).eps*scale))
        effective_distances = np.linalg.norm(offset, axis=1) if planar else distances
        q_effective = np.maximum(q_tangent, effective_distances/float(np.max(radii)))
        actual = q_effective < 3.
        surface_samples = np.vstack((centre, samples[actual]))
        normal_alignment = self.normals[nodes]@normal
        return dict(valid=True, type="raw_zero_edge_graph", zero_cells=self.cells[cell_ids].tolist(),
                    patch_ids=patches.tolist(), root_node_ids=nodes.tolist(),
                    root_node_distances=distances.tolist(), source_node_id=int(source_node),
                    surface_samples=surface_samples.tolist(), source_patch_id=patch,
                    normal_height=float(np.max(np.abs(height))) if len(height) else 0.,
                    z_lower=float(np.min(height)) if len(height) else 0.,
                    z_upper=float(np.max(height)) if len(height) else 0.,
                    continuous_certificate=False, local_component_sampling=True,
                    source_facing_sign_gate=False, normal_diagnostic_min=float(np.min(normal_alignment)),
                    normal_diagnostic_nonpositive_nodes=int(np.count_nonzero(normal_alignment<=0.)),
                    grid_cell_padding_length=padding, physical_graph_support_radius=physical_radius,
                    sampled_planar_shortcut=planar,
                    metric="max(tangent_q, sampled_intrinsic_distance/r_max)",support_scale=1.,
                    authority="current_raw_grid_edge_zeros_and_bilinear_face_topology")


def build_surface_graph(state):
    phi = state.phi
    shape = np.asarray(state.shape)
    negative = phi < 0.
    edge_lookup = np.full((3,)+state.shape, -1, dtype=np.int32)
    all_points = []
    node_offset = 0
    for axis in range(3):
        left = [slice(None)]*3
        right = [slice(None)]*3
        left[axis] = slice(0, -1)
        right[axis] = slice(1, None)
        crossing = negative[tuple(left)] != negative[tuple(right)]
        indices = np.column_stack(np.nonzero(crossing))
        ids = np.arange(node_offset, node_offset+len(indices), dtype=np.int32)
        edge_lookup[(axis,)+tuple(indices.T)] = ids
        upper = indices.copy()
        upper[:, axis] += 1
        a = phi[tuple(indices.T)].astype(float)
        b = phi[tuple(upper.T)].astype(float)
        points = state.min_bound+indices*state.spacing
        points[:, axis] += (a/(a-b))*state.spacing[axis]
        # The analytically in-domain grid endpoint can round one ulp beyond
        # max_bound when reconstructed as minimum + index*spacing.
        points = np.clip(points, state.min_bound, state.max_bound)
        all_points.append(points)
        node_offset += len(indices)
    if node_offset == 0:
        raise RuntimeError("current raw SDF contains no sampled zero-crossing edges")
    points = np.concatenate(all_points)
    cell_shape = tuple(shape-1)
    any_negative = np.zeros(cell_shape, dtype=bool)
    any_positive = np.zeros(cell_shape, dtype=bool)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                view = negative[x:x+cell_shape[0], y:y+cell_shape[1], z:z+cell_shape[2]]
                any_negative |= view
                any_positive |= ~view
    cells = np.column_stack(np.nonzero(any_negative & any_positive))
    cell_lookup = np.full(cell_shape, -1, dtype=np.int32)
    cell_lookup[tuple(cells.T)] = np.arange(len(cells), dtype=np.int32)
    cell_nodes = np.full((len(cells), 12), -1, dtype=np.int32)
    raw = np.empty((len(cells), 8), dtype=float)
    for corner in range(8):
        shift = np.array([corner//4, (corner//2)%2, corner%2])
        raw[:, corner] = phi[tuple((cells+shift).T)]
    for edge, (a, b) in enumerate(_EDGE_CORNERS):
        shift = np.array([a//4, (a//2)%2, a%2])
        axis = int(np.flatnonzero(np.array([b//4, (b//2)%2, b%2])-shift)[0])
        cell_nodes[:, edge] = edge_lookup[(axis,)+tuple((cells+shift).T)]
    labels, links, ambiguous, singular = _cell_components(raw, cell_nodes)
    del edge_lookup
    # Different incident grid edges may have a root at one identical vertex.
    # Join those nodes at that exact point; do not merge approximately close
    # roots on separate sheets.
    _, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    repeated = np.flatnonzero(counts > 1)
    duplicates = []
    if len(repeated):
        order = np.argsort(inverse, kind="stable")
        cumulative = np.r_[0, np.cumsum(counts)]
        for group in repeated:
            members = order[cumulative[group]:cumulative[group+1]]
            duplicates.extend((members[0], member) for member in members[1:])
    if duplicates:
        links = np.vstack((links, np.asarray(duplicates, dtype=np.int64)))
    adjacency = coo_matrix((np.ones(2*len(links), dtype=np.int8),
                          (np.r_[links[:,0], links[:,1]], np.r_[links[:,1], links[:,0]])),
                         shape=(len(points), len(points))).tocsr()
    adjacency.sum_duplicates()
    adjacency.data[:] = 1
    available = cell_nodes >= 0
    node_ids = cell_nodes[available]
    patch_ids = (np.arange(len(cells))[:, None]*12+labels)[available]
    order = np.argsort(node_ids, kind="stable")
    node_patch_ids = patch_ids[order]
    node_patch_offsets = np.r_[0, np.cumsum(np.bincount(node_ids, minlength=len(points)))]
    gradients = state.gradient(points)
    lengths = np.linalg.norm(gradients, axis=1)
    normals = np.zeros_like(gradients)
    regular = np.isfinite(lengths) & (lengths > 0.)
    normals[regular] = gradients[regular]/lengths[regular, None]
    return SurfaceGraph(id(state), int(state.revision), points, normals, cells, cell_lookup,
                        cell_nodes, labels, adjacency, cKDTree(points), node_patch_offsets,
                        node_patch_ids, dict(node_count=len(points), cell_count=len(cells),
                        face_ambiguity_occurrences=int(ambiguous), singular_face_occurrences=int(singular),
                        singular_gradient_nodes=int(np.count_nonzero(~regular)),
                        continuous_topology_proof=False), state)


def get_surface_graph(state):
    cached = getattr(state, "_surface_graph", None)
    if cached is None or cached.state_revision != int(state.revision):
        cached = build_surface_graph(state)
        state._surface_graph = cached
    cached.check(state)
    return cached
