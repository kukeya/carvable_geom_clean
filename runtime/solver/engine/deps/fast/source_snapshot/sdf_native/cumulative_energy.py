"""Cumulative-region geometric energy after the unchanged growth operator.

This is an isolated experimental operator.  It does not change collision,
sampling, kernel construction, or the final Lewiner mesh exporter.  Lorensen
Marching Cubes supplies an edge-only *energy quadrature*.  Its edge vertices
are reconstructed in float64 from the actual nodal field, and differentiation
passes through those roots, triangle areas, vertex normals, the initial-field
weights, and normal Dirichlet energy.  Finite candidates are re-extracted.

The original and this round's grown material are obstacles: output <= input
at every node.  This only fills valleys; it cannot trim existing bump tops.
The proximal residual is phi_growth(x)/|grad phi_growth(x)|, a normalized
implicit residual, NOT an exact Euclidean closest-surface distance.  The
initial field used for weights is an approximate signed-distance reference.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
import numpy as np


@dataclass
class EnergyConfig:
    max_iterations: int = 4
    relative_tolerance: float = 1e-5
    max_backtracks: int = 12
    armijo: float = 1e-4
    device: str = "cuda:0"


def _edge_quadrature(phi, minimum, spacing):
    """Installed Lorensen table with exact integer grid-edge identities.

    skimage's public MC returns float32 coordinates.  Near a grid node,
    distinct edge roots can round to the same coordinate and its optional
    degeneracy cleanup merges them.  We therefore reuse its CASESCLASSIC
    and edge-offset tables directly, preserving exact endpoint indices.
    This quadrature never replaces the framework's final Lewiner export.
    """
    from skimage.measure import _marching_cubes_lewiner as mc
    from skimage.measure import _marching_cubes_lewiner_luts as lut
    import base64
    shape, encoded = lut.CASESCLASSIC
    table = np.frombuffer(base64.decodebytes(encoded.encode("ascii")), dtype=np.int8).reshape(shape)
    # Table coordinates x/y/z correspond to ndarray's third/second/first
    # axes; the public skimage routine flips its raw coordinates likewise.
    corners = np.asarray([[0,0,0], [0,0,1], [0,1,1], [0,1,0],
                          [1,0,0], [1,0,1], [1,1,1], [1,1,0]], dtype=np.int64)
    cases = np.zeros(tuple(np.asarray(phi.shape)-1), dtype=np.uint8)
    for bit, corner in enumerate(corners):
        view = tuple(slice(int(c), int(c)+int(n)-1) for c,n in zip(corner, phi.shape))
        cases |= (phi[view] > 0).astype(np.uint8) << bit
    cells = np.argwhere((cases != 0) & (cases != 255))
    if not len(cells):
        raise RuntimeError("ENERGY_QUADRATURE: field has no zero-crossing cells")
    face_edges = table[cases[tuple(cells.T)], :15].reshape(-1, 5, 3)
    valid = face_edges[:, :, 0] >= 0
    cell_row, triangle_slot = np.nonzero(valid)
    face_edges = face_edges[cell_row, triangle_slot]
    offsets = np.stack([mc.EDGETORELATIVEPOSZ,
                        mc.EDGETORELATIVEPOSY,
                        mc.EDGETORELATIVEPOSX], axis=2).astype(np.int64)
    endpoints = cells[cell_row, None, None, :]+offsets[face_edges]
    endpoint_low = endpoints.min(axis=2)
    endpoint_high = endpoints.max(axis=2)
    axes = np.argmax(endpoint_high-endpoint_low, axis=2)
    low_ids = np.ravel_multi_index(endpoint_low.reshape(-1, 3).T, phi.shape).reshape(-1, 3)
    edge_keys = low_ids*3+axes
    unique_edges, faces = np.unique(edge_keys, return_inverse=True)
    faces = faces.reshape(-1, 3)
    axes = unique_edges % 3
    low = np.stack(np.unravel_index(unique_edges//3, phi.shape), axis=1)
    high = low.copy(); high[np.arange(len(high)), axes] += 1
    aa = phi[tuple(low.T)].astype(np.float64)
    bb = phi[tuple(high.T)].astype(np.float64)
    if np.any(aa == bb) or np.any(aa*bb > 0):
        raise RuntimeError("ENERGY_QUADRATURE: table referenced a noncrossing grid edge")
    position_a = minimum+low*spacing
    edge = (high-low)*spacing
    exact_positions = position_a+(aa/(aa-bb))[:, None]*edge
    triangle_positions = exact_positions[faces]
    cross = np.cross(triangle_positions[:, 1]-triangle_positions[:, 0],
                     triangle_positions[:, 2]-triangle_positions[:, 0])
    positive_area = np.any(cross != 0., axis=1)
    raw_vertex_count, raw_face_count = len(low), len(faces)
    zero_faces = int(np.count_nonzero(~positive_area))
    faces = faces[positive_area]
    if not len(faces):
        raise RuntimeError("ENERGY_QUADRATURE: no positive-area triangles remain")
    used, face_inverse = np.unique(faces, return_inverse=True)
    faces = face_inverse.reshape(-1, 3)
    low = low[used]; high = high[used]
    endpoint_ids = np.stack([np.ravel_multi_index(low.T, phi.shape),
                            np.ravel_multi_index(high.T, phi.shape)], axis=1)
    node_ids, inverse = np.unique(endpoint_ids, return_inverse=True)
    return {"node_ids": node_ids, "endpoints": inverse.reshape(-1, 2),
            "a": minimum+low*spacing, "edge": (high-low)*spacing,
            "faces": faces.astype(np.int64),
            "diagnostics": {"raw_lorensen_vertices": raw_vertex_count,
                "raw_lorensen_faces": raw_face_count,
                "crossing_cells": len(cells),
                "edge_identity": "exact canonical integer grid endpoints from installed skimage CASESCLASSIC lookup",
                "float_coordinate_edge_inference": False,
                "removed_exact_zero_area_faces": zero_faces,
                "removed_unreferenced_vertices": raw_vertex_count-len(used),
                "positive_area_threshold": 0., "float32_vertex_merging_disabled": True}}


def _roots_numpy(phi, q):
    values = phi.reshape(-1)[q["node_ids"]].astype(np.float64)
    aa = values[q["endpoints"][:, 0]]; bb = values[q["endpoints"][:, 1]]
    if np.any(aa == bb):
        raise RuntimeError("ENERGY_QUADRATURE: singular edge root")
    return q["a"]+(aa/(aa-bb))[:, None]*q["edge"]


def _sample(field, points, minimum, spacing):
    """Trilinear value and the same interpolant's gradient, differentiable x."""
    import torch
    shape = field.shape
    scaled = (points-minimum)/spacing
    index = torch.floor(scaled).long()
    index = torch.minimum(torch.maximum(index, torch.zeros_like(index)),
                          torch.tensor(shape, device=index.device)-2)
    frac = scaled-index.to(points.dtype)
    if bool(torch.any((scaled < -1e-8) | (scaled > torch.tensor(shape, device=index.device)-1+1e-8))):
        raise RuntimeError("ENERGY_DOMAIN: quadrature vertex left the original grid")
    value = torch.zeros(len(points), device=points.device, dtype=points.dtype)
    grad = torch.zeros_like(points)
    for c0 in (0, 1):
        for c1 in (0, 1):
            for c2 in (0, 1):
                corner = (c0, c1, c2)
                raw = field[index[:, 0]+c0, index[:, 1]+c1, index[:, 2]+c2]
                ws = [frac[:, ax] if corner[ax] else 1-frac[:, ax] for ax in range(3)]
                value = value+raw*ws[0]*ws[1]*ws[2]
                terms = []
                for ax in range(3):
                    other = [b for b in range(3) if b != ax]
                    terms.append(raw*(1 if corner[ax] else -1)*ws[other[0]]*ws[other[1]]/spacing[ax])
                grad = grad+torch.stack(terms, dim=1)
    return value, grad


class _Evaluator:
    def __init__(self, growth, initial, minimum, spacing, ell, device):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.growth = growth
        self.initial = initial
        self.minimum_np = minimum
        self.spacing_np = spacing
        self.minimum = torch.tensor(minimum, dtype=self.dtype, device=self.device)
        self.spacing = torch.tensor(spacing, dtype=self.dtype, device=self.device)
        self.phi_growth = torch.as_tensor(np.ascontiguousarray(growth), dtype=self.dtype, device=self.device)
        self.phi_initial = torch.as_tensor(np.ascontiguousarray(initial), dtype=self.dtype, device=self.device)
        self.ell = float(ell)
        self.operation_timings = {name: {"seconds": 0., "calls": 0} for name in
            ("energy_mc_quadrature", "energy_geometry_forward", "energy_autograd", "energy_fem_preconditioner")}
        # Exact trilinear cancellation tolerance; not an h-sized edit region.
        self.anchor_tolerance = 128*np.finfo(np.float64).eps*max(1., float(np.abs(initial).max()))

    def evaluate(self, phi, q=None, gradient=False):
        torch = self.torch
        extraction_started = time.perf_counter()
        if q is None:
            q = _edge_quadrature(phi, self.minimum_np, self.spacing_np)
            record = self.operation_timings["energy_mc_quadrature"]
            record["seconds"] += time.perf_counter()-extraction_started; record["calls"] += 1
        forward_started = time.perf_counter()
        values = torch.tensor(phi.reshape(-1)[q["node_ids"]], dtype=self.dtype,
                              device=self.device, requires_grad=gradient)
        endpoints = torch.as_tensor(q["endpoints"], device=self.device)
        pa = torch.as_tensor(q["a"], dtype=self.dtype, device=self.device)
        edge = torch.as_tensor(q["edge"], dtype=self.dtype, device=self.device)
        faces = torch.as_tensor(q["faces"], device=self.device)
        aa, bb = values[endpoints[:, 0]], values[endpoints[:, 1]]
        positions = pa+(aa/(aa-bb))[:, None]*edge
        triangles = positions[faces]
        cross = torch.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0], dim=1)
        twice_area = torch.linalg.norm(cross, dim=1)
        if bool(torch.any(twice_area <= 0)):
            raise RuntimeError("ENERGY_QUADRATURE: exactly degenerate reconstructed triangle")
        area = .5*twice_area
        normal_sum = torch.zeros_like(positions)
        for corner in range(3):
            normal_sum = normal_sum.index_add(0, faces[:, corner], cross)
        normal_length = torch.linalg.norm(normal_sum, dim=1)
        if bool(torch.any(normal_length == 0)):
            raise RuntimeError("ENERGY_NORMAL: cancellation at a quadrature vertex")
        vertex_normal = normal_sum/normal_length[:, None]
        face_normal = cross/twice_area[:, None]
        basis = torch.stack([
            torch.cross(face_normal, triangles[:, 2]-triangles[:, 1], dim=1)/twice_area[:, None],
            torch.cross(face_normal, triangles[:, 0]-triangles[:, 2], dim=1)/twice_area[:, None],
            torch.cross(face_normal, triangles[:, 1]-triangles[:, 0], dim=1)/twice_area[:, None]], dim=1)
        normal_gradient = torch.einsum("fki,fkj->fij", vertex_normal[faces], basis)
        bend_density = torch.sum(normal_gradient**2, dim=(1, 2))
        d0, _ = _sample(self.phi_initial, positions, self.minimum, self.spacing)
        w = -torch.expm1(-(torch.clamp(d0, min=0)/self.ell)**2)
        rg, gg = _sample(self.phi_growth, positions, self.minimum, self.spacing)
        gn = torch.linalg.norm(gg, dim=1)
        if bool(torch.any(gn <= np.finfo(np.float64).tiny)):
            raise RuntimeError("ENERGY_PROXIMAL: growth-field gradient vanishes at energy surface")
        residual = rg/gn
        proximal = .5*torch.sum(area*torch.mean(residual[faces]**2, dim=1))
        # Integral of d*(1-w(d)) from zero to d.  This is monotone in d;
        # d^2*(1-w(d))/2 would decrease once d>ell and reward moving away.
        preservation = .5*self.ell**2*torch.sum(area*torch.mean(w[faces], dim=1))
        bending = .5*torch.sum(area*torch.mean(w[faces], dim=1)*bend_density)
        total = proximal+preservation+self.ell**4*bending
        if not bool(torch.isfinite(total)):
            raise RuntimeError("ENERGY_NONFINITE: geometric energy is not finite")
        snapshot = {
            "total": float(total.detach().cpu()), "proximal": float(proximal.detach().cpu()),
            "initial_fidelity": float(preservation.detach().cpu()),
            "normal_dirichlet": float(bending.detach().cpu()),
            "weighted_bending": float((self.ell**4*bending).detach().cpu()),
            "quadrature_vertices": len(positions), "quadrature_faces": len(faces),
            "surface_area": float(area.sum().detach().cpu()),
            "weighted_surface_area": float((area*torch.mean(w[faces], dim=1)).sum().detach().cpu()),
            "proximal_max_abs": float(residual.abs().max().detach().cpu())}
        snapshot["quadrature_handling"] = q.get("diagnostics", {})
        d0_np = d0.detach().cpu().numpy()
        anchor_vertices = np.abs(d0_np) <= self.anchor_tolerance
        data = {"q": q, "d0": d0_np, "weights": w.detach().cpu().numpy(),
                "anchor_vertices": anchor_vertices, "positions": positions.detach().cpu().numpy()}
        record = self.operation_timings["energy_geometry_forward"]
        record["seconds"] += time.perf_counter()-forward_started; record["calls"] += 1
        if gradient:
            backward_started = time.perf_counter()
            total.backward()
            grad = values.grad.detach().cpu().numpy()
            if not np.all(np.isfinite(grad)):
                raise RuntimeError("ENERGY_NONFINITE: autograd derivative is not finite")
            record = self.operation_timings["energy_autograd"]
            record["seconds"] += time.perf_counter()-backward_started; record["calls"] += 1
            preconditioner_started = time.perf_counter()
            # Geometry-dependent diagonal preconditioner.  A pure endpoint
            # J^2 diagonal is singular when a root is almost at the opposite
            # endpoint: gradient/J^2 can propose arbitrarily large raw writes.
            # Use a symmetric incident-edge root metric, and the actual FEM
            # triangle stiffness K (including sliver altitude), not h^-4.
            # This changes the numerical metric only, not the objective.
            vertex_mass = torch.zeros(len(positions), dtype=self.dtype, device=self.device)
            for corner in range(3):
                vertex_mass.index_add_(0, faces[:, corner], area.detach()/3)
            edge_square = torch.sum(edge**2, dim=1)
            denom4 = (aa.detach()-bb.detach())**4
            from scipy.sparse import coo_matrix
            basis_np = basis.detach().cpu().numpy()
            area_np = area.detach().cpu().numpy()
            mass_np = vertex_mass.detach().cpu().numpy()
            face_np = q["faces"]
            local_stiffness = area_np[:, None, None]*np.einsum("fki,fji->fkj", basis_np, basis_np)
            rows = np.repeat(face_np, 3, axis=1).reshape(-1)
            columns = np.tile(face_np, (1, 3)).reshape(-1)
            stiffness = coo_matrix((local_stiffness.reshape(-1), (rows, columns)),
                                   shape=(len(positions), len(positions))).tocsr()
            weight_np = w.detach().cpu().numpy()
            position_diagonal = mass_np+self.ell**4*np.asarray(stiffness.power(2).T.dot(weight_np/mass_np)).reshape(-1)
            position_diagonal = torch.as_tensor(position_diagonal, dtype=self.dtype, device=self.device)
            symmetric_root_metric = .5*(aa.detach()**2+bb.detach()**2)*edge_square/denom4
            diagonal = torch.zeros(len(values), dtype=self.dtype, device=self.device)
            for side in range(2):
                diagonal.index_add_(0, endpoints[:, side], position_diagonal*symmetric_root_metric)
            data["gradient"] = grad
            data["diagonal"] = diagonal.detach().cpu().numpy()
            record = self.operation_timings["energy_fem_preconditioner"]
            record["seconds"] += time.perf_counter()-preconditioner_started; record["calls"] += 1
        return snapshot, data


def regularize(phi_growth, phi_initial, spacing, *, min_bound, ell=.015,
               config=None, progress=None):
    """Return (field, JSON diagnostics, NumPy auxiliary arrays).

    Projected energy descent may undo an *inner trial* correction but never
    removes this round's already grown material.  Armijo observes only this
    energy; no collision or unreachable-count acceptance gate is introduced.
    """
    started = time.perf_counter()
    cfg = config if isinstance(config, EnergyConfig) else EnergyConfig(**(config or {}))
    growth = np.asarray(phi_growth)
    initial = np.asarray(phi_initial)
    spacing = np.asarray(spacing, dtype=np.float64).reshape(3)
    minimum = np.asarray(min_bound, dtype=np.float64).reshape(3)
    if growth.ndim != 3 or initial.shape != growth.shape or not np.issubdtype(growth.dtype, np.floating):
        raise ValueError("matching floating three-dimensional fields required")
    if not np.all(np.isfinite(growth)) or not np.all(np.isfinite(initial)) or np.any(spacing <= 0) or ell <= 0:
        raise ValueError("finite fields and positive spacing/ell required")
    if cfg.max_iterations < 0 or cfg.max_backtracks < 1 or not 0 < cfg.armijo < 1 or cfg.relative_tolerance < 0:
        raise ValueError("invalid numerical energy solver configuration")
    if np.any(growth[initial <= 0] > 0):
        raise ValueError("growth input already removes an original-material grid node")
    evaluator = _Evaluator(growth, initial, minimum, spacing, ell, cfg.device)
    current = growth.copy()
    before, data = evaluator.evaluate(current, gradient=True)
    before_positions = data["positions"].copy()
    before_weights = data["weights"].copy()
    before_anchors = data["anchor_vertices"].copy()
    before_q = data["q"]
    original_anchor_points = data["positions"][data["anchor_vertices"]].copy()
    initial_anchor_ids = np.unique(data["q"]["node_ids"][data["q"]["endpoints"][data["anchor_vertices"]].ravel()])
    permanently_locked = np.zeros(growth.size, dtype=bool)
    permanently_locked[initial_anchor_ids] = True
    permanently_locked |= initial.reshape(-1) <= 0
    # Domain boundary is a numerical Dirichlet boundary.
    lock3 = permanently_locked.reshape(growth.shape)
    for axis in range(3):
        sl = [slice(None)]*3; sl[axis] = 0; lock3[tuple(sl)] = True
        sl[axis] = -1; lock3[tuple(sl)] = True
    trace = []
    accepted = 0
    status = "ITERATION_LIMIT" if cfg.max_iterations else "DISABLED"
    current_energy = before
    all_touched = np.zeros(growth.size, dtype=bool)
    for iteration in range(cfg.max_iterations):
        if iteration:
            current_energy, data = evaluator.evaluate(current, gradient=True)
        ids = data["q"]["node_ids"]
        anchor_ids = ids[data["q"]["endpoints"][data["anchor_vertices"]].ravel()]
        permanently_locked[anchor_ids] = True
        movable_vertex = data["d0"] > evaluator.anchor_tolerance
        movable = np.zeros(len(ids), dtype=bool)
        movable[data["q"]["endpoints"][movable_vertex].ravel()] = True
        movable &= ~permanently_locked[ids]
        diagonal = data["diagonal"]
        movable &= diagonal > 0
        direction = np.zeros(len(ids), dtype=np.float64)
        direction[movable] = -data["gradient"][movable]/diagonal[movable]
        old_values = current.reshape(-1)[ids].astype(np.float64)
        upper = growth.reshape(-1)[ids].astype(np.float64)
        full_delta = np.minimum(old_values+direction, upper)-old_values
        record = {"iteration": iteration+1, "before": current_energy,
                  "movable_nodes": int(movable.sum()), "backtracks": []}
        if not np.any(full_delta != 0):
            status = "PROJECTED_STATIONARY"; record["accepted"] = False
            record["reason"] = status; trace.append(record); break
        success = False
        for backtrack in range(cfg.max_backtracks):
            step = 2.**(-backtrack)
            next_values = np.minimum(old_values+step*direction, upper).astype(growth.dtype)
            next_values[~movable] = current.reshape(-1)[ids[~movable]]
            delta = next_values.astype(np.float64)-old_values
            slope = float(np.dot(data["gradient"], delta))
            if not np.any(delta):
                record["backtracks"].append({"step": step, "reason": "FLOAT_DTYPE_STAGNATION"})
                continue
            if slope >= 0:
                record["backtracks"].append({"step": step, "reason": "NOT_DESCENT_AFTER_PROJECTION"})
                continue
            candidate = current.copy(); candidate.reshape(-1)[ids] = next_values
            try:
                candidate_energy, _ = evaluator.evaluate(candidate, gradient=False)
            except RuntimeError as error:
                record["backtracks"].append({"step": step, "reason": "NUMERICAL_CANDIDATE_FAILURE", "error": str(error)})
                if progress is not None:
                    progress({"phase": "energy_line_search", "iteration": iteration+1,
                              "backtrack": backtrack, "accepted": False, "error": str(error)})
                continue
            limit = current_energy["total"]+cfg.armijo*slope
            ok = candidate_energy["total"] <= limit
            record["backtracks"].append({"step": step, "energy": candidate_energy,
                                          "armijo_limit": limit, "accepted": bool(ok)})
            if progress is not None:
                progress({"phase": "energy_line_search", "iteration": iteration+1,
                          "backtrack": backtrack, "accepted": bool(ok),
                          "energy": candidate_energy["total"]})
            if ok:
                current = candidate; accepted += 1; success = True
                all_touched[ids[delta != 0]] = True
                record.update(accepted=True, after=candidate_energy,
                              max_abs_phi_change=float(np.abs(delta).max()),
                              changed_nodes=int(np.count_nonzero(delta)))
                relative_drop = (current_energy["total"]-candidate_energy["total"])/max(current_energy["total"], np.finfo(float).tiny)
                record["relative_energy_drop"] = relative_drop
                current_energy = candidate_energy
                if relative_drop <= cfg.relative_tolerance:
                    status = "RELATIVE_ENERGY_TOLERANCE"
                break
        if not success:
            record.update(accepted=False, reason="ENERGY_LINE_SEARCH_EXHAUSTED")
            status = "ENERGY_LINE_SEARCH_EXHAUSTED"
        trace.append(record)
        if progress is not None:
            progress({"phase": "energy_iteration_complete", "iteration": iteration+1,
                      "accepted": success, "energy": current_energy["total"]})
        if not success or status == "RELATIVE_ENERGY_TOLERANCE":
            break
    after, final_data = evaluator.evaluate(current, gradient=False)
    changed_ids = np.flatnonzero(current.reshape(-1) != growth.reshape(-1))
    if np.any(current > growth) or np.any(current.reshape(-1)[initial_anchor_ids] != growth.reshape(-1)[initial_anchor_ids]):
        raise AssertionError("energy operator violated addition-only or original-anchor obstacle")
    if np.any(current[initial <= 0] != growth[initial <= 0]):
        raise AssertionError("energy operator changed an original-material grid node")
    if after["total"] > before["total"]+64*np.finfo(float).eps*max(before["total"], np.finfo(float).tiny):
        raise AssertionError("committed geometric energy exceeds initial energy")
    original_material_nodes = int(np.count_nonzero(initial <= 0))
    anchored_after = _roots_numpy(current, before_q)[before_anchors]
    anchor_max_motion = float(np.max(np.linalg.norm(anchored_after-original_anchor_points, axis=1))) if len(anchored_after) else 0.
    if anchor_max_motion != 0.:
        raise AssertionError("an original unchanged zero-edge anchor moved")
    diagnostic = {
        "method": "cumulative-region triangle-normal Dirichlet proximal energy",
        "status": status, "configuration": asdict(cfg), "ell": float(ell),
        "bending_coefficient": float(ell**4), "accepted_inner_iterations": accepted,
        "before": before, "after": after, "trace": trace,
        "energy_quadrature": "Lorensen edge-only MC; float64 actual edge roots; per-face gradients of interpolated area-weighted unit vertex normals",
        "quadrature_degeneracy": "use installed Lorensen CASESCLASSIC table and exact canonical grid endpoint indices without float-coordinate inference; remove only exactly zero-area faces and subsequently unreferenced vertices after float64 root reconstruction",
        "final_extraction_unchanged": "original Lewiner exporter is external to this operator",
        "all_area_and_weight_derivatives_included": True,
        "preconditioner": "actual face FEM stiffness: M+ell^4 diag(K^T diag(w/M) K), lifted by symmetric incident-edge root sensitivity; no inverse near-zero single-endpoint sensitivity, no physical displacement cap",
        "finite_candidates_reextracted": True, "signed_distance_rebuild": False,
        "phi_blur": False, "collision_acceptance_gate": False,
        "addition_only_relative_to_growth": True, "can_trim_old_bumps": False,
        "initial_reference": "fixed initial approximate signed-distance field sampled at actual current zero roots; not phi_initial-phi_current",
        "weight_formula": "1-exp(-(max(phi_initial(x),0)/ell)^2)",
        "proximal_metric": "normalized implicit growth residual phi_growth(x)/norm(grad phi_growth(x)); distance-like proxy",
        "initial_fidelity": "surface integral of Psi(d0)=ell^2/2*(1-exp(-(max(d0,0)/ell)^2)); monotone saturated penalty, derivative d0*exp(-(d0/ell)^2) for d0>0",
        "anchor_tolerance": evaluator.anchor_tolerance,
        "anchor_tolerance_origin": "128 float64 eps times max(1,max(abs(phi_initial))); interpolation arithmetic tolerance, not voxel width",
        "original_anchor_vertices": len(original_anchor_points), "original_anchor_endpoint_nodes": len(initial_anchor_ids),
        "cumulative_modified_vertices_before": int(np.count_nonzero(~before_anchors)),
        "cumulative_modified_vertices_after": int(np.count_nonzero(final_data["d0"] > evaluator.anchor_tolerance)),
        "original_anchor_max_motion": anchor_max_motion, "original_anchor_motion_scope": "original zero-edge roots independently reconstructed before/after; both endpoints unchanged",
        "original_material_nodes_locked": original_material_nodes,
        "actual_changed_nodes": len(changed_ids),
        "total_energy_strictly_decreased": bool(after["total"] < before["total"]),
        "normal_dirichlet_strictly_decreased": bool(after["normal_dirichlet"] < before["normal_dirichlet"]),
        "max_phi_decrease": float(np.max(growth.astype(np.float64)-current.astype(np.float64))),
        "new_negative_node_volume": float(np.count_nonzero((growth > 0) & (current <= 0))*np.prod(spacing)),
        "field_changed": bool(len(changed_ids)), "seconds": time.perf_counter()-started,
        "operation_timings": evaluator.operation_timings,
        "operation_complexity": {
            "energy_mc_quadrature": "O(G+F log F+V log V): installed CASESCLASSIC on crossing cells, exact global edge sorting and endpoint indexing; G=grid nodes, V=energy vertices, F=energy triangles",
            "energy_geometry_forward": "O(V+F) values, same-field gradients, areas, normals and normal Dirichlet quadrature; O(G) reference storage",
            "energy_autograd": "O(V+F) reverse graph differentiation and gradient storage",
            "energy_fem_preconditioner": "O(F log F) worst-case sparse duplicate assembly plus O(F+V) mass/stiffness diagonal and edge lift; no dense Hessian",
            "projected_line_search": "Each trial copies O(G) grid state and recomputes O(G+V log V+F) energy; trial cap is reported numerical configuration"},
        "claim_boundary": "Only the recorded discrete energy and actual state changes are asserted. No continuous C1/C2, exact Euclidean distance, or improved tool accessibility claim."}
    aux = {"anchor_points": original_anchor_points,
           "anchor_endpoint_indices": initial_anchor_ids.astype(np.uint32),
           "modified_surface_points_before": before_positions[(before_weights > 0) & ~before_anchors],
           "vertices_before": before_positions, "weights_before": before_weights,
           "anchors_before": before_anchors,
           "vertices": final_data["positions"], "weights": final_data["weights"],
           "anchors": final_data["anchor_vertices"],
           "surface_points_after": final_data["positions"],
           "cumulative_weights_after": final_data["weights"],
           "changed_indices": changed_ids.astype(np.uint32),
           "changed_values": current.reshape(-1)[changed_ids],
           "shape": np.asarray(growth.shape, dtype=np.int64)}
    return current, diagnostic, aux
