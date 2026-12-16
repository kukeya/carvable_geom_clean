"""Deterministic positions on fVDB's unique edges for unit-grid, zero-level closing."""


def edge_vertices(coords, field, edges):
    """Match sdfInterp's endpoint snapping. fVDB orders each pair by descending ID."""
    import torch
    if field.ndim == 2 and field.shape[1] == 1:
        field = field[:, 0]
    if field.ndim != 1 or len(field) != len(coords) or edges.ndim != 2 or edges.shape[1] != 3:
        raise ValueError('expected a single scalar field and [batch, voxel_a, voxel_b] edge keys')
    i, j = edges[:, 1], edges[:, 2]
    a, b = coords[i].double(), coords[j].double()
    v, w = field[i], field[j]
    # Retain the three original float32 predicates and their priority. Avoid a
    # zero denominator even on an endpoint snap. One independent write per row.
    near = 1.e-5
    same = (v - w).abs() < near
    s = v.double()
    denom = s - w.double()
    t = s / torch.where(same, 1., denom)
    t = torch.where(same, 0., t)
    t = torch.where(w.abs() < near, 1., t)
    t = torch.where(v.abs() < near, 0., t)
    return a + t[:, None] * (b - a)


def deterministic_marching_cubes(grid, coords, field):
    """Use the original faces and vertex numbering. Caller applies pitch and origin once."""
    _, faces, edges = grid.marching_cubes(field)
    return edge_vertices(coords, field, edges), faces, edges


class ClosingGrid:
    """Intercept only meshing in the frozen R-band helper, without global patches."""
    def __init__(self, grid, coords, extract):
        self.grid = grid
        self.coords = coords
        self.extract = extract

    def marching_cubes(self, field):
        return self.extract(self.grid, self.coords, field)

    def __getattr__(self, name):
        return getattr(self.grid, name)
