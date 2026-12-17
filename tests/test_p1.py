"""Deterministic CPU differential checks for the P1 fast paths."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import igl
import numpy as np

SOLVER = Path(__file__).resolve().parents[1]/'runtime/solver'
sys.path.insert(0,str(SOLVER/'growth/session'))
sys.path.insert(0,str(SOLVER/'engine/deps/fast/source_snapshot'))
from plane_projection import PlaneProjection, project


def test_plane_projection():
    mesh = SimpleNamespace(vertices=np.eye(3),faces=np.array([[0,1,2]]))
    p = np.array([[0.,0.,0.],[.5,0.,.1],[2.,0.,0.]])
    cache = PlaneProjection(mesh)
    _, faces, feet = igl.point_mesh_squared_distance(p,mesh.vertices,mesh.faces)
    cache.remember(p,faces,feet)
    state = dict(mesh=mesh,projection=cache)
    with patch.object(igl,'point_mesh_squared_distance',wraps=igl.point_mesh_squared_distance) as lib:
        subset = [1,0,1]
        f, q = project(state,p[subset])
        assert f.tobytes()==faces[subset].tobytes() and q.tobytes()==feet[subset].tobytes()
        lib.assert_not_called()
        project(state,p+1e-15)
        state['mesh'] = SimpleNamespace(vertices=mesh.vertices+2,faces=mesh.faces)
        f, q = project(state,p)
        assert lib.call_count==2 and not np.array_equal(q,feet)


def test_trilinear_and_interface_order():
    from sdf_native import state_geometry as sg
    rng = np.random.default_rng(423069)
    for dtype in (np.float32,np.float64):
        state = sg.GridState(rng.normal(size=(9,7,6)).astype(dtype),[-1,-2,-3],[1,2,3])
        p = rng.uniform(state.min_bound,state.max_bound,(1000,3))
        p[:100] = state.min_bound + rng.integers(0,state.shape,(100,3))*state.spacing
        p[100:200,0] = 0
        p[-2:,0] = [np.nan,3.]
        def evaluate():
            v,g = state.sample_with_gradient(p)
            directions = sg._incident_cell_feasible_gradient_candidates(state,p[:200],v[:200])
            return v.tobytes(),g.tobytes(),[np.asarray(ds).tobytes() for ds in directions]
        native = evaluate()
        with patch.object(sg,'_BATCH',None):
            assert native == evaluate()
