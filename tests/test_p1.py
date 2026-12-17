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
