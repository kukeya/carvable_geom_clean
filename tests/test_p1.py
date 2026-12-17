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


def test_patch_incidence_and_append():
    from sdf_native.state_geometry import GridState
    from sdf_native.surface_graph import get_surface_graph
    grid = np.indices((9,9,9))[0].astype(float)-3.5
    state = GridState(grid,[-1]*3,[1]*3)
    graph = get_surface_graph(state)
    p = graph.points[::4]
    for attached in (False,True):
        if attached:
            graph.attach_sources(p.copy())
        expected = {}
        for i in range(len(graph.points)):
            start,stop = graph.node_patch_offsets[i:i+2]
            for patch in graph.node_patch_ids[start:stop]:
                expected.setdefault(patch,set()).add(i)
        keys,offsets,nodes = graph.patch_csr()
        assert keys.tolist()==sorted(expected)
        assert graph.patch_csr()[2] is nodes
        for j,k in enumerate(keys):
            assert nodes[offsets[j]:offsets[j+1]].tolist()==sorted(expected[k])
        patches=graph.locate_patches(p)
        ref=[]
        for x,k in zip(p,patches):
            ids=sorted(expected[k])
            ref.append(ids[np.argmin(np.sum((x-graph.points[ids])**2,axis=1))])
        np.testing.assert_array_equal(graph.surface_node_ids(p),ref)


def test_nearest_order():
    from sdf_native.surface_graph import _nearest_in_patch
    rng = np.random.default_rng(37)
    points = rng.normal(size=(500,3))
    v = rng.normal(size=(31,3))
    v[1] = v[0]
    points[0]=v[0]
    ref = ((points[:,None]-v)**2).sum(axis=2).argmin(axis=1)
    got = _nearest_in_patch(points,v,np.ones(len(points),dtype=int),np.array([1]),
                             np.array([0,len(v)]),np.arange(len(v)))
    np.testing.assert_array_equal(got,ref)


def test_band_lifetime(monkeypatch):
    import weakref
    monkeypatch.syspath_prepend(str(SOLVER/'engine/runtime'))
    monkeypatch.syspath_prepend(str(SOLVER/'growth/evolution'))
    from band_cache import BandCache, ExactNodalEnvelope

    class Owner:
        re = .1
        guard = 1.e-12

    def init(cache, owner):
        cache.oracle = owner
        cache.h = 2/255

    owner = Owner()
    with patch.object(ExactNodalEnvelope,'__init__',init):
        owner.cache = BandCache(owner, .02)
    ref = weakref.ref(owner.cache)
    assert owner.cache.oracle.cache is owner.cache
    del owner
    assert ref() is None
