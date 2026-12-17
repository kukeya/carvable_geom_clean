"""CPU-only differential tests against the tagged implementation."""
from pathlib import Path
import importlib.util
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = 'runtime/solver/engine/runtime/'
E = 'runtime/solver/growth/evolution/'


def load(file, old=False):
    path = ROOT / file
    if old:
        path = ROOT/'build/reference'/path.name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(subprocess.check_output(['git', 'show', 'phase2-profiler-ready:'+file], cwd=ROOT))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'bootstrap': types.SimpleNamespace(HERE=ROOT),
            'gpu_geometry': types.SimpleNamespace(_bvh=None, collision_boxes=None),
            'tool_geometry': types.SimpleNamespace(ToolGeometry=None),
            'optix_backend': types.SimpleNamespace(OptixScene=None),
            'cg_native': types.SimpleNamespace(), 'cupy': types.SimpleNamespace()}):
        spec.loader.exec_module(mod)
    return mod


class Rays:
    def __init__(self):
        self.batches = []

    def query(self, q, c):
        self.batches.append(len(q))
        code = q[:,0].astype(int) + c
        return dict(direction_clear=code%3 == 0, records=dict(primitive=code))


class Solid:
    def __init__(self):
        self.full = []

    def query(self, q, d, hit=None):
        v = (q[:,0]+d[:,0]).astype(int)
        if hit is None:
            self.full.append(len(q))
            status = np.where(v%11==0, 0, np.where(v%7==0, 2, 1))
        else:
            np.testing.assert_array_equal(v, hit)
            status = np.where(v%5==0, 2, 1)
        return dict(status=status, face=v, component=v%2, witness=q+d,
                    depth=v.astype(float), node_visits=v, triangle_tests=v)


def scene(old):
    hybrid = load(R+'solid_backend.py',old).HybridScene
    cls = load(E+'batched_query.py',old).batched_scene(hybrid,2048 if old else 32768)
    s = cls.__new__(cls)
    s.optix, s.solid = Rays(), Solid()
    s.axes = np.arange(401.)[:,None] * np.ones((1,3))
    s.calls = s.full_queries = s.ray_pass_full_fail = s.hit_verification_fail = 0
    s.wall_seconds = s.verify_seconds = s.full_seconds = s.optix_seconds = 0.
    s.profiles = []
    return s


class Schedule(unittest.TestCase):
    def test_compact(self):
        old,new = scene(True),scene(False)
        q = np.repeat(np.arange(70001.)[:,None],3,axis=1)
        c = np.arange(len(q))%401
        before,after = old.query(q,c),new.query(q,c)
        for k in before:
            np.testing.assert_array_equal(before[k],after[k])
        self.assertEqual(new.optix.batches,[32768,32768,4465])
        self.assertEqual(new.solid.full,[sum(old.solid.full)])
        self.assertEqual(set(after['status']),{0,1,2})
        self.assertEqual(old.ray_pass_full_fail,new.ray_pass_full_fail)

    def test_lazy(self):
        rng = np.random.default_rng(423069)
        for count in (0,1,31,1200):
            p = rng.normal(size=(count,3))
            order = rng.random((count,401)).argsort(axis=1).astype(np.int32)
            # Include survivors through the final partial block.
            states = rng.choice([0,1,2],size=order.shape,p=[.02,.78,.2])
            states[:3] = 1
            states[:1] = 2
            if count>1:
                states[1,order[1,-1]] = 0
            q = np.repeat(np.arange(count)[:,None],3,axis=1)
            def query(x,c):
                v = states[x[:,0],c]
                return dict(status=v,clear=v==0,unknown=v==2,face=c,component=c%2,
                            sparse_clear=(c%37==0),depth=c,witness=x)
            s = types.SimpleNamespace(query=query,axes=rng.normal(size=(401,3)))
            a,b = [load(E+'lazy_search.py',old).search(s,p,q,order) for old in (True,False)]
            for k in ('best','tested','unknown'):
                np.testing.assert_array_equal(a[k],b[k])
            for k in ('missed','witnesses'):
                self.assertEqual(a[k],b[k])
            history = lambda r:[(h['rank'],h['remaining']) for h in r['history']]
            self.assertEqual(history(a),history(b))


if __name__ == '__main__':
    unittest.main()
