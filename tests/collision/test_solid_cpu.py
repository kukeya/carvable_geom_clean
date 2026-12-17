"""CPU parity of the CUDA source. Does not predict GPU arithmetic or speed."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from types import SimpleNamespace
from test_schedule import ROOT, R, load

cfg = json.loads((ROOT/'assets/manufacturing_defaults.json').read_text())
scale = cfg['scale']
axes = np.array(json.loads((ROOT/'assets/directions_401.json').read_text())['directions'],
                dtype=np.float32).astype(np.float64)


class Tool:
    scale = scale
    def metadata(self):
        return dict(scale=scale,shaft_radius_model=scale*cfg['radius_mm'],
                    tool_length_model=scale*cfg['tool_length_mm'],
                    holder_outer_radius_mm=cfg['holder_outer_radius_mm'])


class CPUKernel:
    baseline = False
    def __init__(self):
        self.fn = ct.CDLL(str(ROOT/'build/collision/libcpu_compare.so')).run_poses
        self.fn.restype = None
        self.fn.argtypes = ([ct.c_int]+[ct.c_void_p]*14+
                            [ct.c_float,ct.c_int,ct.c_int]+[ct.c_double]*4+[ct.c_void_p]*7)

    def compile(self):
        pass

    def __call__(self,grid,block,args):
        assert block == (128,) and grid == ((int(args[15])+127)//128,)
        self.fn(self.baseline, *(a.ctypes.data if isinstance(a,np.ndarray) else a for a in args))


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numba  # Keep its module registry alive after the stub import scope.
        sys.path.insert(0,str(ROOT/R))
        with patch.dict(sys.modules,{'cupy':SimpleNamespace(), 'cg_native':SimpleNamespace()}):
            import gpu_geometry as geo
        sys.path.pop(0)
        modules = patch.dict(sys.modules, {"gpu_geometry": geo})
        modules.start()
        cls.addClassCleanup(modules.stop)
        backend = load(R+'solid_backend.py')
        backend._bvh,backend.collision_boxes = geo._bvh,geo.collision_boxes
        backend.ToolGeometry = Tool
        kernel = CPUKernel()
        backend._cg = SimpleNamespace(kernel=lambda *args:kernel)
        event = SimpleNamespace(synchronize=lambda:None,record=lambda:None)
        cuda = SimpleNamespace(Event=lambda:event,get_current_stream=lambda:event,
                               get_elapsed_time=lambda a,b:0.)
        backend.cp = SimpleNamespace(asarray=np.asarray,asnumpy=np.asarray,empty=np.empty,
                                     float64=np.float64,int32=np.int32,cuda=cuda)
        cls.Scene = backend.SolidScene
        cls.boxes = staticmethod(geo.collision_boxes)

    def test_outward_rounding(self):
        rng = np.random.default_rng(41493)
        lo = rng.uniform(-2.,2.,(16000,3))
        hi = lo + 10**rng.uniform(-16,0,lo.shape)
        packed = self.boxes(lo,hi)
        self.assertEqual(packed.strides,(24,12,4))
        c,h = packed.astype(float).transpose(1,0,2)
        self.assertTrue(np.all(c-h <= lo) and np.all(c+h >= hi))

    def test_cap_neighborhood(self):
        rng = np.random.default_rng(445)
        u = axes[np.arange(4000)%len(axes)]
        start = np.where(np.arange(len(u))%2,0.,scale*cfg["tool_length_mm"])
        # Place each center so one vertex nearly touches a tool start plane.
        v = rng.uniform(-1.,1.,(180,3))
        scene = self.Scene(v,np.arange(len(v)).reshape(-1,3))
        q = v[np.arange(len(u))%len(v)] - u*(start+rng.uniform(-1e-12,1e-12,len(u)))[:,None]
        self.compare(scene,q,u)

    def compare(self, scene, q, u, hit=None):
        scene.kernel.baseline = True
        ref = scene.query(q,u,hit)
        scene.kernel.baseline = False
        got = scene.query(q,u,hit)
        for k in ('status','clear','unknown','face','component','witness','depth'):
            self.assertEqual(ref[k].tobytes(),got[k].tobytes(),k)
        print(self._testMethodName,'clear/collision/unknown',np.bincount(got['status'],minlength=3),
              'triangles',ref['triangle_tests'].sum(),got['triangle_tests'].sum())
        return got['status']

    def test_random(self):
        rng = np.random.default_rng(423069)
        v = rng.uniform(-1,1,(500,1,3))+rng.normal(0,.04,(500,3,3))
        scene = self.Scene(v.reshape(-1,3), np.arange(v.size//3).reshape(-1,3))
        q = rng.uniform(-1.5,1.5,(10000,3))
        u = axes[rng.integers(len(axes),size=len(q))]
        self.compare(scene,q,u)
        self.compare(scene,q,u,rng.integers(500,size=len(q)))

    def test_tangent(self):
        for radius,z in [(cfg['radius_mm'],0.),(cfg['holder_outer_radius_mm'],cfg['tool_length_mm'])]:
            tri = np.array([[radius,-.5,z+1],[radius,.5,z+1],[radius+.3,0,z+1]])*scale
            scene = self.Scene(tri,[[0,1,2]])
            q = np.zeros((7,3))
            q[:,0] = [-1e-3,-1e-8,-1e-14,0,1e-14,1e-8,1e-3]
            status = self.compare(scene,q,np.tile([0.,0.,1.],(len(q),1)))
            self.assertEqual(status.tolist(),[0,0,2,2,2,1,1])

    def test_near_cap(self):
        # A triangle just behind the start, far from the axis, with a sibling
        # that keeps their common BVH leaf live. Empty clip must remain unknown.
        t = np.array([[.1,0,-1e-14],[.11,0,-1e-14],[.1,.01,-1e-14],
                      [0,0,-.1],[.01,0,-.1],[0,.01,-.1]])
        scene = self.Scene(t,np.arange(6).reshape(2,3))
        self.assertEqual(self.compare(scene,[[0.,0.,0.]],[[0.,0.,1.]]).item(),2)

    @unittest.skipUnless(os.getenv('COLLISION_ARRAYS'),'optional archived G1 arrays')
    def test_archived(self):
        def read(name):
            return np.load(Path(os.environ['COLLISION_ARRAYS'])/('g1_'+name+'.npy'),allow_pickle=False)
        scene = self.Scene(read('80_mesh_vertices'),read('80_mesh_faces'))
        ids = np.random.default_rng(423069).choice(80000,1024,replace=False)
        q = read('81_obs_witnesses')[ids]
        best = read('81_obs_best_direction')[ids]
        best[::2] = np.arange(512)%len(axes)
        self.compare(scene,q,axes[np.maximum(best,0)])
        print('extra box bytes',sum(a.nbytes for a in scene.boxes))


if __name__ == '__main__':
    unittest.main()
