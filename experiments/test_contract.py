"""CPU-only contract tests and a separately invoked live worker injection probe."""
import argparse
import os
from pathlib import Path
import json
import sys
import unittest
import math
from dataclasses import FrozenInstanceError
from unittest.mock import patch
from ..core import ToolSpec, SolverConfig, RuntimeContext, physical_fields
from .runner import OUT,GOLD,gpu_state,MODES
from .observers import save
from .audit import static

class ContractTests(unittest.TestCase):
    def test_dependencies(self):
        self.assertEqual(static()['violations'],[])

    def test_frozen(self):
        cfg=SolverConfig()
        with self.assertRaises(FrozenInstanceError):cfg.samples=10
        with self.assertRaises(FrozenInstanceError):cfg.tool.R=2.
        with self.assertRaises(ValueError):SolverConfig(axes=40)
        with self.assertRaises(ValueError):ToolSpec(R=-1)

    def test_config(self):
        base=SolverConfig()
        radius=SolverConfig(tool=ToolSpec(R=1.5))
        self.assertNotEqual(base.config_sha256(),radius.config_sha256())
        with patch.dict(os.environ,{'R':'4','FOGAS_RADIUS_MM':'6'}):
            self.assertEqual(base.config_sha256(),SolverConfig().config_sha256())
        self.assertEqual(radius.kernel_width_mm,.375)
        self.assertEqual(radius.local_offset_radius_mm,1.5)
        self.assertAlmostEqual(radius.closing_cap_mm-base.closing_cap_mm,.5)
        self.assertEqual(radius.closing_band_cells,15)
        self.assertAlmostEqual(radius.closing_cap_mm,1.5+math.sqrt(3)*60/255+32*2**-23*30)
        self.assertEqual(base.direction_sha256,radius.direction_sha256)

    def test_observer(self):
        import tempfile
        import contextlib
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir='/dev/shm') as root, contextlib.ExitStack() as stack:
            ctx=SimpleNamespace(stack=stack)
            frame=SimpleNamespace(export=lambda file_type:b'test')
            for name, mode in MODES.items():
                observer=mode(ctx,Path(root))
                self.assertEqual(observer.debug,name=='debug')
                observer.frame(1,frame,{'round':1})
                if not observer.debug:self.assertFalse(list(Path(root).iterdir()))
            self.assertEqual((Path(root)/'frames/000001.ply').read_bytes(),b'test')

    def test_profile(self):
        from ..core import RuntimeContext
        cfg=SolverConfig()
        self.assertEqual(RuntimeContext(cfg,0,'example','benchmark').config,cfg)

def injection(device,mesh):
    import fcntl
    with Path('/dev/shm',f'carvable_geom_gpu{device}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=gpu_state(device)
        cfg=SolverConfig(tool=ToolSpec(R=1.5))
        with RuntimeContext(cfg,device,mesh.parents[1].name,'benchmark')as ctx:
            import numpy as np
            import torch
            payload=ctx.initialize_geometry(mesh)
            values=np.load(payload/'sdf_grid.npy')
            sys.path[:0]=[str(ctx.runtime),str(ctx.runtime/'step0/src'),str(ctx.runtime/'engine/runtime')]
            # The seed worker leaves Numba metadata referring to the frozen gpu_geometry module.
            _,_,meta=ctx.worker.request(values)
            from physical_parameters import settings
            from tool_geometry import ToolGeometry
            from fogas_finish.config import ToolConfig
            from fogas_trilinear_finish_clean import field as fields
            from fogas_trilinear_finish_clean.verification import IntervalScene
            from fogas_field_carving.platform_distance import PlatformDistance
            parameters=settings()
            template=ToolGeometry()
            step=ToolConfig(**__import__('cg_native').step_config())
            test_defaults=[__import__('cg_native').defaults()['radius_mm'],ToolConfig().R]
            with physical_fields(cfg):
                f=fields.SparseTrilinearD(lambda p:np.zeros(len(p)),z_min=-10.,backend='cupy')
                scene=IntervalScene(f,np.array([[-2]*3,[2]*3]))
                proxy=object.__new__(PlatformDistance)
                proxy.z_m=-10.
                proxy.radius=cfg.tool.R
                proxy.query=lambda p:np.zeros(len(p))
                vals=dict(seed=float(json.loads((payload/'COMPLETE.json').read_text())['radius'])/cfg.scale,
                     growth=parameters['tool']['radius_mm'],shaft=template.tool['shaft_radius_mm'],
                     step0=step.R,field=f.radius,field_snapshot=f.snapshot().radius,interval_scene=scene.radius,
                     workpiece=float(f.workpiece(np.zeros((1,3)))[0]),proxy=float(proxy.field(np.zeros((1,3)))[0]))
            torch.cuda.synchronize()
            data=dict(gpu=gpu,defaults=test_defaults,values=vals,config_sha256=cfg.config_sha256(),
                 worker=ctx.worker.ready,kernel_width_mm=parameters['kernel_policy']['ell_mm'],
                 cap_expected_mm=cfg.closing_cap_mm,cap_observed_mm=meta['r_band_offset_correction']['cap_mm'],
                 band_cells=cfg.closing_band_cells,mesh_sha256=ctx.audit['input_sha256'])
            data['passed']=all(math.isclose(v,cfg.tool.R,abs_tol=1.e-12,rel_tol=0) for v in [*vals.values(),*test_defaults]) and math.isclose(data['cap_expected_mm'],data['cap_observed_mm'],abs_tol=1.e-12,rel_tol=0) and data['kernel_width_mm']==cfg.kernel_width_mm
            OUT.mkdir(parents=True,exist_ok=True)
            save(OUT/'injection.json',data)
            print(json.dumps(data))
            if not data['passed']:raise RuntimeError('parameter injection failed')

if __name__=='__main__':
    if '--gpu' not in sys.argv:unittest.main()
    else:
        ap=argparse.ArgumentParser()
        ap.add_argument('--gpu',type=int,required=True)
        ap.add_argument('--model',required=True)
        args=ap.parse_args()
        injection(args.gpu,GOLD/args.model/'input/normalized.off')
