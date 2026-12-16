"""Validate all packaged device units and both tensor call conventions."""
import ast
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import torch
import cupy as cp

import cg_native


class NativeTests(unittest.TestCase):
    def test_no_runtime_source_synthesis(self):
        problems = []
        for name in ('core','runtime','experiments'):
            for path in (cg_native.ROOT/name).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    if not isinstance(node,ast.Call):
                        continue
                    fn=getattr(node.func,'id',None)
                    attr=getattr(node.func,'attr',None)
                    if fn in ('exec','compile','eval') or attr in ('RawModule','RawKernel','getsource','_NVRTCProgram'):
                        problems.append((path.name,node.lineno))
        self.assertEqual(problems,[])

    def test_compiled_symbols(self):
        units=set()
        for src in (cg_native.ROOT/'native').glob('*/*.cu'):
            if src.parent.name=='optix':
                continue
            names=re.findall(r'__global__\s+void\s+(\w+)',src.read_text())
            self.assertTrue(names,src)
            variants=['rays0','rays1'] if src.stem=='gpu_implicit_collision' else [src.stem]
            for unit in variants:
                units.add(unit)
                for fn in names:
                    cg_native.kernel(unit,fn)
        self.assertEqual(len(units),33)

    def test_native_tensor_and_cupy(self):
        op=cg_native.kernel('disjoint','disjoint')
        stream=torch.cuda.Stream()
        with torch.cuda.stream(stream):
            p=torch.tensor([[0,0,0],[2,0,0]],device='cuda',dtype=torch.float64)
            d=torch.zeros(2,device='cuda',dtype=p.dtype)
            radius=torch.ones(1,device='cuda',dtype=p.dtype)
            out=torch.empty(2,device='cuda',dtype=torch.uint8)
            op((1,),(32,),(p,d,np.int32(2),p[:1],radius,np.int32(1),out))
        stream.synchronize()
        self.assertEqual(out.tolist(),[0,1])
        with cp.cuda.Stream(non_blocking=True) as stream2:
            p=cp.asarray([[0,0,0],[2,0,0]],dtype=cp.float64)
            out=cp.empty(2,dtype=cp.uint8)
            op((1,),(32,),(p,cp.zeros(2),np.int32(2),p[:1],cp.ones(1),np.int32(1),out))
            stream2.synchronize()
            self.assertEqual(out.get().tolist(),[0,1])

    def test_native_imports(self):
        import _latency_geometry, _native_geometry
        for mod in (_latency_geometry,_native_geometry):
            self.assertEqual(Path(mod.__file__).parent,cg_native.LIB)
        for file in ('_cache_native','_pseudo_native','_winding_only','_parallel_winding','redistance'):
            import ctypes
            ctypes.CDLL(str(cg_native.LIB/(file+'.so')))


if __name__=='__main__':
    unittest.main()
