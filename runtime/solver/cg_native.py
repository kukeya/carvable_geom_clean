"""Single entry to the CMake-built operators. Supports tensors and CuPy device views."""
from functools import lru_cache
import json
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/'assets'
LIB=ROOT/'build/lib'
BIN=ROOT/'build/bin'
EXTENSION=LIB/'libcarvable_torch.so'
DEFAULTS=ASSETS/'manufacturing_defaults.json'
_tool=None

def configure(tool):
    global _tool
    _tool=dict(tool)

def defaults():
    values=json.loads(DEFAULTS.read_text())
    if _tool:
        values.update(_tool)
    return values

def step_config():
    base=json.loads((ASSETS/'step0.json').read_text())
    tool=defaults()
    return dict(base,R=tool['radius_mm'],L=tool['tool_length_mm'],H=tool['holder_outer_radius_mm'])

@lru_cache(None)
def operators():
    import torch
    if not EXTENSION.is_file():
        raise RuntimeError('Build the native targets with CMake first')
    torch.ops.load_library(str(EXTENSION))
    return torch.ops.carvable_geom

class Kernel:
    def __init__(self,unit,name):
        self.unit=unit
        self.name=name
        self.ops=operators()
        self.compile()

    def compile(self):
        import torch
        torch.cuda.current_stream()
        self.ops.prepare(self.unit,self.name)

    def __call__(self,grid,block,args):
        import cupy as cp
        import torch
        import numpy as np
        params=[]
        ids=[]
        tensors=[]
        for arg in args:
            if isinstance(arg,cp.ndarray):
                params.append(arg.data.ptr)
            elif isinstance(arg,torch.Tensor):
                ids.append(len(params))
                tensors.append(arg)
                params.append(0)
            elif isinstance(arg,np.generic):
                params.append(int.from_bytes(arg.tobytes().ljust(8,b'\0'),'little',signed=True))
            elif isinstance(arg,int):
                params.append(arg)
            elif isinstance(arg,float):
                params.append(struct.unpack('q',struct.pack('d',arg))[0])
            else:
                raise TypeError((self.name,type(arg)))
        dims=tuple(grid)+(1,)*(3-len(grid))+tuple(block)+(1,)*(3-len(block))
        stream=cp.cuda.get_current_stream().ptr if not tensors else torch.cuda.current_stream().cuda_stream
        self.ops.launch(self.unit,self.name,tensors,ids,params,dims,stream)

@lru_cache(None)
def kernel(name,symbol):
    return Kernel(name,symbol)

class Module:
    def __init__(self,name):
        self.name=name

    def get_function(self,name):
        return kernel(self.name,name)

@lru_cache(None)
def module(name):
    return Module(name)
