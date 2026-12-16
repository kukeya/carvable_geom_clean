"""Exact CPU winding signs with a precomputed-distance safety guard.

The winding hierarchy and numeric expression match the historical libigl
CachedSignedDistance. Away from the boundary, only its sign is required.
Boundary or ambiguous winding queries retain the original signed-distance
expression, including the fact that either signed zero compares false to 0.
"""
import cg_native as _cg
import ctypes
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=Path(__file__).resolve().parents[2]
LEGACY=REPO/'engine/deps/fast/regional_repair_20261024/fast_tolerance'
_LIB=None

def build_native():
    target=_cg.LIB/'_winding_only.so'
    return target

def _library():
    global _LIB
    if _LIB is None:
        lib=ctypes.CDLL(str(build_native()))
        doubles=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        indices=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        lib.winding_create.argtypes=[doubles,ctypes.c_int,indices,ctypes.c_int];lib.winding_create.restype=ctypes.c_void_p
        lib.winding_destroy.argtypes=[ctypes.c_void_p]
        lib.winding_values.argtypes=[ctypes.c_void_p,doubles,ctypes.c_int,doubles];lib.winding_values.restype=ctypes.c_int
        lib.winding_last_error.restype=ctypes.c_char_p
        _LIB=lib
    return _LIB

class CachedWindingSign:
    def __init__(self,vertices,faces):
        started=time.perf_counter();self.V=np.ascontiguousarray(vertices,np.float64);self.F=np.ascontiguousarray(faces,np.int64)
        self._lib=_library();self._handle=self._lib.winding_create(self.V,len(self.V),self.F,len(self.F))
        if not self._handle:raise RuntimeError(self._lib.winding_last_error().decode())
        self.machine_guard=1024*np.finfo(np.float64).eps*max(1.,float(np.linalg.norm(np.ptp(self.V,axis=0))))
        self.winding_guard=1024*np.finfo(np.float64).eps
        self._reference=None;self.calls=0;self.query_count=0;self.fallback_count=0;self.evaluation_seconds=0.;self.build_seconds=time.perf_counter()-started

    def winding(self,points):
        p=np.ascontiguousarray(points,np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 query points required')
        out=np.empty(len(p),np.float64)
        if len(p) and self._lib.winding_values(self._handle,p,len(p),out):raise RuntimeError(self._lib.winding_last_error().decode())
        return out

    def inside(self,points,*,known_distance=None):
        started=time.perf_counter();p=np.ascontiguousarray(points,np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 query points required')
        if known_distance is None:safe=np.zeros(len(p),bool)
        else:
            distance=np.asarray(known_distance,np.float64)
            if distance.shape!=(len(p),) or not np.isfinite(distance).all() or np.any(distance<0):raise ValueError('finite nonnegative distance per point required')
            safe=distance>self.machine_guard
        values=self.winding(p)
        safe&=np.isfinite(values)&(np.abs(values-0.5)>self.winding_guard)
        inside=values>0.5
        if np.any(~safe):
            if self._reference is None:
                fast=REPO/'engine/deps/fast'
                if str(fast) not in sys.path:sys.path.append(str(fast))
                from regional_repair_20261024.fast_tolerance.cached_signed import CachedSignedDistance
                self._reference=CachedSignedDistance(self.V,self.F)
            inside[~safe]=self._reference(p[~safe])<0
        self.fallback_count+=int((~safe).sum());self.calls+=1;self.query_count+=len(p);self.evaluation_seconds+=time.perf_counter()-started
        return inside

    def info(self):
        return dict(backend='libigl_exact_winding_only_with_original_boundary_fallback',calls=self.calls,query_count=self.query_count,fallback_count=self.fallback_count,build_seconds=self.build_seconds,evaluation_seconds=self.evaluation_seconds,machine_guard=self.machine_guard,winding_guard=self.winding_guard)

    def __del__(self):
        if getattr(self,'_handle',None):self._lib.winding_destroy(self._handle);self._handle=None

if __name__=='__main__':print(build_native())
