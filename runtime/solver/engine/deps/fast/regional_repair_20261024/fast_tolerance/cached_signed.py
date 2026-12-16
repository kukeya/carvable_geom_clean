"""Reusable libigl default signed-distance hierarchy for one immutable mesh."""
import cg_native as _cg
import ctypes
import time
from pathlib import Path
import numpy as np

_LIB=ctypes.CDLL(str((_cg.LIB/'_cache_native.so')))
_DOUBLE=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
_INT64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
_LIB.cached_create.argtypes=[_DOUBLE,ctypes.c_int,_INT64,ctypes.c_int];_LIB.cached_create.restype=ctypes.c_void_p
_LIB.cached_destroy.argtypes=[ctypes.c_void_p]
_LIB.cached_signed.argtypes=[ctypes.c_void_p,_DOUBLE,ctypes.c_int,_DOUBLE];_LIB.cached_signed.restype=ctypes.c_int
_LIB.cached_last_error.restype=ctypes.c_char_p

class CachedSignedDistance:
    def __init__(self,vertices,faces):
        started=time.perf_counter()
        v=np.ascontiguousarray(vertices,dtype=np.float64);f=np.ascontiguousarray(faces,dtype=np.int64)
        self._handle=_LIB.cached_create(v,len(v),f,len(f))
        if not self._handle:raise RuntimeError(_LIB.cached_last_error().decode())
        self.build_seconds=time.perf_counter()-started
        self.evaluation_seconds=0.;self.calls=0;self.query_count=0
    def __call__(self,points):
        started=time.perf_counter()
        p=np.ascontiguousarray(points,dtype=np.float64);out=np.empty(len(p),dtype=np.float64)
        if _LIB.cached_signed(self._handle,p,len(p),out):raise RuntimeError(_LIB.cached_last_error().decode())
        self.evaluation_seconds+=time.perf_counter()-started;self.calls+=1;self.query_count+=len(p)
        return out
    def __del__(self):
        if getattr(self,'_handle',None):_LIB.cached_destroy(self._handle);self._handle=None
