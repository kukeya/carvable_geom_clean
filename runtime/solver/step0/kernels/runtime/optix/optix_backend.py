"""Isolated OptiX triangle backend consuming explicit current tool arrays.

No sampling, p+Rn placement, tool defaults, normal filter or mesh sanitization
is performed here. Only OptiX's inherent float32 geometry/ray boundary remains.
"""
import cg_native as _cg
from pathlib import Path
import ctypes as ct
import time
import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = np.dtype([('clear', '<i4'), ('primitive', '<i4'), ('sample', '<i4'),
                   ('ray_count', '<i4'), ('hit_t', '<f4'), ('reserved', '<i4')])


def ptr(a):
    return None if a is None else ct.c_void_p(a.ctypes.data)


class OptixScene:
    def __init__(self, vertices, faces, offsets, axes):
        start = time.perf_counter()
        self.vertices = np.ascontiguousarray(vertices, np.float32)
        self.faces = np.ascontiguousarray(faces, np.uint32)
        self.offsets = np.ascontiguousarray(offsets, np.float64)
        self.axes = np.ascontiguousarray(axes, np.float64)
        if (self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or
                self.faces.ndim != 2 or self.faces.shape[1] != 3 or
                self.faces.max() >= len(self.vertices) or
                self.offsets.shape != (401, 303, 3) or self.axes.shape != (401, 3) or
                not all(np.isfinite(a).all() for a in [self.vertices, self.offsets, self.axes])):
            raise ValueError('invalid explicit geometry/template arrays')
        _cg.operators()
        self.lib = ct.CDLL(str(_cg.EXTENSION))
        self.lib.fogas_create.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        self.lib.fogas_create.restype = ct.c_void_p
        self.lib.fogas_query.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
        self.lib.fogas_query.restype = ct.c_int
        self.lib.fogas_destroy.argtypes = [ct.c_void_p]
        self.lib.fogas_error.restype = ct.c_char_p
        self.handle = self.lib.fogas_create(None, ptr(self.vertices), len(self.vertices), ptr(self.faces), len(self.faces), ptr(self.offsets), ptr(self.axes))
        if not self.handle:
            raise RuntimeError(self.lib.fogas_error().decode())
        self.build_seconds = time.perf_counter() - start
        self.calls = 0
        self.kernel_seconds = 0.
        self.download_seconds = 0.
        self.wall_seconds = 0.
        self.traced_rays = 0

    def query(self, centres, choices=None, directions=None):
        start = time.perf_counter()
        c = np.ascontiguousarray(centres, np.float64)
        if c.ndim != 2 or c.shape[1] != 3 or not np.isfinite(c).all():
            raise ValueError('finite N3 centres/origins required')
        if directions is None:
            axis = np.ascontiguousarray(choices, np.int32)
            if axis.shape != (len(c),) or np.any(axis < 0) or np.any(axis >= 401):
                raise ValueError('matching valid explicit axis indices required')
            direct = None
            mode = 0
        else:
            direct = np.ascontiguousarray(directions, np.float64)
            if direct.shape != c.shape or not np.isfinite(direct).all() or np.any(np.linalg.norm(direct, axis=1) == 0):
                raise ValueError('finite nonzero matching directions required')
            axis = None
            mode = 1
        out = np.empty(len(c), dtype=RESULT)
        seconds = np.zeros(2, np.float64)
        code = self.lib.fogas_query(self.handle, ptr(c), ptr(axis), ptr(direct), len(c), mode, ptr(out), ptr(seconds))
        if code:
            raise RuntimeError(self.lib.fogas_error().decode())
        self.calls += 1
        self.kernel_seconds += seconds[0]
        self.download_seconds += seconds[1]
        self.wall_seconds += time.perf_counter() - start
        self.traced_rays += int(out['ray_count'].sum())
        return dict(direction_clear=out['clear'].astype(bool), direction_unknown=np.zeros(len(c), bool), records=out)

    def close(self):
        if self.handle:
            self.lib.fogas_destroy(self.handle)
            self.handle = None

    def __del__(self):
        if hasattr(self, 'handle') and self.handle:
            self.close()
