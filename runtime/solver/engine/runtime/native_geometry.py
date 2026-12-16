"""In-memory CGAL audit and material union without persistent mesh files.

The default union reuses the unchanged legacy executable through anonymous
Linux memfd buffers, preserving its verified enumeration as well as its exact
input semantics. A direct pybind union remains an explicit experimental option.
"""
import cg_native as _cg
from pathlib import Path
import io
import ctypes
import json
import os
import subprocess
import time
import numpy as np
import trimesh
from _native_geometry import audit_mesh as _audit_mesh, InitialUnion as _InitialUnion, legacy_off_text

HERE = Path(__file__).resolve().parent


def _memfd_create(name):
    if hasattr(os, 'memfd_create'):
        return os.memfd_create(name, flags=getattr(os, 'MFD_CLOEXEC', 1))
    # This conda Python 3.8 was built without os.memfd_create, while the host
    # Linux/glibc exports it. Use the same syscall through libc, with CLOEXEC.
    libc = ctypes.CDLL(None, use_errno=True)
    create = libc.memfd_create
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    fd = create(name.encode('ascii'), 1)
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


def _arrays(vertices, faces):
    v = np.asarray(vertices, dtype=np.float64, order='C')
    raw_faces = np.asarray(faces)
    if raw_faces.dtype.kind not in 'iu':
        raise TypeError('faces must contain integer indices')
    f = np.asarray(raw_faces, dtype=np.int64, order='C')
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError('vertices and faces must have shape (n, 3)')
    if not np.isfinite(v).all() or not len(v) or not len(f):
        raise ValueError('mesh must be nonempty with finite vertices')
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError('face index outside vertex buffer')
    return v, f


def audit_mesh(vertices, faces, *, parallel=True, threads=8):
    return _audit_mesh(*_arrays(vertices, faces), parallel=parallel, threads=threads)


class InitialUnion:
    """Cache initial material text and run the preserved union binary in RAM.

    ``backend='native'`` is experimental because CGAL can enumerate the same
    geometry differently in a pybind process. The default retains the original
    executable while replacing all mesh files with anonymous memfd buffers.
    """

    def __init__(self, initial_vertices, initial_faces, *, backend='legacy_memfd'):
        if backend not in ['legacy_memfd', 'native']:
            raise ValueError('union backend must be legacy_memfd or native')
        self.backend = backend
        arrays = _arrays(initial_vertices, initial_faces)
        self._initial_off = legacy_off_text(*arrays).encode('ascii')
        self._native = _InitialUnion(*arrays) if backend == 'native' else None

    def union(self, vertices, faces, *, parallel=True, threads=8, initial_before_proposal=True,
              reparse_initial=False):
        arrays = _arrays(vertices, faces)
        if self.backend == 'native':
            return self._native.union(*arrays, parallel=parallel, threads=threads,
                initial_before_proposal=initial_before_proposal, reparse_initial=reparse_initial)
        started = time.perf_counter()
        proposal = legacy_off_text(*arrays).encode('ascii')
        descriptors = []
        try:
            for name in ['initial', 'proposal', 'result']:
                descriptors.append(_memfd_create('closing_union_'+name))
            for fd, data in zip(descriptors[:2], [self._initial_off, proposal]):
                with os.fdopen(os.dup(fd), 'wb') as stream:
                    stream.write(data)
                os.lseek(fd, 0, os.SEEK_SET)
            begin_union = time.perf_counter()
            result = subprocess.run([str(_cg.BIN/'union_initial')]+[
                '/proc/self/fd/%d' % fd for fd in descriptors], pass_fds=tuple(descriptors),
                capture_output=True, text=True, timeout=600)
            union_seconds = time.perf_counter()-begin_union
            if result.returncode:
                raise RuntimeError('legacy in-memory initial union failed '+result.stderr[-1500:])
            os.lseek(descriptors[2], 0, os.SEEK_SET)
            with os.fdopen(os.dup(descriptors[2]), 'rb') as stream:
                output = stream.read()
        finally:
            for fd in descriptors:
                os.close(fd)
        begin_parse = time.perf_counter()
        mesh = trimesh.load(io.BytesIO(output), file_type='off', process=False, force='mesh')
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64)
        parse_seconds = time.perf_counter()-begin_parse
        begin_audit = time.perf_counter()
        audit = audit_mesh(v, f, parallel=parallel, threads=threads)
        if (not audit['closed'] or audit['self_intersection'] or not audit['outward']
                or not audit['valid_polygon_mesh']):
            raise RuntimeError('rounded float64 memfd union failed geometry audit '+str(audit))
        report = dict(json.loads(result.stdout), backend='legacy_memfd',
            input_semantics='cached in-memory %.17g OFF passed to the unchanged union_initial executable',
            mesh_file_io=False, anonymous_memfd_meshes=3, initial_text_cached=True,
            legacy_binary_seconds=union_seconds, output_parse_seconds=parse_seconds,
            rounded_audit_seconds=time.perf_counter()-begin_audit,
            audit=audit, float64_audit=audit, parallel_audits=parallel,
            audit_threads=threads if parallel else 1, seconds=time.perf_counter()-started)
        return v, f, report


def union_with_initial(vertices, faces, initial_vertices, initial_faces, *, backend='legacy_memfd'):
    return InitialUnion(initial_vertices, initial_faces, backend=backend).union(vertices, faces)
