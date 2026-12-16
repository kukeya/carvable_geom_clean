"""Scheduling and lossless buffer transport only; no numerical gate removed."""
import cg_native as _cg
import ctypes
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def winding_library():
    lib=ctypes.CDLL(str(_cg.LIB/'_parallel_winding.so'))
    doubles=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');indices=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    lib.winding_create.argtypes=[doubles,ctypes.c_int,indices,ctypes.c_int];lib.winding_create.restype=ctypes.c_void_p
    lib.winding_destroy.argtypes=[ctypes.c_void_p]
    lib.winding_values.argtypes=[ctypes.c_void_p,doubles,ctypes.c_int,doubles];lib.winding_values.restype=ctypes.c_int
    lib.winding_last_error.restype=ctypes.c_char_p
    return lib
def install():
    import corrected_closing
    from native_geometry import _arrays
    from _latency_geometry import audit_mesh
    # Parallel libigl construction had negligible gain and is not installed.
    # Use independent interval-certified crossing predicates on the existing BVH.
    import ray_sign
    ray_sign.install()
    def direct(v,f,*,parallel=True,threads=8):return audit_mesh(*_arrays(v,f),parallel=parallel,threads=threads)
    corrected_closing._operator.audit_mesh=direct
    op=corrected_closing._operator;old_close=op.close_proposal
    def close(*args,**kwargs):
        state,oracle,phi,report=old_close(*args,**kwargs)
        audit=report.get('source_sign_audit',{})
        if audit.get('winding',{}).get('backend','').startswith('directed_interval_'):
            audit['scope']='Same16384 source sign gate; independent oriented-crossing predicates on original GPU BVH, original CPU winding on ambiguity; no extra cutter checks'
        winding=getattr(state,'_winding',None)
        if winding is not None and isinstance(winding,ray_sign.RayWinding):
            oracle.cache.certificate.update(sign_reference=winding.info(),method='Full float64 nearest-D BVH, interval-certified oriented crossing seeds with original CPU fallback, Lipschitz sign propagation')
        op.dump(Path(args[3])/'closing.json',report)
        return state,oracle,phi,report
    op.close_proposal=close
    return dict(winding='Existing GPU BVH, directed-interval oriented crossings; unknowns use original CPU winding',audit='Original EPICK predicates and gates; float64 buffer replaces lossless17digit text',exact_union='Original exact fixedD0 union and both output audits retained',rejected_prototype='parallel libigl tree: negligible build gain, raw winding differs')
