"""Certified oriented GPU ray crossings with original CPU winding fallback.

Precondition: a closed embedded oriented mesh, already enforced by the unchanged
closing/checkpoint gates. Ray directions are internal predicate retries, never
manufacturing axes, extra contact samples, or repeated collision observations.
"""
import cg_native as _cg
import hashlib,time,weakref
from pathlib import Path
import numpy as np
import cupy as cp
HERE=Path(__file__).resolve().parent
SCENES=weakref.WeakValueDictionary();REFERENCE=None;KERNEL=None
def key(v,f):return hashlib.sha256(np.ascontiguousarray(v,np.float64).tobytes()+np.ascontiguousarray(f,np.int64).tobytes()).digest()
def register(scene):SCENES[key(scene.V,scene.F)]=scene
class RayWinding:
    def __init__(self,vertices,faces):
        tick=time.perf_counter();self.V=np.ascontiguousarray(vertices,np.float64);self.F=np.ascontiguousarray(faces,np.int64);self.key=key(self.V,self.F);self._reference=None
        self.machine_guard=1024*np.finfo(float).eps*max(1.,float(np.linalg.norm(np.ptp(self.V,axis=0))));self.winding_guard=1024*np.finfo(float).eps
        self.build_seconds=time.perf_counter()-tick;self.calls=0;self.query_count=0;self.fallback_count=0;self.evaluation_seconds=0.;self.ray_retries=0
    def reference(self):
        if self._reference is None:self._reference=REFERENCE(self.V,self.F)
        return self._reference
    def inside(self,points,*,known_distance=None):
        global KERNEL
        tick=time.perf_counter();p=np.ascontiguousarray(points,np.float64);scene=SCENES.get(self.key)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('finite Nx3 required')
        if scene is None:
            result=self.reference().inside(p,known_distance=known_distance);self.fallback_count+=len(p)
        else:
            result=np.zeros(len(p),bool);pending=np.arange(len(p))
            # Boundary/signed-zero semantics stay with the original reference.
            boundary=np.zeros(len(p),bool) if known_distance is None else np.asarray(known_distance)<=self.machine_guard
            pending=pending[~boundary]
            with cp.cuda.Device(scene.device):
                if KERNEL is None:KERNEL=_cg.kernel('ray_sign', 'ray_sign')
                for attempt,d in enumerate([(1.,.3713906763541037,.6947465906068658),(.5176380902050415,1.,-.4142135623730951),(-.6180339887498948,.7320508075688772,1.)]):
                    if not len(pending):break
                    winding=cp.empty(len(pending),cp.int32);unknown=cp.empty(len(pending),cp.uint8)
                    KERNEL(((len(pending)+127)//128,),(128,),(cp.asarray(p[pending]),np.int32(len(pending)),cp.asarray(d,np.float64),scene.arrays[0],*scene.arrays[6:12],winding,unknown))
                    bad=cp.asnumpy(unknown).astype(bool);good=~bad;values=cp.asnumpy(winding);result[pending[good]]=values[good]>0
                    if attempt:self.ray_retries+=len(pending)
                    pending=pending[bad]
            fallback=np.r_[pending,np.flatnonzero(boundary)]
            if len(fallback):
                distance=None if known_distance is None else np.asarray(known_distance)[fallback]
                result[fallback]=self.reference().inside(p[fallback],known_distance=distance);self.fallback_count+=len(fallback)
        self.calls+=1;self.query_count+=len(p);self.evaluation_seconds+=time.perf_counter()-tick;return result
    def info(self):return dict(backend='directed_interval_GPU_oriented_crossings_with_original_CPU_unknown_fallback',calls=self.calls,query_count=self.query_count,fallback_count=self.fallback_count,build_seconds=self.build_seconds,evaluation_seconds=self.evaluation_seconds,machine_guard=self.machine_guard,winding_guard=self.winding_guard,ray_retries=self.ray_retries,uses_existing_scene=True,reference_built=self._reference is not None)
def install():
    global REFERENCE
    import winding_only,gpu_geometry,corrected_closing
    if REFERENCE is not None:return
    REFERENCE=winding_only.CachedWindingSign
    old=gpu_geometry.GPUScene.__init__
    def init(self,*a,**kw):old(self,*a,**kw);register(self)
    gpu_geometry.GPUScene.__init__=init
    winding_only.CachedWindingSign=RayWinding;corrected_closing._operator.CachedWindingSign=RayWinding
