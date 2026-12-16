"""Reuse the CMake-built PyTorch extension's OptiX pipeline and buffers."""
import ctypes as ct

class SessionRays:
    def __init__(self):
        self.scene=None
        self.builds=0
        self.refreshes=0

    def attach(self,backend):
        import numpy as np
        original=backend.OptixScene
        def scene(v,f,offsets,axes):
            if self.scene is None:
                self.scene=original(v,f,offsets,axes)
                self.release=self.scene.close
                self.scene.close=lambda:None
                self.builds+=1
                return self.scene
            s=self.scene
            if not np.array_equal(axes,s.axes) or not np.array_equal(offsets,s.offsets):
                raise RuntimeError('tool changed in session')
            s.vertices=np.ascontiguousarray(v,np.float32)
            s.faces=np.ascontiguousarray(f,np.uint32)
            op=s.lib.refresh_geometry
            op.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int]
            op.restype=ct.c_int
            if op(s.handle,s.vertices.ctypes.data,len(v),s.faces.ctypes.data,len(f)):
                raise RuntimeError(s.lib.fogas_error().decode())
            self.refreshes+=1
            return s
        backend.OptixScene=scene

    def close(self):
        if self.scene is not None:
            self.release()
            self.scene=None
