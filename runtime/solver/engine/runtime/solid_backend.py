"""Isolated complete triangle/solid-tool detector on the accepted C256 proxy."""
import cg_native as _cg
import bootstrap
from bootstrap import HERE
import time
import numpy as np
import cupy as cp
from gpu_geometry import _bvh, collision_boxes
from tool_geometry import ToolGeometry
from optix_backend import OptixScene


class SolidScene:
    def __init__(self, vertices, faces, leaf_size=8):
        started = time.perf_counter()
        self.vertices = np.ascontiguousarray(vertices, np.float64)
        self.faces = np.ascontiguousarray(faces, np.int32)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all():
            raise ValueError('finite N3 geometry required')
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or not len(self.faces) or self.faces.min()<0 or self.faces.max()>=len(self.vertices):
            raise ValueError('nonempty valid triangles required')
        triangles = self.vertices[self.faces]
        order, tree, self.max_depth = _bvh(triangles, leaf_size)
        if self.max_depth >= 60: raise ValueError('BVH stack overflow')
        inverse = np.empty(len(order), np.int32); inverse[order] = np.arange(len(order))
        ordered = triangles[order]
        self.arrays = [cp.asarray(np.ascontiguousarray(x)) for x in [ordered, order, *tree.values()]]
        self.inverse = cp.asarray(inverse)
        tool = ToolGeometry(); self.metadata = tool.metadata()
        self.R = self.metadata['shaft_radius_model']; self.L = self.metadata['tool_length_model']
        self.H = self.metadata['holder_outer_radius_mm']*self.metadata['scale']
        self.guard = 4096*np.finfo(float).eps*max(1.,float(np.abs(self.vertices).max()),self.H,self.L)
        # The extra margin only increases the set reaching double precision.
        extent = max(1., float(np.abs(self.vertices).max()), self.R, self.L, self.H)
        if extent <= 1.e10:
            self.boxes = (cp.asarray(collision_boxes(tree['lows'], tree['highs'])),
                          cp.asarray(collision_boxes(ordered.min(1), ordered.max(1))))
            pad = max(.001 * tool.scale, 256 * np.finfo(np.float32).eps * extent)
            self.margin = np.nextafter(np.float32(self.guard + pad), np.float32(np.inf))
        else:
            self.boxes = (cp.empty(1, cp.float32),) * 2
            self.margin = np.float32(0)
        self.kernel = _cg.kernel('solid', 'solid_query')
        t = time.perf_counter(); self.kernel.compile(); self.compile_seconds = time.perf_counter()-t
        cp.cuda.get_current_stream().synchronize()
        self.build_seconds = time.perf_counter()-started
        self.calls = 0; self.wall_seconds = 0.; self.kernel_seconds = 0.

    def query(self, centres, axes, hit_faces=None):
        started=time.perf_counter()
        q=np.ascontiguousarray(centres,np.float64); d=np.ascontiguousarray(axes,np.float64)
        if q.ndim!=2 or q.shape[1]!=3 or d.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(d).all() or np.any(np.linalg.norm(d,axis=1)==0):
            raise ValueError('finite matching centres and nonzero axes required')
        n=len(q); direct=hit_faces is not None
        hit=np.full(n,-1,np.int32) if hit_faces is None else np.ascontiguousarray(hit_faces,np.int32)
        if hit.shape!=(n,) or np.any(hit>=len(self.faces)) or np.any(hit<-1): raise ValueError('invalid hit faces')
        out=[cp.empty(n,cp.int32),cp.empty(n,cp.int32),cp.empty(n,cp.int32),cp.empty((n,3),cp.float64),cp.empty(n,cp.float64),cp.empty(n,cp.int32),cp.empty(n,cp.int32)]
        a,b=cp.cuda.Event(),cp.cuda.Event();a.record()
        if n:
            self.kernel(((n+127)//128,), (128,), (
                *self.arrays, cp.asarray(q), cp.asarray(d), cp.asarray(hit),
                self.inverse, *self.boxes, self.margin, np.int32(n), np.int32(direct),
                np.float64(self.R), np.float64(self.L), np.float64(self.H),
                np.float64(self.guard), *out))
        b.record();b.synchronize();self.kernel_seconds+=cp.cuda.get_elapsed_time(a,b)/1000
        result=dict(zip(['status','face','component','witness','depth','node_visits','triangle_tests'],[cp.asnumpy(x) for x in out]))
        result['clear']=result['status']==0; result['unknown']=result['status']==2
        self.calls+=1;self.wall_seconds+=time.perf_counter()-started
        return result


class HybridScene:
    broad_limit = 32768

    def __init__(self, vertices, faces):
        t=time.perf_counter(); self.solid=SolidScene(vertices,faces)
        tool=ToolGeometry(); self.axes,self.offsets=tool.axes_offsets()
        self.optix=OptixScene(vertices,faces,self.offsets,self.axes)
        self.build_seconds=time.perf_counter()-t
        self.full_queries=0;self.ray_pass_full_fail=0;self.hit_verification_fail=0
        self.wall_seconds=0.;self.calls=0
        self.verify_seconds=0.;self.full_seconds=0.;self.optix_seconds=0.
        self.profiles=[]

    def query(self, centres, choices):
        t=time.perf_counter();q=np.ascontiguousarray(centres,np.float64);c=np.asarray(choices,np.int32)
        n=len(q)
        result=dict(status=np.zeros(n,np.int32),face=np.full(n,-1,np.int32),component=np.full(n,-1,np.int32),
                    witness=np.zeros((n,3)),depth=np.zeros(n),node_visits=np.zeros(n,np.int32),triangle_tests=np.zeros(n,np.int32))
        sparse_clear = np.empty(n, dtype=bool)
        for start in range(0, n, self.broad_limit):
            chunk = slice(start, start + self.broad_limit)
            tick = time.perf_counter()
            sparse = self.optix.query(q[chunk], c[chunk])
            self.optix_seconds += time.perf_counter() - tick
            sparse_clear[chunk] = sparse['direction_clear']
            local = np.flatnonzero(~sparse_clear[chunk])
            if not len(local):
                continue
            hits = start + local
            tick = time.perf_counter()
            verified = self.solid.query(q[hits], self.axes[c[hits]],
                                        sparse['records']['primitive'][local])
            self.verify_seconds += time.perf_counter() - tick
            for key in result:
                result[key][hits] = verified[key]
            self.hit_verification_fail += int((verified['status'] != 1).sum())
        # Only a confirmed collision can bypass the complete FP64 test.
        # Stable compaction across chunk boundaries retains the original order.
        active=np.flatnonzero(result['status']!=1)
        if len(active):
            start=time.perf_counter()
            full=self.solid.query(q[active],self.axes[c[active]])
            self.full_seconds+=time.perf_counter()-start
            self.profiles.append(dict(n=len(active),seconds=time.perf_counter()-start,nodes=int(full['node_visits'].sum()),max_nodes=int(full['node_visits'].max()),triangles=int(full['triangle_tests'].sum()),max_triangles=int(full['triangle_tests'].max())))
            for k in result: result[k][active]=full[k]
            self.full_queries+=len(active)
            self.ray_pass_full_fail+=int(((full['status']==1)&sparse_clear[active]).sum())
        result['clear']=result['status']==0;result['unknown']=result['status']==2
        result['sparse_clear']=sparse_clear
        self.calls+=1;self.wall_seconds+=time.perf_counter()-t
        return result

    def close(self):self.optix.close()
