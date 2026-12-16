"""Exact input-compatible material union with parallel audit and binary output.

The corefinement operands retain the original OFF parsing and object order.
Only exact self-intersection auditing is parallelized, and the consumer's
float64 vertex/int64 face buffers are transmitted without ASCII re-parsing.
The existing independent rounded-mesh audit is retained without alteration.
"""
import cg_native as _cg
from pathlib import Path
import json
import os
import subprocess
import time
import numpy as np
from native_geometry import _arrays, _memfd_create, audit_mesh
from _native_geometry import legacy_off_text

HERE=Path(__file__).resolve().parent


class InitialUnion:
    def __init__(self,initial_vertices,initial_faces):
        self._initial_off=legacy_off_text(*_arrays(initial_vertices,initial_faces)).encode('ascii')

    def union(self,vertices,faces,*,parallel=True,threads=8,**kwargs):
        if not parallel or threads!=8:
            raise ValueError('accelerated union uses an explicit eight-thread audit budget')
        if kwargs:
            raise TypeError('unsupported union controls '+str(sorted(kwargs)))
        started=time.perf_counter()
        proposal=legacy_off_text(*_arrays(vertices,faces)).encode('ascii')
        descriptors=[]
        try:
            for name in ['initial','proposal','binary_result']:
                descriptors.append(_memfd_create('closing_union_accel_'+name))
            for fd,data in zip(descriptors[:2],[self._initial_off,proposal]):
                with os.fdopen(os.dup(fd),'wb') as stream:stream.write(data)
                os.lseek(fd,0,os.SEEK_SET)
            begin=time.perf_counter()
            result=subprocess.run([str(_cg.BIN/'union_profile')]+['/proc/self/fd/%d'%fd for fd in descriptors]+['parallel','binary'],pass_fds=tuple(descriptors),capture_output=True,text=True,timeout=600)
            binary_seconds=time.perf_counter()-begin
            if result.returncode:
                raise RuntimeError('accelerated exact union failed '+str(result.returncode)+' '+result.stderr[-1500:])
            os.lseek(descriptors[2],0,os.SEEK_SET)
            with os.fdopen(os.dup(descriptors[2]),'rb') as stream:output=stream.read()
        finally:
            for fd in descriptors:os.close(fd)
        parse_started=time.perf_counter()
        if len(output)<16:raise RuntimeError('truncated exact union binary header')
        nv,nf=(int(x) for x in np.frombuffer(output,dtype=np.uint64,count=2))
        if not nv or not nf or len(output)!=16+24*(nv+nf):
            raise RuntimeError('invalid exact union binary buffer size')
        v=np.frombuffer(output,dtype=np.float64,count=3*nv,offset=16).reshape(-1,3).copy()
        f=np.frombuffer(output,dtype=np.int64,count=3*nf,offset=16+24*nv).reshape(-1,3).copy()
        parse_seconds=time.perf_counter()-parse_started
        audit_started=time.perf_counter();audit=audit_mesh(v,f,parallel=True,threads=8)
        if not audit['closed'] or audit['self_intersection'] or not audit['outward'] or not audit['valid_polygon_mesh']:
            raise RuntimeError('rounded float64 accelerated union failed geometry audit '+str(audit))
        report=dict(json.loads(result.stdout),backend='parallel_exact_binary_memfd',
            input_semantics='unchanged cached %.17g OFF inputs parsed by CGAL EPECK',
            output_semantics='unchanged CGAL to_double values and face indices transmitted as native float64/int64',
            mesh_file_io=False,anonymous_memfd_meshes=3,initial_text_cached=True,
            accelerated_binary_seconds=binary_seconds,output_parse_seconds=parse_seconds,
            rounded_audit_seconds=time.perf_counter()-audit_started,audit=audit,float64_audit=audit,
            parallel_audits=True,audit_threads=8,seconds=time.perf_counter()-started)
        return v,f,report
