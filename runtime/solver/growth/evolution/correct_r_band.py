"""True source-triangle distances on the only band that can contain D=0.

fVDB stays responsible for sparse storage, both redistance calls and MC. This
module corrects the R-offset values; it does not reinterpret fVDB as an exactSDF.
"""
import cg_native as _cg
import importlib.util,time,sys,os
from pathlib import Path
import numpy as np
import cupy as cp
import torch
HERE=Path(__file__).resolve().parent;ROOT=Path(os.environ.get('FOGAS_REPO_ROOT',str(Path(__file__).resolve().parents[2])))
GPU_MODULE=None
CLEANUP=None
def repair(grid,raw,offset,coords,R,h,source_vertices,source_faces):
    global GPU_MODULE
    started=time.perf_counter()
    if R<=np.sqrt(3)*h:raise ValueError('This outer-only correction requires R larger than a cell diagonal')
    p=ROOT/'engine/runtime/gpu_geometry.py'
    if GPU_MODULE is None:
        spec=importlib.util.spec_from_file_location('closing_repair_gpu_geometry',p);mod=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=mod;spec.loader.exec_module(mod);GPU_MODULE=mod
    mod=GPU_MODULE
    scene=mod.GPUScene(source_vertices,source_faces)
    kernel=_cg.kernel('repair_offset', 'repair_offset');kernel.compile()
    setup=time.perf_counter()-started;tick=time.perf_counter();torch.cuda.synchronize()
    xyz=cp.ascontiguousarray(cp.from_dlpack(coords),dtype=cp.int32)
    raw_cp=cp.from_dlpack(raw.contiguous());prior=cp.from_dlpack(offset.contiguous());out=cp.empty_like(prior);status=cp.empty(len(raw),cp.uint8)
    cap=R+np.sqrt(3)*h+32*np.finfo(np.float32).eps
    kernel(((len(raw)+127)//128,),(128,),(xyz,raw_cp,prior,np.int32(len(raw)),np.float64(h),np.float64(R),np.float64(cap),*scene.arrays,out,status))
    cp.cuda.get_current_stream().synchronize()
    # A compact uint8 diagnostic readback avoids the optional CUB reduction
    # backend; the actual field stays on-device through Torch/CuPy DLPack.
    status_host=cp.asnumpy(status);bad_host=np.flatnonzero(status_host==3);bad=cp.asarray(bad_host)
    if len(bad):
        ind=cp.asnumpy(xyz[bad]);points=-1+ind*h;dist=np.sqrt(scene.query_squared_distance(points));out[bad]=cp.asarray((dist-R)/h,dtype=cp.float32)
    result=torch.from_dlpack(out)
    counts={str(k):int(np.count_nonzero(status_host==k))for k in range(4)}
    return result,dict(method='Source MC triangle BVH distance minus physical R on outer R+sqrt3h band; fVDB interior retained',
        cap_mm=cap*30,source_vertices=len(source_vertices),source_faces=len(source_faces),counts=counts,
        setup_seconds=setup,distance_seconds=time.perf_counter()-tick,seconds=time.perf_counter()-started,
        source_field_is_not_globally_exact_SDF=True,global_D0_boolean_restored=False)

def repair_from_fvdb(grid,raw_values,source_redistanced,coords,R,h):
    """Optional persistent-worker hook, after source redistance and before minD0.

    raw_values/source_redistanced use voxel-distance units as fVDB expects;
    R/h are physical model units. Original fVDB remains the default caller path.
    """
    global CLEANUP
    started=time.perf_counter()
    import trimesh
    if CLEANUP is None:
        path=ROOT/'engine/runtime/exact_cleanup.py'
        spec=importlib.util.spec_from_file_location('closing_repair_exact_cleanup',path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);CLEANUP=module.clean
    dv,df,_=grid.marching_cubes(raw_values)
    V=dv.cpu().numpy().astype(float)*h-1;F=df.cpu().numpy().astype(np.int64)
    mesh=trimesh.Trimesh(V,F,process=False)
    if mesh.volume<0:mesh.invert()
    mesh,cleanup=CLEANUP(mesh)
    value,info=repair(grid,raw_values,source_redistanced-R/h,coords,R,h,mesh.vertices,mesh.faces)
    info.update(source_mesh_cleanup=cleanup,with_source_extraction_seconds=time.perf_counter()-started,
        enabled=True,default_enabled=False,source_redistance_skipped=False)
    return value,info
