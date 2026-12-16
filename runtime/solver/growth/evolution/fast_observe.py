import time
import numpy as np
def install(original,out):
    import complete_observe
    import lazy_search,sampler_fast
    from thin_store import CONTEXT
    complete_observe.search=lazy_search.search;complete_observe.sample_mesh=sampler_fast.sample_mesh
    tick=time.perf_counter();complete_observe.candidate_order(np.zeros((32,3)),np.zeros((32,3)),CONTEXT['axes']);priority=time.perf_counter()-tick
    # Explicit initialization, reported in the command wall clock. Compile the
    # scalar field signatures on a tiny synthetic grid, without any model query.
    from flow_flat import advance_cumulative
    from gpu_region_memory import extend16
    tick=time.perf_counter();phi=np.zeros((8,8,8),np.float32)
    for dtype in [np.float32,np.float64]:advance_cumulative(phi,phi,np.zeros(phi.shape,dtype),2/7,5.625e-6,1/30,.25,True,.25)
    field_compile=time.perf_counter()-tick;tick=time.perf_counter();extend16(phi,phi,phi,phi,np.zeros(phi.shape,bool),2/7,8/7,.45*(2/7)/np.sqrt(3));gpu_compile=time.perf_counter()-tick
    original.dump(out/'warmup.json',dict(direction_priority_seconds=priority,field_compile_seconds=field_compile,gpu_memory_compile_seconds=gpu_compile,scope='Tiny synthetic arrays for initialization only; no geometry or collision query. All costs included in command wall clock.',numba_threads=8,coverage_audit=False,all401_axes_preserved=True))
