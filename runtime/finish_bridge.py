"""Legacy interchange is confined to the session's RAM filesystem."""
import gc
import sys
from pathlib import Path
from .context import read,digest
from .physical import physical_fields

def execute(ctx,checkpoint,accept,observer):
    ctx.audit['effective_runtime']={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    root=ctx.runtime
    sys.path[:0]=[str(root),str(root/'step0/src'),str(root/'orchestration')]
    from step0.prepare import prepare
    from fogas_trilinear_finish_clean import pipeline, verification, delivery
    from fogas_trilinear_finish_clean.reconstruction import FastFieldContext
    import cupy as cp
    ctx.rays.close()
    ctx.worker.close()
    ctx.session=None
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    out=ctx.root/'platform'
    print('Preparing Step-0',flush=True)
    prepare(ctx.model,checkpoint,out,ctx.source/'normalized.off')
    ctx.platform=out
    print('Step-0 complete',flush=True)
    real_verify=verification.verify
    invariants=verification.terminal_invariants
    export=delivery.export
    def verify(f,**kw):
        if f.radius!=ctx.config.tool.R or f.h!=ctx.config.v6_pitch_mm:
            raise ValueError('V6 geometry contract mismatch')
        ctx.audit['v6_radius_mm']=f.radius
        return accept(real_verify,f,**kw)
    def capture(folder,case,f,v):
        ctx.product=(folder,case,f,v,export)
        return {}
    verification.verify=verify
    verification.terminal_invariants=lambda *a,**kw:accept(invariants,*a,**kw)
    delivery.export=capture
    try:
        with ctx.profile.segment('session_cold_startup_s'):
            scratch=ctx.root/'finish_worker'
            scratch.mkdir()
            worker=FastFieldContext(scratch,python=sys.executable)
            ctx.audit['v6_python']=sys.executable
        with worker,physical_fields(ctx.config):
            result=pipeline.run(out/'manifest.json',ctx.model,ctx.root/'output'/'terminal',worker=worker)
        if result['tolerance_mm']!=ctx.config.tolerance_mm:raise ValueError('unexpected tolerance')
        return result
    finally:
        verification.verify=real_verify
        verification.terminal_invariants=invariants
        delivery.export=export
