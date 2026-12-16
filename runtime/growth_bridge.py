"""Bind the real LocalizedSession. Keep its gate, detector, source graph and operators intact."""
import gc
import json
import os
from pathlib import Path
import runpy
import sys
from .context import guard,put,read,digest

def run(ctx,seed,observer):
    cfg=ctx.config
    root=ctx.runtime
    sys.path[:0]=[str(root/'growth'/d) for d in ('session','spatial','evolution','gate')]+[str(root)]
    from localized_session import LocalizedSession as Session
    from acceptance import counts
    import cg_native
    import numpy as np
    clock=ctx.profile
    start_load=Session.load
    start_grow=Session.grow
    start_install=Session.install
    # Keep the original decision loop. Save only the content needed by the temporal gate.
    def record(self,stage,seconds,**data):
        self.event+=1
        self.history.append(dict(event=self.event,round=self.round,stage=stage,counts=counts(self.obs),**data))
        if self.round==0:
            ctx.audit['initial_counts']=counts(self.obs)
    def install(self,client):
        import solid_backend
        if hasattr(ctx,"palette"):
            import complete_observe,cupy
            complete_observe.session_axes=cupy.from_dlpack(ctx.palette)
        ctx.rays.attach(solid_backend)
        start_install(self,client)
        self.solver.dump=lambda *args,**kw:None
        self.status=lambda *args,**kw:None
        self.dump=lambda *args,**kw:None
    def load(self):
        with clock.segment('seed_build_s'):
            start_load(self)
        self.profile_stage=clock.stage
        from tool_geometry import ToolGeometry
        axes=ToolGeometry().directions
        assert len(axes)==cfg.axes and self.cfg['direction_binary_sha256']==cfg.direction_sha256
        assert self.cfg['tool']['radius_mm']==cfg.tool.R and self.cfg['tool_length_mm']==cfg.tool.L
        assert self.cfg['kernel_policy']['ell_mm']==cfg.kernel_width_mm and self.cfg['sampling_count']==cfg.samples
        ctx.audit['effective_growth']=self.cfg
        ctx.session=self
        ctx.history=self.history
        if hasattr(observer,'attach_trace'):
            with clock.segment('io_and_debug_s'):
                observer.attach_trace(self)
        import complete_observe
        from functools import wraps
        def timed(obj,key,label):
            fn=getattr(obj,key)
            @wraps(fn)
            def call(*a,**kw):
                with clock.stage(label):
                    return fn(*a,**kw)
            setattr(obj,key,call)
        timed(self,'observe','T_collision_optix')
        timed(complete_observe,'extract_C','T_meshing')
        timed(complete_observe,'sample_mesh','T_meshing')
        timed(self.solver.LocalJetCache,'geometry','T_meshing')
        timed(self.solver,'close_proposal','T_closing')
        # Exactly two calls per round, each a full fVDB surface extraction.
        untimed=ctx.worker.extract
        timed(ctx.worker,'extract','T_meshing')
        ctx.uninstrumented_extract=untimed
        if getattr(ctx,'warming',False):
            # Exercise the normal growth operator even for a fully accessible toy.
            self.args.limit=1
            self.end=1
            if self.model_clear():
                self.grow()

    def grow(self,*args,**kwargs):
        guard()
        if hasattr(observer,'begin_round'):
            with clock.segment('io_and_debug_s'):
                observer.begin_round(self.round+1)
        with clock.wall():
            start_grow(self,*args,**kwargs)
        elapsed=clock.rounds[-1]
        entry=self.history[-1]
        entry['seconds']=elapsed
        if ctx.check_rounds is not None and self.round>=ctx.check_rounds:
            self.end=self.round
        if getattr(ctx,'warming',False):self.end=self.round
        if observer.debug:
            with clock.segment('io_and_debug_s'):
                observer.frame(self.round,self.mesh,entry)
    def stop(self,status):
        ctx.audit['growth_status']=status
    Session.load,Session.install,Session.grow,Session.save,Session.stop=load,install,grow,record,stop
    cg_native.closing_worker=ctx.worker
    entry=root/'growth/gate/entry.py'
    old=sys.argv
    sys.argv=[str(entry),'plane','--model',ctx.model,'--gpu',str(ctx.device),'--closing-gpu',str(ctx.device),
              '--source-work',str(seed.parent),'--limit',str(cfg.growth_limit),'--fresh']
    try:
        runpy.run_path(str(entry),run_name='__main__')
    finally:
        sys.argv=old
        cg_native.closing_worker=None
        if hasattr(ctx,"uninstrumented_extract"):
            ctx.worker.extract=ctx.uninstrumented_extract
    s=ctx.session
    ctx.history=s.history
    ctx.audit.update(growth_rounds=s.round,worker_requests=ctx.worker.requests,worker_memory=ctx.worker.residency,
                     optix_pipeline_builds=ctx.rays.builds,geometry_refreshes=ctx.rays.refreshes-getattr(ctx,'initial_refreshes',0),
                     closing_cap_mm=getattr(ctx.worker,'cap_mm',None))
    if s.round!=len(clock.rounds) or ctx.worker.requests!=s.round:
        raise RuntimeError('growth accounting mismatch')
    if ctx.check_rounds is not None:
        return s.history[-1]
    # Only the terminal handoff needs the release codec. No .ply/view history is emitted.
    with clock.stage('T_step0'):
        r=s.history[-1]
        row=dict(round=s.round,unreachable=int(s.obs['unreachable_mask'].sum()),unknown=int(s.obs['uncertain_mask'].sum()))
        meta=dict(config=s.cfg,rows=[row],observation_report=r)
        s.store.done[s.event]={'round':s.event}
        s.store.commit(s.event,s.state,s.oracle,s.phi,s.memory,s.obs,meta)
        checkpoint=s.store.latest_path()
        if ctx.mode=='release':
            import shutil
            shutil.copyfile(checkpoint,ctx.root/'handoff.json')
    return checkpoint
