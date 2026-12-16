"""Synchronized exclusive scopes and independently measured model / round walls."""
import time
import math
from dataclasses import dataclass, asdict
from contextlib import contextmanager

TOP=('T_init','T_growth_total','T_step0','T_finishing','T_internal_verify')
PARTS=('T_collision_optix','T_growth_kernel','T_closing','T_meshing')
ALIASES={'seed_build_s':'T_init','growth_total_s':'T_growth_total',
         'io_and_debug_s':'io_and_eval_s','acceptance_s':'T_internal_verify',
         'step0_and_v6_s':'T_finishing'}

@dataclass(frozen=True)
class TimingReport:
    totals: dict
    rounds: list
    top_residual: float
    top_ratio: float
    growth_ratio: float
    top_status: str
    growth_status: str

    @classmethod
    def build(cls, model, phases, rounds):
        t=dict(phases)
        t['T_model_total']=model
        growth=t['T_growth_total']=math.fsum(r['round_total'] for r in rounds)
        for k in PARTS:
            t[k]=math.fsum(r[k] for r in rounds)
        t['T_growth_unaccounted']=growth-math.fsum(t[k] for k in PARTS)
        residual=model-math.fsum(t[k] for k in TOP)
        a=abs(residual)/model if model>0 else 1.
        b=abs(t['T_growth_unaccounted'])/growth if growth>0 else 0.
        return cls(t,rounds.copy(),residual,a,b,'PASS' if a<.01 else 'WARN','PASS' if b<.03 else 'WARN')

class SyncProfiler:
    def __init__(self,sync=None,*,device=None,enable_nvtx=False):
        import torch
        self.sync=sync or (lambda:torch.cuda.synchronize(device))
        self.nvtx=torch.cuda.nvtx if enable_nvtx else None
        self.times=dict.fromkeys((*TOP,*PARTS,'session_cold_startup_s','io_and_eval_s'),0.)
        self.active=None
        self.rows=[]
        self.rounds=[]
        self.model_wall=0.

    def stamp(self):
        self.sync()
        t=time.perf_counter()
        self.sync()
        return t

    @contextmanager
    def stage(self,name):
        key=ALIASES.get(name,name)
        if key not in self.times:raise KeyError(name)
        if self.nvtx:self.nvtx.range_push(key)
        start=self.stamp()
        parent=self.active
        if parent:self.times[parent]+=start-self.start
        self.active=key
        self.start=start
        try:
            yield
        finally:
            stop=self.stamp()
            self.times[key]+=stop-self.start
            self.active=parent
            self.start=stop
            if self.nvtx:self.nvtx.range_pop()

    segment=stage

    @contextmanager
    def wall(self,model=False):
        name='T_model_total' if model else 'round_total'
        if self.nvtx:self.nvtx.range_push(name)
        prior=self.times.copy()
        begin=self.stamp()
        try:
            yield
        finally:
            end=self.stamp()
            if self.nvtx:self.nvtx.range_pop()
            wall=end-begin-(self.times['io_and_eval_s']-prior['io_and_eval_s'])
            if model:self.model_wall=wall
            else:
                row={k:self.times[k]-prior[k] for k in PARTS}
                row['T_growth_unaccounted']=wall-math.fsum(row.values())
                row.update(round=len(self.rows)+1,round_total=wall)
                self.rows.append(row)
                self.rounds.append(wall)

    def report(self):
        if self.active:raise RuntimeError('timing still active')
        report=TimingReport.build(self.model_wall,self.times,self.rows)
        t=report.totals
        return dict(t,rounds_s=self.rounds.copy(),solver_s=self.model_wall,
                    timing=asdict(report),seed_build_s=t['T_init'],growth_total_s=t['T_growth_total'],
                    step0_and_v6_s=t['T_step0']+t['T_finishing'],acceptance_s=t['T_internal_verify'],
                    io_and_debug_s=t['io_and_eval_s'])
