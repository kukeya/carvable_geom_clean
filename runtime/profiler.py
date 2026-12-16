"""Mutually exclusive times. An inner scope pauses its parent."""
from contextlib import contextmanager
import time

class SyncProfiler:
    phases=('session_cold_startup_s','seed_build_s','growth_total_s',
            'step0_and_v6_s','acceptance_s','io_and_debug_s')

    def __init__(self, sync=None):
        if sync is None:
            import torch
            sync=torch.cuda.synchronize
        self.sync=sync
        self.times=dict.fromkeys(self.phases,0.)
        self.rounds=[]
        self.active=None

    def stamp(self):
        self.sync()
        return time.perf_counter()

    @contextmanager
    def segment(self,key):
        if key not in self.times:
            raise KeyError(key)
        at=self.stamp()
        parent=self.active
        if parent:
            self.times[parent]+=at-self.start
        self.active=key
        self.start=at
        try:
            yield
        finally:
            at=self.stamp()
            self.times[key]+=at-self.start
            self.active=parent
            self.start=at

    def report(self):
        if self.active:
            raise RuntimeError('timing still active')
        return dict(self.times,rounds_s=list(self.rounds),
                    solver_s=sum(self.times[k]for k in self.phases[1:-1]))
