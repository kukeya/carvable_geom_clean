"""Profile only the three growth updates and gate their numerical outputs."""
import cProfile
import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
from ..core import SolverConfig, solve
from .runner import GOLD, ROOT, gpu_state
from .compare_mc import SeededContext
from .observers import NullObserver, save

MODEL = 'thingi10k_423069'


def digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.view('u1'))
    return h.hexdigest()


class Probe(NullObserver):
    debug = True

    def attach_trace(self, s):
        self.session = s
        self.records = []
        self.frame(0, s.mesh, None)
        original = s.profile_stage

        @contextmanager
        def measure(name):
            with original(name):
                if name == 'T_growth_kernel' and self.prof:
                    with self.prof:
                        yield
                else:
                    yield
        s.profile_stage = measure

    def begin_round(self, number):
        self.prof = cProfile.Profile() if self.dest.name == 'baseline' else None

    def frame(self, n, mesh, entry):
        if n and self.prof:
            self.prof.dump_stats(str(self.dest/f'r{n}.prof'))
        s = self.session
        arrays = dict(phi=s.phi,band=s.oracle.cache.values,v=mesh.vertices,f=mesh.faces,
                      dv=s.state.V,df=s.state.F)
        arrays.update({k:v for k,v in s.obs.items() if hasattr(v,'dtype') and not v.dtype.hasobject})
        hashes = {k:digest(v) for k,v in arrays.items()}
        assert hashes == self.reference[n]['hashes'], [k for k in hashes if hashes[k] != self.reference[n]['hashes'][k]]
        memory = {k:digest(getattr(s.memory,k)) for k in ('known','load','bad')}
        row = dict(hashes=hashes, memory=memory, counts=s.history[-1]['counts'])
        if self.dest.name != 'baseline':
            assert row == json.loads((self.dest.parent/'baseline'/'arrays.json').read_text())[n]
        self.records.append(row)
        save(self.dest/'arrays.json',self.records)
        print(n,'PASS',row['counts']['model_bad'],flush=True)


def main():
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir()
    ref = json.loads((ROOT/'carvable_geom_wt_collision/build/three.json').read_text())
    with open('/dev/shm/carvable_geom_gpu0.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(gpu_state(0),flush=True)
        with SeededContext(SolverConfig(),0,MODEL,'benchmark') as ctx:
            result=solve(ctx,GOLD/MODEL/'input/normalized.off',Probe(ctx,dest,ref),check_rounds=3)
            assert result['status']=='prefix_only' and len(ctx.profile.rows)==3
            save(dest/'timing.json',ctx.profile.report())


if __name__=='__main__':
    main()
