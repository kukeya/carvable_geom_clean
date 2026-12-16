"""One tool and one GPU per isolated solver session, with transient release-format bridges on tmpfs."""
from contextlib import ExitStack
from pathlib import Path
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

from ..config import PACKAGE, SOLVER, SolverConfig
from .profiler import SyncProfiler
from .closing_worker import ClosingWorker
from .optix import SessionRays

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):
            h.update(buf)
    return h.hexdigest()

def guard():
    if shutil.disk_usage(PACKAGE).free < 30 * 2**30 or shutil.disk_usage('/dev/shm').free < 3 * 2**30:
        raise OSError('storage guard')

def read(p):
    return json.loads(p.read_text())

def put(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def load_runtime(cfg):
    import sys
    sys.path[:0]=[str(SOLVER),str(PACKAGE/'build/lib')]
    import cg_native
    if cg_native.ROOT!=PACKAGE:
        raise ImportError('foreign native loader')
    cg_native.configure(cfg.defaults())
    cg_native.operators()
    return cg_native


class RuntimeContext:
    def __init__(self,config,device,model,mode):
        self.config=config
        self.device=device
        self.model=model
        self.mode=mode
        self.stack=ExitStack()
        self.rays=SessionRays()
        self.history=[]
        self.audit={'config':config.contract(),'config_sha256':config.config_sha256(),
                    'model':model,'device':device,'mode':mode}
    def __enter__(self):
        try:
            self.prepare()
            return self
        except BaseException:
            self.stack.close()
            raise

    def prepare(self):
        guard()
        root=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='cg_',dir='/dev/shm')))
        self.root=root
        self.runtime=SOLVER
        self.run=root/'run'
        self.run.mkdir()
        self.source=root/'input'
        self.growth=self.run/'growth'/self.model
        self.cache=root/'cache'
        self.cache.mkdir()
        # No inherited FOGAS override, including warm/replay manifests or alternate runtimes.
        for name in tuple(os.environ):
            if name.startswith(('FOGAS_','BATCH200_')):os.environ.pop(name)
        os.environ.update(CUDA_VISIBLE_DEVICES=str(self.device),FOGAS_RUN_DIR=str(self.run),
            FOGAS_GROWTH_CODE_CACHE=str(self.cache),CUDA_CACHE_PATH=str(self.cache/'cuda'),
            XDG_CACHE_HOME=str(self.cache/'xdg'),CUPY_CACHE_DIR=str(self.cache/'cupy'),
            NUMBA_CACHE_DIR=str(self.cache/'numba'),TMPDIR=str(root),TMP=str(root),TEMP=str(root),
            PYTHONDONTWRITEBYTECODE='1',FOGAS_FINISH_CACHE=str(self.cache/'native'),FOGAS_FVDB_CACHE_DIR=str(self.cache/'fvdb'))
        tempfile.tempdir=str(root)
        import torch,cupy as cp
        if (sys.version_info[:2]!=(3,11) or torch.__version__!='2.11.0+cu128'
            or torch.version.cuda!='12.8' or cp.cuda.runtime.runtimeGetVersion()!=12080
            or cp.cuda.nvrtc.getVersion()!=(12,8)):
            raise RuntimeError('Use the isolated Python 3.11 / PyTorch 2.11.0 / CUDA 12.8 environment')
        self.profile=SyncProfiler()
        with self.profile.segment('session_cold_startup_s'):
            native=load_runtime(self.config)
            os.environ['FOGAS_REPO_ROOT']=str(self.runtime)
            os.environ['PYTHONPATH']=os.pathsep.join([str(SOLVER),str(native.LIB)])
            self.audit['python']=sys.executable
            self.audit['native']={p.name:digest(p)for p in native.LIB.glob('*.so')}
            self.audit.update(gpu_name=torch.cuda.get_device_name(0),torch=torch.__version__,
                              runtime_manifest=digest(native.EXTENSION))
            self.worker=ClosingWorker(self.runtime,self.config,self.device,self.cache)
            self.stack.callback(self.worker.close)
            self.audit['worker']=self.worker.ready
            self.stack.callback(self.rays.close)

    def initialize_geometry(self,mesh):
        # The frozen seed builder consumes an oriented normalized OFF in its own import namespace.
        settings=self.root/'tool_settings.json'
        put(settings,self.config.defaults())
        subprocess.run([sys.executable,'-Bu',str(self.runtime/'input/from_mesh.py'),'--mesh',str(mesh),
            '--settings',str(settings),'--model',self.model,'--gpu',str(self.device),'--output',str(self.source)],cwd=self.runtime,check=True)
        self.audit['input_sha256']=digest(mesh)
        import numpy as np
        folder=self.source/'seed'
        report=read(folder/'COMPLETE.json')
        assert abs(report['radius']-self.config.radius)<1e-12
        self.worker.bind(np.load(folder/'exact_nodal256/signed_D256.npy',mmap_mode='r'))
        return folder

    def evolve(self,initial,observer):
        from .growth_bridge import run
        return run(self,initial,observer)

    def finish(self,state,accept,observer):
        from .finish_bridge import execute
        return execute(self,state,accept,observer)

    def __exit__(self,*errors):
        self.stack.close()
