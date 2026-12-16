from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(os.environ.get('FOGAS_CASE_DIR',str(ROOT/'runs/_validation')))
FAST=ROOT/'deps/fast'
LEGACY=ROOT/'deps/legacy'
BALL=ROOT/'deps/ball'
PUB=Path(os.environ.get('FOGAS_CASE_REPORT',str(ROOT/'report/_validation')))
SEED=HERE/'seed'
THREADS = 4

def setup(cache):
 os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
 os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']=os.environ.get('CG_DIAG_OMP','2');os.environ['NUMBA_NUM_THREADS']=str(THREADS)
 cache=Path(os.environ.get('FOGAS_GROWTH_CODE_CACHE',str(HERE/'cache')))
 for key,sub in [('NUMBA_CACHE_DIR','numba'),('CUPY_CACHE_DIR','cupy'),('MPLCONFIGDIR','matplotlib')]:os.environ[key]=str(cache/sub)
 for p in [FAST,FAST/'.deps',FAST/'source_snapshot',FAST/'comparison_20261015',FAST/'consistent_curvature_20261015',LEGACY,BALL]:
  if str(p) not in sys.path:sys.path.append(str(p))
 import numba;numba.set_num_threads(THREADS)
