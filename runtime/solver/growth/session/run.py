"""Independent one-worker entry for field-based growth and finishing."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLEA = ROOT / 'growth/evolution'
FROZEN = ROOT / 'engine'
PUBLIC = Path(os.environ['FOGAS_RUN_DIR'])/'growth'
PUBLIC.mkdir(parents=True,exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('case', choices=['plane'])
parser.add_argument('--gpu', default='0')
parser.add_argument('--closing-gpu')
budgets=parser.add_mutually_exclusive_group()
budgets.add_argument('--limit', type=int, help='Absolute main growth round limit, default 200')
budgets.add_argument('--rounds', type=int, help='Relative growth budget for a checkpoint diagnostic')
parser.add_argument('--campaign', help='Independent subdirectory for a batch')
parser.add_argument('--replay-finish', action='store_true', help='Replay saved finishing checkpoint for paired diagnostics')
parser.add_argument('--fresh', action='store_true')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--local-finish-sampling', action='store_true',help='Retain or transport existing sites and locally replenish finishing edits')
parser.add_argument('--output-name', help='Private run directory name')
parser.add_argument('--model', help='Gallery model ID for another model using the ordinary floor protocol')
parser.add_argument('--checkpoint-round', type=int, help='Saved main round to load')
parser.add_argument('--source', type=Path, help='Directory containing the source checkpoint history')
parser.add_argument('--source-work', type=Path, help='Original worker directory holding seed and input.json')
args = parser.parse_args()
if (args.rounds is not None and args.rounds < 0) or (args.fresh and args.resume):
    parser.error('Nonnegative growth budget and one starting-state option required')
if args.limit is not None and not 0<=args.limit<=200:
    parser.error('Absolute main round limit must be 0..200')
if not args.rounds and args.limit is None and args.rounds is None:
    args.limit=200
if args.campaign:
    child=PUBLIC/args.campaign
    if child.parent!=PUBLIC or child.name in {'.','..'}:
        parser.error('Expected one campaign directory name')
    PUBLIC=child

model = args.model
if not model:parser.error('--model is required')
if args.model and model!='reference_dragon' and (not model.startswith('thingi10k_') or not model[len('thingi10k_'):].isdigit()):
    parser.error('Expected a thingi10k model ID')
if args.model and args.case=='flea':
    parser.error('Independent plane metadata currently belongs to the Flea setup')
args.checkpoint_round = args.checkpoint_round if args.checkpoint_round is not None else (43 if args.case=='flea' else 70)
domain = True
primary = PUBLIC / model
source = args.source.resolve() if args.source else primary
if args.source_work is None:
    parser.error('--source-work is required')
source_work = args.source_work.resolve()
input_info = json.loads((source_work/'input.json').read_text())
seed = (source_work/'seed').resolve()
out = PUBLIC / (args.output_name or args.model or args.case)
if out.parent != PUBLIC or out.name in {'.', '..'}:
    parser.error('Output name must be one private directory name')
work = out / 'work'
work.mkdir(parents=True, exist_ok=True)
import fcntl
lock = (out/'worker.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
if args.resume and (out/'case.json').exists():
    prior_local=json.loads((out/'case.json').read_text()).get('local_finish_sampling',False)
    if args.local_finish_sampling and not prior_local:
        parser.error('Use a new output directory to change the observation protocol')
    args.local_finish_sampling=prior_local
if args.resume and (out/'final.json').exists():
    last=json.loads((out/'final.json').read_text())
    if last.get('status')=='MODEL_SURFACE_QUERY_CLEAR':
        parser.error('This saved workpiece has reached the stopping criterion')
if not args.resume and (out/'progress.json').exists():
    parser.error('This private trajectory already exists. Use --resume.')
os.environ['NUMBA_NUM_THREADS']='8'
from fixture_input import prepare
import cg_native
base=prepare(work,seed,input_info,cg_native.defaults())
os.environ['FOGAS_BASE_FILE']=str(base)
seed=work/'seed'
restart = out / 'restart'
restart.mkdir(exist_ok=True)
fresh_ancestry=args.fresh or (args.resume and (out/'case.json').exists()
                             and json.loads((out/'case.json').read_text()).get('fresh',False))
args.fresh_ancestry=fresh_ancestry
if not args.fresh:
    for suffix in ['.json','.bin']:
        p=restart/('iter_000000'+suffix)
        origin=restart/'iter_000001' if fresh_ancestry else source/'restart/iter_000000'
        if not p.exists():
            p.symlink_to(origin.with_suffix(suffix))
floor_z = json.loads((seed/'COMPLETE.json').read_text())['floor_z']
os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, FOGAS_CASE_DIR=str(work), FOGAS_CASE_REPORT=str(out),
                  FOGAS_FLOOR_Z=repr(floor_z), FOGAS_RESUME_PRIVATE='0' if args.fresh else '1')
sys.path[:0] = [str(HERE), str(FROZEN/'runtime'), str(FLEA), str(FLEA/'finishing'),
                str(ROOT/'growth/accelerated'), str(ROOT/'growth/native'), str(ROOT/'growth/spatial'), str(ROOT)]
from memory_policy import configure
configure()
import env
env.THREADS=8
env.setup(work/'cache')
import plane_geometry, base_domain, lip_fill_trial
assert plane_geometry.INFO['model']==model and base_domain.TOP==lip_fill_trial.TOP==plane_geometry.TOP

spec = importlib.util.spec_from_file_location('run', FLEA/'solver.py')
solver = importlib.util.module_from_spec(spec)
sys.modules['run'] = solver
spec.loader.exec_module(solver)
from long_transport import install as long_transport
long_transport()

# Hash the actual source inputs for review and later parity checks.
import hashlib
tracked_sources=[*HERE.glob('*.py'), *FLEA.glob('*.py')]
tracked_sources.extend((FROZEN/'runtime'/name) for name in
                       ['region_control.py','complete_observe.py','solid_backend.py','construction_state.py'])
tracked_sources.append(FLEA/'plateau_policy.json')
tracked_sources.extend((ROOT/'growth/accelerated').glob('*.py'))
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked_sources}
stamp=out/'runtime_sources.json'
if stamp.exists():
    previous=json.loads(stamp.read_text())
    if previous!=manifest:
        epoch=(out/'lifecycle');epoch.mkdir(exist_ok=True)
        (epoch/f'previous_runtime_{time.time_ns()}.json').write_text(json.dumps(previous,indent=2))
stamp.write_text(json.dumps(manifest,indent=2))

from growth_session import Session
import cg_native

client = cg_native.closing_worker
session = Session(solver, args, source, out, work, input_info, floor_z, domain, FLEA, ROOT)
solver.install_fast_runtime = lambda *unused: session.install(client)
solver.main = session.run
try:
    sys.argv = [str(FLEA/'growth.py'), '--work', str(work), '--report', str(out),
                '--source-base', str(FROZEN), '--limit', str(max(1,args.limit if args.limit is not None else 200))]
    runpy.run_path(str(FLEA/'growth.py'), run_name='__main__')
except BaseException as error:
    session.failure(error)
    raise
finally:
    session.MESHES.clear() if hasattr(session, 'MESHES') else None
