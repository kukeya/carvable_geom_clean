"""Atomic, run-local helpers for the two independent device lanes."""
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ['FOGAS_RUN_DIR']).resolve()
FLOOR_BYTES=30 * (1 << 30)
PRODUCTS=('result.json','final_field.npz','final_visual_mesh.ply','final_setB_samples.npz','view3d/index.html')
STAGES=('t_input_and_worker','t_initial_stops','t_reference_psi_k','t_selection_and_fairing',
        't_redistance_d','t_incremental_sampling','t_set_b_verification','t_export_and_visual')
PLAN=OUT/'plan_200.json'
CLOCK_TZ=timezone(timedelta(hours=8))


def localtime():
    return datetime.now(CLOCK_TZ).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def atomic_text(path,text):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix=f'.{path.name}.',delete=False) as f:
        temporary=Path(f.name)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def save(path,data):
    atomic_text(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


@contextmanager
def lock(name,blocking=True):
    directory=OUT/'locks'
    directory.mkdir(exist_ok=True)
    with (directory/name).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1 << 20),b''):
            digest.update(block)
    return digest.hexdigest()


def avail():
    return shutil.disk_usage(OUT).free


def owned_bytes(folder):
    folder=Path(folder)
    if not folder.exists():
        return 0
    total=0
    seen=set()
    for d, subdirs, files in os.walk(folder,followlinks=False):
        for name in files:
            p=Path(d)/name
            if p.is_symlink():
                continue
            try:
                size=p.stat()
            except FileNotFoundError:
                continue
            key=(size.st_dev,size.st_ino)
            if key not in seen:
                seen.add(key)
                total+=size.st_blocks*512
    return total


def product_paths(result_path):
    folder=Path(result_path).parent
    items=[folder/p for p in PRODUCTS]
    return [str(p) for p in items] if all(p.is_file() and p.stat().st_size>0 for p in items) else []


def case_bytes(model):
    return sum(owned_bytes(OUT/key/model) for key in ('growth','inputs','models','state'))


def previous_result(row):
    value=row.get('result_path') or row.get('result')
    return str(value) if value else None
