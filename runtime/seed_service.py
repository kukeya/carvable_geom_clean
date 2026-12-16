"""Reuse the original seed interpreter and GPU context across warmup and measurement."""
import contextlib
import io
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent/'solver/input'))
import from_mesh
for line in sys.stdin:
    try:
        sys.argv=json.loads(line)
        with contextlib.redirect_stdout(io.StringIO()):
            from_mesh.main()
        print(json.dumps({'ok':True}),flush=True)
    except Exception:
        print(json.dumps({'error':traceback.format_exc()}),flush=True)
        break
