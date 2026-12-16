#!/usr/bin/env bash
set -euo pipefail
PACKAGE=$(cd "$(dirname "$0")/.." && pwd)
cd "$PACKAGE/.."
PY=${CG_PYTHON:-python3}
SITE=$("$PY" -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PACKAGE/runtime/solver:$PACKAGE/build/lib"
export CUDA_PATH="$SITE/nvidia/cuda_runtime"
libs="$SITE/torch/lib"
for d in "$SITE"/nvidia/*/lib; do libs="$libs:$d"; done
export LD_LIBRARY_PATH="$libs"
action="$1"
shift
exec "$PY" -Bu -m "carvable_geom_clean.experiments.$action" "$@"
