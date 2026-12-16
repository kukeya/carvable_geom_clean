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
if [[ "$action" == sync_benchmark ]]; then
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IGL_NUM_THREADS=2 NUMBA_NUM_THREADS=8
    export PYTHONPATH="$PYTHONPATH${CG_PROFILER_DEPS:+:$CG_PROFILER_DEPS}"
    export CG_BOOT=$("$PY" -B -c 'import time;print(time.perf_counter())')
fi
shift
exec "$PY" -Bu -m "carvable_geom_clean.experiments.$action" "$@"
