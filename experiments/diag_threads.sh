#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
for n in "$@"; do
    case "$n" in 2|8|16) ;; *) exit 2;; esac
    out="$root/refactor_workspace/diag_r1/omp${n}${DIAG_SUFFIX:-}"
    mkdir "$out"
    export CG_DIAG_OMP=$n OMP_NUM_THREADS=$n CUDA_VISIBLE_DEVICES=0
    export IGL_NUM_THREADS=2 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite --output="$out/trace" bash carvable_geom_clean/experiments/launch.sh hotspots "$out" >"$out/run.log" 2>&1
    test -s "$out/step0.json"
done
