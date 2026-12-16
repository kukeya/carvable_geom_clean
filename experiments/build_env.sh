#!/usr/bin/env bash
# Build all native targets for the selected Python environment. No package installation.
set -euo pipefail
package=$(cd "$(dirname "$0")/.." && pwd)
py=${CG_PYTHON:-python3}
py=$("$py" -B -c 'import sys;print(sys.executable)')
"$py" -B - <<'PY'
import sys
import importlib.metadata as md
if sys.version_info[:2] != (3,11):
    raise SystemExit('Python 3.11 is required')
for name,version in {'torch':'2.11.0+cu128','fvdb-core':'0.5.1+pt211.cu128','cupy-cuda12x':'13.4.1',
                     'nvidia-cuda-nvrtc-cu12':'12.8.93','nvidia-cuda-runtime-cu12':'12.8.90'}.items():
    if md.version(name)!=version:
        raise SystemExit(f'Expected {name} {version}, found {md.version(name)}')
PY
cmake -S "$package" -B "$package/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${CXX:-g++-11}" -DPython3_EXECUTABLE="$py" "$@"
cmake --build "$package/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
