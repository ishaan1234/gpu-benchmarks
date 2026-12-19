#!/usr/bin/env bash
# Fetch sources on the login node and test NVRTC before reserving a GPU.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH
export PATH="$PWD/.cache/bootstrap/bin:$PATH"
export UV_CACHE_DIR="$PWD/.cache/uv"
if ! command -v uv >/dev/null && type module >/dev/null 2>&1; then module load conda; fi
if [[ ! -d .cache/sample-python/cuda/bindings ]]; then
    if command -v uv >/dev/null; then
        uv pip install --python .venv/bin/python --target .cache/sample-python cuda-bindings==12.9.4
    else
        python3 -m venv .cache/sample-installer
        .cache/sample-installer/bin/python -m pip install --target .cache/sample-python --python-version 3.11 --only-binary=:all: cuda-bindings==12.9.4
    fi
fi
export PYTHONPATH="$PWD/.cache/sample-python"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
.venv/bin/python cuda_compare.py --fetch
.venv/bin/python cuda_compare.py --compile-only
