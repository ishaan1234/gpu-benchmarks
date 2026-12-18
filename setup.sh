#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if ! command -v uv >/dev/null; then
    if type module >/dev/null 2>&1; then module load conda; fi
fi
if ! command -v uv >/dev/null; then
    python3 -m venv .cache/bootstrap
    .cache/bootstrap/bin/python -m pip install --no-cache-dir uv
    export PATH="$PWD/.cache/bootstrap/bin:$PATH"
fi
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export UV_LINK_MODE=copy
unset PYTHONPATH PYTHONHOME
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.11 .venv
fi
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128' 'numpy==2.2.6' 'triton==3.4.0'
.venv/bin/python -c 'import torch,triton; assert torch.version.cuda == "12.8"; print("torch",torch.__version__,"CUDA",torch.version.cuda,"triton",triton.__version__)'
echo "Ready. Submit with sbatch run.sbatch"
