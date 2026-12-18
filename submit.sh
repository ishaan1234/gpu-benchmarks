#!/usr/bin/env bash
# Keep Git authentication on the login node. Remain connected until completion.
set -euo pipefail
cd "$(dirname "$0")"
[[ -x .venv/bin/python ]] || { echo "Run bash setup.sh first"; exit 1; }
case "${1:-}" in
    nccl) gpu_count=2 ;;
    *) gpu_count=1 ;;
esac
echo "Submitting and waiting for the job. Keep this shell open." >&2
receipt=$(GPU_AUTOUPLOAD=0 sbatch --parsable --wait --gpus="$gpu_count" run.sbatch "$@" | tee /dev/stderr)
job=${receipt%%;*}
.venv/bin/python upload.py "$job"
