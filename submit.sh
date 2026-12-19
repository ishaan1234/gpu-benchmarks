#!/usr/bin/env bash
# Keep Git authentication on the login node. Remain connected until completion.
set -euo pipefail
cd "$(dirname "$0")"
[[ -x .venv/bin/python ]] || { echo "Run bash setup.sh first"; exit 1; }
if [[ "${1:-}" == "all" ]]; then
    shift
    [[ $# == 0 ]] || { echo "Usage: bash submit.sh all"; exit 2; }
    bash submit.sh --extended
    bash submit.sh nccl
    exit 0
fi
case "${1:-}" in
    nccl) gpu_count=2 ;;
    *) gpu_count=1 ;;
esac
if ! .venv/bin/python upload.py --check; then
    echo "Upload preflight failed. Checking GitHub login before using GPU time." >&2
    bash login.sh
fi
echo "Submitting and waiting for the job. Keep this shell open." >&2
receipt=$(GPU_AUTOUPLOAD=0 sbatch --parsable --wait --gpus="$gpu_count" run.sbatch "$@" |
    while IFS= read -r line; do
        printf '%s\n' "$line" >&2
        printf '%s\n' "$line"
    done)
job=${receipt%%;*}
.venv/bin/python upload.py "$job"
