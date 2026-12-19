#!/usr/bin/env bash
# Keep Git authentication on the login node. Remain connected until completion.
set -euo pipefail
cd "$(dirname "$0")"
diagnose() {
    local id log
    for id in "$@"; do
        [[ "$id" =~ ^[0-9]+$ ]] || { echo "Expected numeric Slurm job ID" >&2; return 2; }
        log="gpu-$id.out"
        echo "=== Job $id ==="
        if command -v sacct >/dev/null; then
            sacct -j "$id" -o JobID,State,ExitCode,Elapsed,AllocTRES%60,MaxRSS || true
        fi
        if [[ -r "$log" && ! -L "$log" ]]; then
            tail -n 60 "$log" | cut -c 1-500
        else
            echo "No readable local $log. Check Slurm's job state and output path."
        fi
    done
}
if [[ "${1:-}" == "diagnose" ]]; then
    shift
    [[ $# -gt 0 ]] || { echo "Usage: bash submit.sh diagnose JOB_ID [...]"; exit 2; }
    diagnose "$@"
    exit 0
fi
[[ -x .venv/bin/python ]] || { echo "Run bash setup.sh first"; exit 1; }
if [[ "${1:-}" == "all" ]]; then
    shift
    [[ $# == 0 ]] || { echo "Usage: bash submit.sh all"; exit 2; }
    bash submit.sh --extended
    bash submit.sh nccl
    exit 0
fi
case "${1:-}" in
    samples)
        [[ $# == 1 ]] || { echo "Usage: bash submit.sh samples"; exit 2; }
        batch=run.sbatch
        bash prepare_samples.sh
        ;;
    nccl)
        [[ $# == 1 ]] || { echo "Usage: bash submit.sh nccl"; exit 2; }
        batch=nccl.sbatch
        shift
        ;;
    *) batch=run.sbatch ;;
esac
if ! .venv/bin/python upload.py --check; then
    echo "Upload preflight failed. Checking GitHub login before using GPU time." >&2
    bash login.sh
fi
echo "Submitting and waiting for the job. Keep this shell open." >&2
status=0
receipt=$(GPU_AUTOUPLOAD=0 sbatch --parsable --wait "$batch" "$@" |
    while IFS= read -r line; do
        printf '%s\n' "$line" >&2
        printf '%s\n' "$line"
    done) || status=$?
job=${receipt%%;*}
if [[ ! "$job" =~ ^[0-9]+$ ]]; then
    echo "No valid Slurm job ID received. Check sbatch output above." >&2
    exit 1
fi
if (( status != 0 )); then
    echo "sbatch --wait returned $status for job $job. Upload skipped." >&2
    diagnose "$job" >&2 || true
    exit "$status"
fi
.venv/bin/python upload.py "$job"
