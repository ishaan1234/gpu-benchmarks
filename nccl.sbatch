#!/bin/bash
#SBATCH --job-name=fp32-nccl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:2
#SBATCH --output=gpu-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repo with sbatch}"
echo "NCCL requires two GPUs on one node. SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if command -v scontrol >/dev/null; then
    details=$(scontrol show job "$SLURM_JOB_ID" || true)
    printf '%s\n' "$details" | grep -E 'ReqTRES=|AllocTRES=|TresPer' || true
    # SLURM_JOB_GPUS lists device IDs. A lone "2" means one GPU.
    if [[ $details =~ AllocTRES=([^[:space:]]+) ]]; then
        allocated=${BASH_REMATCH[1]}
        if [[ $allocated =~ (^|,)gres/gpu=([0-9]+)(,|$) ]] && (( BASH_REMATCH[2] < 2 )); then
            echo "Job $SLURM_JOB_ID received fewer than two GPUs. Save ReqTRES and AllocTRES for your Slurm cluster support team." >&2
            exit 2
        fi
    fi
fi
# Run the shared body under bash. Only this file is parsed by sbatch.
exec bash run.sbatch nccl
