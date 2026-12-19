#!/bin/bash
#SBATCH --job-name=fp32-nccl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --gpus=2
#SBATCH --output=gpu-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repo with sbatch}"
echo "NCCL requires two GPUs on one node. SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if command -v scontrol >/dev/null; then
    scontrol show job "$SLURM_JOB_ID" | grep -E 'ReqTRES=|AllocTRES=|TresPer' || true
fi
# Run the shared body under bash. Only this file is parsed by sbatch.
exec bash run.sbatch nccl
