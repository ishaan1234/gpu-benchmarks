#!/bin/bash
#SBATCH --job-name=fp32-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --gpus=1
#SBATCH --output=gpu-%j.out

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the repo with sbatch}"
[[ -x .venv/bin/python ]] || { echo "Run bash setup.sh first"; exit 1; }
unset PYTHONPATH PYTHONHOME TRITON_INTERPRET
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR="${TMPDIR:-$PWD/.cache}/triton-$USER-$SLURM_JOB_ID"
export CUDA_CACHE_PATH="$TRITON_CACHE_DIR/cuda"
mkdir -p "$CUDA_CACHE_PATH" results
out="results/$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [[ "${1:-}" == "nccl" ]]; then
    .venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 exchange.py --output "$out"
else
    .venv/bin/python -u bench.py --output "$out" "$@"
fi
if [[ "${GPU_AUTOUPLOAD:-1}" == 1 ]]; then
    .venv/bin/python upload.py "$SLURM_JOB_ID" || {
        echo "Job succeeded, but automatic upload failed. Results are still in $out." >&2
        echo "Retry from the login node: .venv/bin/python upload.py $SLURM_JOB_ID" >&2
    }
fi
