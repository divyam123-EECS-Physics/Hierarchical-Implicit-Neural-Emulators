#!/bin/bash
# One process per GPU. Supply the corresponding manifest shard count and wave offset.
# srun -A m5326_g -C gpu -q interactive -t 04:00:00 -N 2 -n 8 -c 16 -G 8 \
#   --gpus-per-task=1 --gpu-bind=single:1 this_script compute ROOT MANIFEST FAMILY [OFFSET]
# For a batch allocation, invoke this script through srun with the same task/GPU binding.
set -euo pipefail

STAGE="${1:?stage required}"
ROOT="${2:?output root required}"
MANIFEST="${3:?manifest required}"
FAMILY="${4:?family required}"
OFFSET="${5:-0}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${HINE_PYTHON:-/global/homes/d/divyam/.conda/envs/hine/bin/python}"
TASK="${SLURM_PROCID:?run this wrapper as a Slurm task}"
SHARD="$((TASK + OFFSET))"
shift "$(( $# < 5 ? $# : 5 ))"
mkdir -p "$ROOT/logs"
exec > >(tee -a "$ROOT/logs/${SLURM_JOB_ID}.${SLURM_STEP_ID:-batch}.$STAGE.$FAMILY.$SHARD.log") 2>&1

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK shard=$SHARD cuda=${CUDA_VISIBLE_DEVICES:-unset}"
exec "$PYTHON" "$REPO/eval/eval_stem96085_recovery.py" "$STAGE" \
    --output-root "$ROOT" --manifest "$MANIFEST" --family "$FAMILY" --shard-id "$SHARD" --device cuda "$@"
