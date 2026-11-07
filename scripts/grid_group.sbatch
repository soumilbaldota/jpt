#!/usr/bin/env bash
# Run one named (model, precision) group with `jpt grid` instead of the worker.
# For a group the worker refuses because it already has >= 6 recorded failed attempts
# (worker.rs: failure_attempts >= 6), when the cause is known and fixed. Failure records are kept.
# Same per-job board fingerprint as the worker; resumes existing runs (no --force).
# Usage: sbatch --constraint=A6000 scripts/grid_group.sbatch <gpu-key> <config> <model> <precision>
#   e.g. sbatch --constraint=A6000 scripts/grid_group.sbatch a6000 configs/e12_modelsize.yaml qwen2.5-0.5b bf16
#SBATCH --job-name=jpt-group
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --gres=gpu:1
#SBATCH --exclude=ins082,ins058,ins094
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?run with sbatch from the repo root}"
source scripts/env.sh
GPU=${1:?gpu key, e.g. a6000}; CONFIG=${2:?config}; MODEL=${3:?model}; PREC=${4:?precision}
echo "== $(date) job $SLURM_JOB_ID on $(hostname) (restart ${SLURM_RESTART_COUNT:-0}): $CONFIG $MODEL $PREC on $GPU"
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1 | tr -d ' ')
FP="results/boards/${GPU}__${UUID:0:12}__${SLURM_JOB_ID}.json"
if [ ! -f "$FP" ]; then
  "$JPT_PY" -m jpt.sensor_check --fingerprint --out "$FP" > "results/logs/fingerprint__${GPU}__${SLURM_JOB_ID}.log" 2>&1 \
    || { echo "aborting: GPU failed the fingerprint sanity check"; exit 2; }
  echo "board fingerprint done: $FP"
fi
exec harness/target/release/jpt grid --config "$CONFIG" --gpu "$GPU" --models "$MODEL" --precisions "$PREC"
