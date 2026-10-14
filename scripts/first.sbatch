#!/usr/bin/env bash
# E0 + E2 on one GPU: NVML sanity check, sensor characterisation, then the first
# experiment (Granite BF16, batch 1 and 4, 3 reps; same run ids as the grid).
#   sbatch --constraint=A6000 scripts/first.sbatch
#SBATCH --job-name=jpt-first
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40|h100|R6000
#SBATCH --exclude=ins082,ins058
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
echo "== $(date) job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
harness/target/release/jpt meter --seconds 5
GPU=$("$JPT_PY" -c "from jpt.accuracy import detect_gpu; from jpt.config import load_config; print(detect_gpu(load_config('configs/experiment.yaml')))")
[ -f results/sensor/$GPU/summary.json ] || "$JPT_PY" -m jpt.sensor_check --out results/sensor/$GPU
exec harness/target/release/jpt grid --config configs/first_experiment.yaml
