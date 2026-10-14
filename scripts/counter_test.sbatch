#!/usr/bin/env bash
# Energy-counter polling test (see src/jpt/counter_test.py).
#   sbatch --constraint=A6000 scripts/counter_test.sbatch
#SBATCH --job-name=jpt-ctest
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40|h100|R6000
#SBATCH --exclude=ins082,ins058
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
GPU=$("$JPT_PY" -c "from jpt.accuracy import detect_gpu; from jpt.config import load_config; print(detect_gpu(load_config('configs/experiment.yaml')))")
exec "$JPT_PY" -m jpt.counter_test --out results/sensor/$GPU/counter_poll__${SLURM_JOB_ID}.json
