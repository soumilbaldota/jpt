#!/usr/bin/env bash
# E4: lm-eval accuracy for (model, precision) on this GPU. Resumable per task.
#   sbatch scripts/accuracy.sbatch llama-3-8b fp8
#   sbatch --constraint=A6000 scripts/accuracy.sbatch llama-3-8b fp8   # FP8 weight-only numerics
#SBATCH --job-name=jpt-acc
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40|h100|R6000
#SBATCH --exclude=ins082,ins058
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
echo "== $(date) job $SLURM_JOB_ID on $(hostname): $*"
nvidia-smi --query-gpu=name,uuid --format=csv
exec "$JPT_PY" -m jpt.accuracy --models "$1" --precisions "$2"
