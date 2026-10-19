#!/usr/bin/env bash
# E1: one quantized checkpoint (llm-compressor, .venv-quant). Resumable: skips finished ones.
#   sbatch scripts/quantize.sbatch granite-3.3-8b int4
#SBATCH --job-name=jpt-quant
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s|l40|h100|R6000
#SBATCH --exclude=ins082,ins058
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
echo "== $(date) job $SLURM_JOB_ID on $(hostname): $*"
nvidia-smi --query-gpu=name,uuid --format=csv
exec "$JPT_QPY" -m jpt.quantize --model "$1" --precision "$2"
