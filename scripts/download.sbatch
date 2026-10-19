#!/usr/bin/env bash
# CPU-only: download + SHA-256-verify models at pinned revisions (scripts/download_models.sh).
#   sbatch scripts/download.sbatch qwen3-30b-a3b
#SBATCH --job-name=jpt-download
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
echo "== $(date) job $SLURM_JOB_ID on $(hostname): $*"
exec bash scripts/download_models.sh "$@"
