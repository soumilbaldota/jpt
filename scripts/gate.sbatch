#!/usr/bin/env bash
# CPU-only: run the first-experiment gate for one GPU type; grid workers depend on it (afterok).
#   sbatch --dependency=afterany:<first job> scripts/gate.sbatch a6000
#SBATCH --job-name=jpt-gate
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
exec "$JPT_PY" -m jpt.gate --gpu "$1"
