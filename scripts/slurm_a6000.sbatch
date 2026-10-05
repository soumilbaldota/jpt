#!/usr/bin/env bash
# University cluster, one RTX A6000. Adjust partition / gres names to the cluster.
#   sbatch --export=STAGE=grid scripts/slurm_a6000.sbatch
#   sbatch --export=STAGE=sensor scripts/slurm_a6000.sbatch
#SBATCH --job-name=jpt-a6000
#SBATCH --gres=gpu:a6000:1           # cluster-specific GRES name
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclusive                  # nobody else on the node: NVML is board-level, a neighbour's job would show up in our energy
#SBATCH --output=results/logs/slurm_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# module load cuda/12.x               # if the cluster needs it
export HF_HOME=${HF_HOME:-$PWD/cache/hf}
nvidia-smi
bash scripts/run_gpu.sh "${STAGE:-grid}"
