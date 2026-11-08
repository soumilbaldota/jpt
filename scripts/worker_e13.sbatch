#!/usr/bin/env bash
# E13 serving engines (configs/e13_engines.yaml): SGLang and llama.cpp groups on the A6000 and L40S
# (vLLM cells come from E12 and the main grid). Extra args go to `jpt worker`, e.g. --precisions bf16-sglang.
#   sbatch --constraint=l40s scripts/worker_e13.sbatch [--precisions bf16-sglang|bf16-llamacpp-fullbatch]
# E13_CONFIG=configs/e13_sglang_graphs.yaml (sbatch --export=ALL,E13_CONFIG=...) runs the SGLang CUDA-graph ablation,
# E13_CONFIG=configs/e13_llamacpp_sampling.yaml the llama.cpp GPU-sampling ablation.
# (The earlier HF-backend E13 used configs/e13_framework.yaml; its runs are kept but not analysed.)
#SBATCH --job-name=jpt-e13
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=h012
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40s
#SBATCH --exclude=ins082,ins058,ins091,ins094
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?run with sbatch from the repo root}"
source scripts/env.sh
echo "== $(date) job $SLURM_JOB_ID on $(hostname) (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv || true
exec harness/target/release/jpt worker --config "${E13_CONFIG:-configs/e13_engines.yaml}" "$@"
