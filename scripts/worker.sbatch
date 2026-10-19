#!/usr/bin/env bash
# Measurement worker on ANY free GPU (A6000, L40S, L40, H100, RTX PRO 6000). It detects
# the card, runs the sensor check once per GPU type plus a board fingerprint, then claims
# and runs unfinished (model, precision) groups for that card until none are left.
#   sbatch scripts/worker.sbatch                                   # grid (E3)
#   sbatch scripts/worker.sbatch --extra-precisions int4-kv16      # + ablation E5
#   sbatch --constraint=A6000 scripts/worker.sbatch                # pin a GPU type
# Requeue-safe: preempted runs are redone, finished runs are kept.
#SBATCH --job-name=jpt-worker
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
cd "${SLURM_SUBMIT_DIR:?run with sbatch from the repo root}"
source scripts/env.sh
echo "== $(date) job $SLURM_JOB_ID on $(hostname) (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
# checkpoints served from node-local disk (E10/E11 MoE): download + verify before claiming groups
cfg=configs/experiment.yaml; prev=""
for a in "$@"; do [ "$prev" = "--config" ] && cfg="$a"; prev="$a"; done
"$JPT_PY" -m jpt.stage --config "$cfg" || echo "== staging failed: groups without a checkpoint are skipped"
exec harness/target/release/jpt worker "$@"
