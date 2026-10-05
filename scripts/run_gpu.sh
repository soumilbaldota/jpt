#!/usr/bin/env bash
# Stages, in order, for the GPU this script runs on (auto-detected: l4 | a6000).
#   bash scripts/run_gpu.sh sensor      # E0  NVML sensor characterisation          (~10 min)
#   bash scripts/run_gpu.sh quantize    # E1  FP8 + INT4 checkpoints (once, any GPU)  (~1-2 h)
#   bash scripts/run_gpu.sh first       # E2  first experiment: Granite BF16 b=1,8   (~45 min, L4)
#   bash scripts/run_gpu.sh grid        # E3  full grid for this GPU                  (~8 h)
#   bash scripts/run_gpu.sh accuracy    # E4  lm-eval per (model, precision) (once)   (~3-6 h)
#   bash scripts/run_gpu.sh ablation    # E5  optional INT4 with 16-bit KV
# Every stage is resumable: re-running skips finished runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
GPU=$($PY - <<'PY'
import pynvml; pynvml.nvmlInit()
n = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
n = n.decode() if isinstance(n, bytes) else n
print("a6000" if "A6000" in n else "l4" if "L4" in n else "unknown")
PY
)
echo "GPU key: $GPU"
mkdir -p results/logs
stage=${1:?stage}
log=results/logs/${stage}__${GPU}__$(date +%Y%m%d_%H%M%S).log

case "$stage" in
  sensor)
    $PY -m jpt.sensor_check --out results/sensor/$GPU 2>&1 | tee "$log" ;;
  quantize)
    QPY=.venv-quant/bin/python
    for m in granite-3.3-8b llama-3-8b; do
      for p in fp8 int4; do
        $QPY -m jpt.quantize --model $m --precision $p 2>&1 | tee -a "$log"
      done
    done ;;
  first)
    $PY -m jpt.grid --config configs/first_experiment.yaml --gpu $GPU --out results/first_experiment 2>&1 | tee "$log"
    $PY -m jpt.analyze --results results/first_experiment ;;
  grid)
    $PY -m jpt.grid --config configs/experiment.yaml --gpu $GPU "${@:2}" 2>&1 | tee "$log"
    $PY -m jpt.analyze ;;
  accuracy)
    $PY -m jpt.accuracy "${@:2}" 2>&1 | tee "$log" ;;
  ablation)
    $PY -m jpt.grid --config configs/experiment.yaml --gpu $GPU --precisions int4-kv16 "${@:2}" 2>&1 | tee "$log" ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
