#!/usr/bin/env bash
# One-time environment setup on a GPU machine (cluster node, GCP VM or Colab).
#   bash scripts/setup_env.sh            # serving/measurement venv  (.venv)
#   bash scripts/setup_env.sh quant      # + separate llm-compressor venv (.venv-quant)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

nvidia-smi || { echo "no NVIDIA GPU visible"; exit 1; }

if [ ! -d .venv ]; then $PY -m venv .venv; fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-gpu.txt
.venv/bin/pip install -q -e '.[dev]'
.venv/bin/pip freeze > "results/pip_freeze_$(hostname).txt"

if [ "${1:-}" = "quant" ]; then
  if [ ! -d .venv-quant ]; then $PY -m venv .venv-quant; fi
  .venv-quant/bin/pip install -q --upgrade pip
  .venv-quant/bin/pip install -q -r requirements-quant.txt
  .venv-quant/bin/pip install -q -e . --no-deps
fi

# Llama-3-8B is gated: accept the licence on huggingface.co, then
#   .venv/bin/huggingface-cli login     (or export HF_TOKEN=...)
.venv/bin/python - <<'PY'
import pynvml; pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
print("GPU:", pynvml.nvmlDeviceGetName(h))
print("energy counter (mJ):", pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
print("power (W):", pynvml.nvmlDeviceGetPowerUsage(h) / 1000)
PY
echo "OK. Next: bash scripts/run_gpu.sh <stage>"
