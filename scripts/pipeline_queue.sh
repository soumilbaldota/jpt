#!/usr/bin/env bash
# Master sequential execution queue for all remaining experiments on NVIDIA A100.
# Automatically detects completion of previous stages, prevents GPU contention,
# and advances sequentially through all experiment suites.
set -euo pipefail
cd /content/jpt
source scripts/env.sh

LOG_FILE="results/logs/pipeline.log"
mkdir -p results/logs

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

log "=== JPT Automated Pipeline Queue Initialized ==="

# Stage 0: Wait for currently active task-929 (PID 37860: E3 BF16 & FP8)
if [ -f /proc/37860/status ] 2>/dev/null; then
  log "Waiting for active task (PID 37860: E3 BF16 & FP8 Grid) to complete..."
  while kill -0 37860 2>/dev/null; do
    sleep 20
  done
  log "Active task (PID 37860) completed."
fi

# Cool down and verify GPU is clean
sleep 10
nvidia-smi

# Stage 1: Generate W4A16-GPTQ INT4 Checkpoints
log "=== Stage 1: Generating W4A16-GPTQ INT4 Checkpoints ==="
if [ ! -f "checkpoints/granite-3.3-8b-w4a16-gptq/jpt_quantization.json" ]; then
  log "Quantizing granite-3.3-8b to INT4 (GPTQ)..."
  "$JPT_QPY" -m jpt.quantize --model granite-3.3-8b --precision int4 2>&1 | tee -a results/logs/quant_granite_int4.log
else
  log "granite-3.3-8b INT4 checkpoint already exists, skipping."
fi

if [ ! -f "checkpoints/llama-3-8b-w4a16-gptq/jpt_quantization.json" ]; then
  log "Quantizing llama-3-8b to INT4 (GPTQ)..."
  "$JPT_QPY" -m jpt.quantize --model llama-3-8b --precision int4 2>&1 | tee -a results/logs/quant_llama_int4.log
else
  log "llama-3-8b INT4 checkpoint already exists, skipping."
fi

# Stage 2: Main Grid INT4 & E5 Ablation (int4-kv16)
log "=== Stage 2: Running E3 INT4 Grid & E5 Ablation (int4-kv16) ==="
harness/target/release/jpt grid --config configs/experiment.yaml --models granite-3.3-8b llama-3-8b --precisions int4 int4-kv16 2>&1 | tee -a results/logs/grid_int4.log

# Stage 3: E6 Memory Budget Ablation (bf16-mem24)
log "=== Stage 3: Running E6 Memory Budget Ablation (bf16-mem24) ==="
harness/target/release/jpt grid --config configs/experiment.yaml --models granite-3.3-8b llama-3-8b --precisions bf16-mem24 2>&1 | tee -a results/logs/grid_e6.log

# Stage 4: Workload Sensitivity - E7 Context Length Sweep
log "=== Stage 4: Running E7 Context-Length Sweep ==="
harness/target/release/jpt grid --config configs/e7_context.yaml 2>&1 | tee -a results/logs/grid_e7.log

# Stage 5: Workload Sensitivity - E8 Output Length Sweep
log "=== Stage 5: Running E8 Output-Length Sweep ==="
harness/target/release/jpt grid --config configs/e8_output.yaml 2>&1 | tee -a results/logs/grid_e8.log

# Stage 6: Update openloop arrival rates from measured E3 capacity on A100
log "=== Stage 6: Computing Open-Loop Arrival Rates for A100 ==="
.venv/bin/python -m jpt.openloop 2>&1 | tee -a results/logs/openloop_rates.log

# Stage 7: Workload Sensitivity - E9 Open-Loop Poisson Arrivals
log "=== Stage 7: Running E9 Open-Loop Serving Workload ==="
harness/target/release/jpt grid --config configs/e9_openloop.yaml 2>&1 | tee -a results/logs/grid_e9.log

# Stage 8: Accuracy Benchmarking (E4)
log "=== Stage 8: Running E4 Accuracy Benchmarks (gsm8k, arc_challenge, hellaswag, mmlu) ==="
.venv/bin/python -m jpt.accuracy --models granite-3.3-8b llama-3-8b --precisions bf16 fp8 int4 2>&1 | tee -a results/logs/accuracy.log

# Stage 9: Final Analysis & Paper Regeneration
log "=== Stage 9: Running Analysis & Paper Regeneration ==="
.venv/bin/python -m jpt.analyze 2>&1 | tee -a results/logs/analyze.log
.venv/bin/python -m jpt.published compare --all 2>&1 | tee -a results/logs/published.log
.venv/bin/python -m jpt.paper 2>&1 | tee -a results/logs/paper.log

log "=== All JPT Experiments Completed and Analyzed Successfully on A100! ==="
