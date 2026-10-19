# Joules per Token, Like for Like

Separating hardware, precision and batching in LLM inference energy
(Scaling LLMs, Fall 2026; Soumil Baldota & Ansen Shia). Runs on Columbia's Insomnia cluster.

**Operational plan, rules and the checkpoint log are in [CLAUDE.md](CLAUDE.md).**

## Current state

_Updated 2026-10-19 (CP10; details in CLAUDE.md). Main grid finished; extensions E7–E11 running._

| stage | status |
|---|---|
| E0 sensor check / counter-polling test | A6000, L40, L40S / A6000, L40S, RTX PRO 6000 |
| E1 quantization | done |
| E2 first experiment + gate | passed |
| **E3 main grid** | **complete on RTX A6000, L40S, L40** (RTX PRO 6000 / H100 workers never got nodes) |
| E5 INT4 + 16-bit KV ablation | complete on A6000, L40S, L40 |
| E6 L4-sized memory budget | complete (A6000, both models) |
| E4 accuracy | complete: 8 (model, precision, GPU) rows × 4 tasks |
| Q2, analysis, paper | done; `bash paper/build.sh` regenerates everything (`paper/main.pdf`, 9 pages) |
| **Open (human)** | verify the 21 published figures in `literature/published_figures.csv` (`status=entered` → `verified`); worksheet: `literature/VERIFY.md` |
| E7 context length (128 → 64K prompt tokens) | running (A6000, L40S); `configs/e7_context.yaml` |
| E8 output length (128 → 4K) | running; `configs/e8_output.yaml` |
| E9 open-loop Poisson arrivals + latency | running; `configs/e9_openloop.yaml` |
| E10 tensor parallel (2 × A6000) / E11 MoE (Qwen3-30B-A3B) | queued; `configs/e10_tp.yaml`, `configs/e11_moe.yaml` |
| Latency targets, TDP audit | done (from E3); in the paper (Sec. "Latency targets", Q2) |

Headline (756 valid runs, 0 excluded): batching 1→64 cuts J/token by a median of 18.7×,
precision by 2.31× (worst/best), GPU generation by 1.19×. Shapley split of the largest
reduction (55×): batch 76%, precision 20%, hardware 4%. NVML's energy counter on the
RTX A6000 under-reports when polled (−11% at 100 ms, −90% at 1 ms); the harness reads it at
window edges only.

`harness/target/release/jpt status` prints done/expected runs per (GPU, model, precision).

## Layout

```
harness/             Rust measurement harness (binary: harness/target/release/jpt)
src/jpt/             Python: analysis, Q2 table, sensor check, prompts, quantization, accuracy
py/zeus_sidecar.py   Zeus windows for the Rust harness
configs/             experiment.yaml (full grid), first_experiment.yaml, smoke.yaml (mock)
scripts/             env.sh, setup_python.sh, download_models.sh, *.sbatch
literature/          published_figures.csv (Q2)
models/MANIFEST.json pinned revisions + SHA-256 of the served weights
envs/*.lock.txt      exact Python package versions; harness/Cargo.lock for Rust
results/             raw/ (one JSON per run), traces/ (100 ms NVML), sensor/, boards/, accuracy/, analysis/
```

Why the split: the measurement process is Rust. It streams 64 concurrent SSE responses
with per-token timestamps on the same monotonic clock as the NVML sampler, never opens a
CUDA context, and adds negligible CPU load. Python is kept where the ecosystem makes it far
simpler: pandas/matplotlib analysis, torch matmul loads for the sensor check, HF tokenizers,
llm-compressor and lm-eval.

## Reproduce

```bash
source scripts/env.sh                       # tool paths; everything lives in the repo
bash scripts/setup_python.sh serve          # .venv: vLLM 0.30.0+cu129, Zeus, lm-eval, pandas
bash scripts/setup_python.sh quant          # .venv-quant: llm-compressor 0.12.0.1
bash scripts/download_models.sh             # pinned revisions, SHA-256 verified
.venv/bin/python -m jpt.workload            # prompt pools (token ids)
(cd harness && cargo build --release && cargo test --release)
.venv/bin/python -m pytest -q

for m in granite-3.3-8b llama-3-8b; do for p in fp8 int4; do sbatch scripts/quantize.sbatch $m $p; done; done
sbatch --constraint=A6000 scripts/first.sbatch       # E0 + E2
sbatch scripts/worker.sbatch                         # E3, any free GPU; submit several
sbatch scripts/worker.sbatch --extra-precisions int4-kv16   # + E5
sbatch scripts/accuracy.sbatch <model> <precision>   # E4
.venv/bin/python -m jpt.analyze && .venv/bin/python -m jpt.published compare --all
```

Insomnia notes: the L40S/L40/H100 nodes run driver 550 (CUDA 12.4) and the RTX PRO 6000
nodes run driver 575 (CUDA 12.9). PyPI's default CUDA 13 wheels do not run on either, so we
use the `+cu129` builds. ins082's A6000 is broken; every job excludes it.

## What one run does (proposal A.2)

1. **Idle**: 15 s with the model loaded (idle power, for the idle-subtracted J/token).
2. **Warmup**: one wave at the run's concurrency (unmeasured).
3. **Measured window** (≥ 120 s, whole requests only): `batch` closed-loop workers send
   1,024-token WikiText prompts as token ids and receive exactly 1,024 tokens (`ignore_eos`,
   `min_tokens`). Prefix caching is off. Prefill-only runs use the same prompts with `max_tokens=1`.
4. **Recorded**: Zeus window energy (headline), raw NVML counter, integrated 100 ms power
   trace (plus the instantaneous-power field where available), idle power, J/output-token
   (total and idle-subtracted), J/request, tokens/s, TTFT/TPOT, power, clocks, temperature,
   memory, vLLM `/metrics` (running/waiting, preemptions, KV usage), KV capacity and kernel
   lines from the vLLM log, package versions, GPU UUID, git commit.
5. A run is valid only if trace and counter agree within 5%.
