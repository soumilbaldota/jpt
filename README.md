# Joules per Token, Like for Like

Separating hardware, precision and batching in LLM inference energy
(Scaling LLMs, Fall 2026; Soumil Baldota & Ansen Shia). Runs on Columbia's Insomnia cluster.

**Operational plan, rules and the checkpoint log are in [CLAUDE.md](CLAUDE.md).**

## Current state

_Updated 2026-10-13 23:20 ET (CP4; details in CLAUDE.md)._

| stage | status |
|---|---|
| Tooling, models (SHA-256 verified), Python envs, prompts | done |
| E1 quantization: FP8-dynamic + W4A16-GPTQ for both models | done |
| E0 sensor check | A6000, L40, L40S done; counter-polling test on A6000, L40S, RTX PRO 6000 |
| E2 first experiment + gate (A6000) | **passed** (12/12 runs, trace/counter <= 0.08%) |
| E3 grid | A6000: 3/6 groups complete, 2 partial; L40S, L40 running; RTX PRO 6000, H100 queued |
| E5 ablation (INT4 + 16-bit KV) | queued after each GPU's grid |
| E4 accuracy | FP8 on A6000 done (both models); BF16, INT4, FP8-on-Ada queued |
| Q2 literature table | 21 rows entered (unverified); comparison generated with the analysis |
| Analysis, paper | pipeline runs on partial data; paper intro/method/Q2/limitations/sensor drafted |

Findings so far:
- **The NVML energy counter on the RTX A6000 under-reports when polled** (-11% at 100 ms, -90%
  at 1 ms polling; exact when read only at window edges). L40S and RTX PRO 6000 are unaffected.
  The harness reads the counter at window edges only.
- The A6000 runs at its 300 W cap in every decode cell, so its J/token = 300 W / throughput.
- A6000, Granite: batching 1→64 cuts J/token 26x (BF16); INT4 cuts it 2.9x at batch 1 but only
  1.7x at batch 64. Prefill energy per prompt is about the same at every precision (compute-bound).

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
