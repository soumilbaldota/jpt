# Joules per Token, Like for Like

Separating hardware, precision and batching in LLM inference energy
(Scaling LLMs, Fall 2026; Soumil Baldota & Ansen Shia).

Everything runs on a laptop in `--mock` / `--dry-run` mode. Only the stages
marked **GPU** need the L4 / A6000.

```
configs/experiment.yaml        the full grid: models, precisions, GPUs, batches, measurement settings
configs/first_experiment.yaml  Granite BF16 on L4, batch 1 and 8 (proposal §7)
configs/smoke.yaml             tiny settings for --mock tests
src/jpt/
  energy.py        Zeus + raw NVML energy counter + 100 ms power-trace sampler
  server.py        launch vLLM, read KV-cache capacity and kernel choice from its log, /metrics
  client.py        closed-loop streaming load generator (TTFT, TPOT, exact token counts)
  bench.py         one run: idle -> warmup -> measured window (>= 120 s) -> JSON + trace
  grid.py          the grid for one GPU (resumable, capacity-aware)
  plan.py          memory feasibility + GPU-hour estimate (no GPU)
  sensor_check.py  NVML sensor microbenchmarks after Yang et al. [1]
  quantize.py      FP8-dynamic and W4A16 (GPTQ/AWQ) checkpoints with llm-compressor
  accuracy.py      lm-evaluation-harness on vLLM
  analyze.py       Q1: factor ratios, Shapley split, main effects, prefill/decode split, figures
  published.py     Q2: normalise published figures, closest-run table
literature/        published_figures.csv (entered by hand, verified by the other member)
scripts/           setup_env.sh, run_gpu.sh (stages), slurm_a6000.sbatch, gcp_l4.sh
```

## Laptop (no GPU)

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q                       # unit + end-to-end mock tests
.venv/bin/python -m jpt.plan                        # what fits, and GPU-hours
.venv/bin/python -m jpt.grid --config configs/smoke.yaml --gpu l4 --mock --out results/smoke
.venv/bin/python -m jpt.analyze --results results/smoke   # -> results/smoke/analysis/report.md
```

## Experiments (GPU)

On each GPU machine: `bash scripts/setup_env.sh quant`, then `huggingface-cli login`
(Llama-3-8B is gated; accept the licence first). Then run the stages in order with
`bash scripts/run_gpu.sh <stage>` (on the cluster: `sbatch --export=STAGE=<stage> scripts/slurm_a6000.sbatch`).

| # | stage | where | what | pass / output |
|---|---|---|---|---|
| E0 | `sensor` | L4 **and** A6000 | NVML update period, step response, square-wave loads, counter vs trace | `results/sensor/<gpu>/summary.json`. Steady load: trace vs counter < 5%. Note the periods where they diverge (risk 1) |
| E1 | `quantize` | once, any GPU (≥ 24 GB) | `checkpoints/{model}-fp8-dynamic`, `{model}-w4a16-gptq` | copy `checkpoints/` to the other machine; the **same** files are served on both GPUs |
| E2 | `first` | L4 | Granite BF16, batch 1 and 8, 3 reps, decode + prefill | every run: `trace/counter` ≤ 5%, effective concurrency ≈ batch, `short_run` false. Milestone for Oct 23 |
| E3 | `grid` | L4, then A6000 | 2 models × 3 precisions × batch {1, 4, 16, 28, 64} × 3 reps, decode + prefill-only | `results/raw/*.json`, `results/traces/*.csv.gz`, `results/analysis/` |
| E4 | `accuracy` | once, any GPU | gsm8k, arc_challenge, hellaswag, mmlu per (model, precision) | `results/accuracy/*.json` |
| E5 | `ablation` | optional | INT4 weights with a 16-bit KV cache | separates the weight effect from the KV effect |
| Q2 | `python -m jpt.published normalize / compare` | laptop | published figures next to our closest run | `results/analysis/published_comparison.md` |

After copying `results/` from both machines into one tree: `python -m jpt.analyze` writes the
Q1 tables and figures to `results/analysis/report.md`.

### What one run does

1. **Idle**: 15 s with the model loaded, giving idle power for the idle-subtracted J/token.
2. **Warmup**: one short wave at the same concurrency (unmeasured).
3. **Measured window**: `batch` closed-loop workers send 1,024-token prompts (exact token ids,
   distinct WikiText chunks, prefix caching off) and get exactly 1,024 output tokens
   (`ignore_eos`, `min_tokens`). After the first request finishes, every worker is assigned
   the same number of requests, so the window is at least 120 s and the batch stays full. Prefill-only
   runs use the same prompts with `max_tokens=1`.
4. **Recorded**: Zeus energy (headline), raw NVML counter, integrated 100 ms trace (and their
   agreement), idle power, J/output-token (total and idle-subtracted), J/request, tokens/s,
   TTFT/TPOT (mean, p50, p90), power, clocks, temperature, memory, vLLM `/metrics` (running/waiting
   requests, preemptions, KV usage, prefix-cache hits), vLLM's KV capacity and the kernel lines
   from its log (e.g. FP8 Marlin fallback on the A6000), package versions and GPU details.

### Batch limits (from `python -m jpt.plan`; vLLM reports the real capacity at startup)

The L4's 24 GB cannot hold 16+ concurrent 2,048-token sequences in BF16 (about 9 for Granite and 13 for Llama).
FP8 also stops short of 64 (about 33–39). With `skip_over_capacity`, those batches are skipped,
recorded in `results/raw/capacity__*.json`, and one extra run is made at the largest batch that fits.
This is the "memory limits batch" effect from the proposal, measured rather than assumed. The A6000 runs
the full grid.

### Analysis (Q1)

* `factor_ratios.csv`: for each factor (GPU, precision, batch), worst ÷ best J/token with
  the other factors fixed (proposal §7).
* `shapley.csv`: splits the total change from L4 · BF16 · batch 1 to any fully measured
  target into a multiplicative factor per lever (an exact 3-factor Shapley split in log space), so the split does not
  depend on the order the levers are applied in. Interactions (e.g. INT4 helping more at batch 1)
  show up as differences between targets.
* `main_effects.csv`: a log-linear fit; its R² shows how close to multiplicative the levers are.
* `decode_split.csv`: decode-only J/token, with the matched prefill-only run's energy subtracted.

## Notes and open items to check on first GPU contact

* Pin `vllm` (and the rest) in `requirements-gpu.txt` after the first working run, and
  use the same versions on both GPUs. Flags such as `--no-enable-prefix-caching` and
  `vllm serve` log formats can change between releases. If KV capacity is not parsed
  (`max_batch_fits: null` in the log line "server up ..."), update `parse_capacity` in `server.py`.
* `gcp_l4.sh` uses a Deep Learning VM image family name; check it's current with
  `gcloud compute images list --project deeplearning-platform-release | grep cu12`.
* NVML measures the GPU board only. Keep the job `--exclusive` on the cluster: a job on another GPU on the
  same node does not affect our counter, but a process on *our* GPU would (the grid warns
  if one is found).
* GPTQ calibration uses UltraChat. Llama-3-8B (base) has no chat template, so its turns are joined
  as plain text.
