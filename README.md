# Joules per Token, Like for Like

Separating hardware, precision and batching in LLM inference energy
(Scaling LLMs, Fall 2026; Soumil Baldota & Ansen Shia). Runs on Columbia's Insomnia cluster.

**Operational plan, rules and the checkpoint log are in [CLAUDE.md](CLAUDE.md).**

## Current state

_Updated 2026-11-09 (CP19; details in CLAUDE.md). One-page midpoint progress report: `report/progress.pdf` (build: `report/build.sh`). Main grid and extensions E7–E13 COMPLETE (main grid + E7–E11: 2,259 runs valid, 0 excluded; E12: 360 runs, 2 excluded by the 5% rule; E13: 432 analysed runs, 0 excluded). A100 results (separate branch, paused) are noted below but not yet in the analysis._

| stage | status |
|---|---|
| E0 sensor check / counter-polling test | A6000, L40, L40S / A6000, L40S, RTX PRO 6000 |
| E1 quantization | done |
| E2 first experiment + gate | passed |
| **E3 main grid** | **complete on RTX A6000, L40S, L40** (756 valid runs, 0 excluded) |
| E5 INT4 + 16-bit KV ablation | complete on A6000, L40S, L40 (180 runs) |
| E6 L4-sized memory budget | complete (A6000, both models; 36 runs) |
| E4 accuracy | complete: 8 (model, precision, GPU) rows × 4 tasks |
| Q2, analysis, paper | done; `bash paper/build.sh` regenerates everything (`paper/main.pdf`, 15 pages; E7–E13 sections active). `pdflatex` exists only on compute nodes: run the LaTeX passes with `srun` (CLAUDE.md CP15) |
| **Open (human)** | verify the 21 published figures in `literature/published_figures.csv` (`status=entered` → `verified`); worksheet: `literature/VERIFY.md` |
| E7 context length (128 → 64K prompt tokens) | **complete** on A6000, L40S (954 valid runs, 0 excluded); `configs/e7_context.yaml` |
| E8 output length (128 → 4K) | **complete** on A6000, L40S (195 valid runs, 0 excluded); `configs/e8_output.yaml` |
| E9 open-loop Poisson arrivals + latency | **complete** on A6000, L40S (144 valid runs, 0 excluded); `configs/e9_openloop.yaml` |
| E10 tensor parallel (2 × A6000) | **complete** (90 valid runs, 0 excluded; TP=2 vs TP=1 dense overhead 4–19%, enables Qwen MoE BF16 61 GB); `configs/e10_tp.yaml` |
| E11 MoE (Qwen3-30B-A3B, Qwen's FP8 / GPTQ-Int4) | **complete** on A6000, L40S (120 valid runs, 0 excluded; 0.45–0.63× dense J/tok at b1, crossover at b4–b16); `configs/e11_moe.yaml` |
| Latency targets, TDP audit | done; in the paper (Sec. "Latency targets", Q2) |
| Power dynamics (steps, ramps, 1 s swings from the existing traces; datacenter planning) | code + tests done (`src/jpt/power_dynamics.py`, run by `jpt.analyze` → `results/analysis/power/`); checked on the A100 snapshot only. **Not yet run on the Insomnia traces**; paper section `results_power.tex` is on HOLD in `src/jpt/paper.py` until its text is checked against them (CLAUDE.md CP20) |
| **E12 model size** (Qwen2.5 0.5B/1.5B/3B × BF16, INT4) | **complete** on A6000, L40S (360 runs; 2 excluded: L40S 1.5B INT4 prefill b1, trace/counter 5.9–6.3%). Batch-1 INT4 gain rises with size (A6000 1.41× at 0.5B → 2.67–2.87× at 8B; L40S 1.43× → 2.96–3.00×). RTX PRO 6000 not run (vLLM segfault in a Triton kernel load, CP14b); `configs/e12_modelsize.yaml` |
| **E13 serving engines** (vLLM vs SGLang 0.5.19 vs llama.cpp b12189; Qwen2.5 0.5B/1.5B, Llama-3-8B; BF16) | **complete** on A6000, L40S (SGLang 180, llama.cpp 180, ablations: SGLang decode graphs to 64 = 18, llama.cpp GPU sampling = 54; 0 excluded). SGLang ≈ vLLM up to batch 28; llama.cpp batch gain 4.2–20.8× (vLLM 23–28×): host-bound at high batch on small models (CPU sampling), close to vLLM on Llama-3-8B at b64 (1.21–1.32×). `configs/e13_*.yaml`, `scripts/engine_serve`, `scripts/build_llamacpp.sh`. (The earlier HF-backend E13 and 14 llama.cpp runs with the default logical batch are retired; kept, not analysed.) |
| **A100-SXM4-40GB** (standalone VM, branch `origin/a100-experiments`) | **paused**; E0, E3 (180), E5 (60), E6 (36) complete, E8 12 runs; 288 runs, 0 invalid. Decode J/token 0.48–0.80× the A6000. Data only in that branch's `results/backups/a100_snapshot_latest.tar.gz`; not yet in the analysis or paper (provenance checks in CLAUDE.md CP14). Remaining sweeps will run on the VM later |

Headline (2,259 valid runs, 0 excluded): batching 1→64 cuts J/token by a median of 18.7×,
precision by 2.31× (worst/best), GPU generation by 1.19×. Shapley split of the largest
reduction (55×): batch 76%, precision 20%, hardware 4%. NVML's energy counter on the
RTX A6000 under-reports when polled (−11% at 100 ms, −90% at 1 ms); the harness reads it at
window edges only.

`harness/target/release/jpt status` prints done/expected runs per (GPU, model, precision).

### Status of experiment jobs

E7–E13: all groups `complete` (table below). No jobs in flight (2026-11-08). E12 ran with
`-p short --qos=h012 --time=12:00:00 --constraint=<A6000|l40s> --exclude=ins082,ins058,ins094 scripts/worker_e12.sbatch`;
a group the worker refuses (>= 6 failure records) runs with `scripts/grid_group.sbatch <gpu> <config> <model> <precision>`.
E13 ran with `sbatch -p short --qos=h012 --time=08:00:00 --constraint=<A6000|l40s> scripts/worker_e13.sbatch --precisions <bf16-sglang|bf16-llamacpp-fullbatch>`
(ablations: `--export=ALL,E13_CONFIG=configs/e13_sglang_graphs.yaml` or `configs/e13_llamacpp_sampling.yaml`).

| experiment | GPU(s) | models & precisions | runs | status |
|---|---|---|---|---|
| E7 context length | A6000, L40S | Granite, Llama × BF16, INT4 | 954 | complete (0 excluded) |
| E8 output length | A6000, L40S | Granite, Llama × BF16 | 195 | complete (0 excluded) |
| E9 open-loop | A6000, L40S | Granite, Llama × BF16, INT4 | 144 | complete (0 excluded) |
| E10 tensor parallel | 2 × A6000 | Granite, Llama, Qwen3-30B × BF16 | 90 | complete (0 excluded) |
| E11 MoE | A6000, L40S | Qwen3-30B-A3B × FP8, INT4 | 120 | complete (0 excluded) |
| E12 model size | A6000, L40S | Qwen2.5 0.5B, 1.5B, 3B × BF16, INT4 | 360 | complete (2 excluded, 5% rule) |
| E13 serving engines | A6000, L40S | Qwen2.5 0.5B, 1.5B, Llama-3-8B × BF16 × SGLang, llama.cpp (+2 ablations) | 432 | complete (0 excluded) |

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

### Standalone GPU VM (e.g. A100)

To set up and run on a fresh standalone GPU VM (idempotent, skips completed steps):
```bash
bash scripts/setup_vm.sh          # sets up tools, .venv, harness, models, prompt pools
bash scripts/setup_vm.sh --run    # sets up and immediately starts the BF16 inference grid
```

### Slurm Cluster (Insomnia)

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

## Backup to Google Drive

Measured data and logs are not in git (rule: never commit `results/raw`). `scripts/backup_drive.sh`
uploads what cannot be regenerated to the Drive folder
[`My Drive/jpt-backup`](https://drive.google.com/drive/folders/1yktujQPDTev85vbmBjwzwNt8A8_bVmju), as a new
`<timestamp>/` snapshot each time: `results/raw`, `results/traces`, `results/logs`,
`results/accuracy/lm_eval_raw`, a git bundle of every commit (also the ones not pushed to GitHub) and a
`MANIFEST.txt` with SHA-256. `--checkpoints` also copies the four quantized checkpoints (FP8-dynamic and
W4A16-GPTQ, 27.5 GB; SHA-256 in `models/MANIFEST_checkpoints.json`) to `jpt-backup/checkpoints/`, skipping
files already there. Base models, prompts and environments are not uploaded: they are rebuilt from pinned
revisions (SHA-256 checked), seeds and lock files. Restore a checkpoint with
`.tools/rclone/rclone copy jpt-gdrive:checkpoints/<name> checkpoints/<name> --drive-root-folder-id 1yktujQPDTev85vbmBjwzwNt8A8_bVmju`.

The rclone remote `jpt-gdrive` is set up (2026-10-19, signed in as ssb2234@columbia.edu; config in
`~/.config/rclone/rclone.conf`), so `bash scripts/backup_drive.sh` just runs. To set it up again
(rclone v1.68.2 is in `.tools/rclone/`; Google needs a browser once), from your laptop:

```bash
ssh -L 53682:localhost:53682 <uni>@insomnia.rcs.columbia.edu      # tunnel rclone's login page
cd /insomnia001/depts/edu/users/ssb2234/jpt
.tools/rclone/rclone config create jpt-gdrive drive scope=drive  # prints a 127.0.0.1:53682 link: open it, sign in
bash scripts/backup_drive.sh                                     # then re-run after the jobs finish
```

If Columbia's Google account blocks rclone's sign-in, run `bash scripts/backup_drive.sh --stage-only`
and upload the printed folder through drive.google.com.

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
