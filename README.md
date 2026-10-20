# Joules per Token, Like for Like

Separating hardware, precision and batching in LLM inference energy
(Scaling LLMs, Fall 2026; Soumil Baldota & Ansen Shia). Runs on Columbia's Insomnia cluster.

**Operational plan, rules and the checkpoint log are in [CLAUDE.md](CLAUDE.md).**

## Current state

_Updated 2026-10-19 22:40 EDT (CP12; details in CLAUDE.md). Main grid finished; extensions E7–E11 running (jobs listed below)._

| stage | status |
|---|---|
| E0 sensor check / counter-polling test | A6000, L40, L40S / A6000, L40S, RTX PRO 6000 |
| E1 quantization | done |
| E2 first experiment + gate | passed |
| **E3 main grid** | **complete on RTX A6000, L40S, L40** (RTX PRO 6000 / H100 workers never got nodes) |
| E5 INT4 + 16-bit KV ablation | complete on A6000, L40S, L40 |
| E6 L4-sized memory budget | complete (A6000, both models) |
| E4 accuracy | complete: 8 (model, precision, GPU) rows × 4 tasks |
| Q2, analysis, paper | done; `bash paper/build.sh` regenerates everything (`paper/main.pdf`, 11 pages; extension sections appear as their data completes) |
| **Open (human)** | verify the 21 published figures in `literature/published_figures.csv` (`status=entered` → `verified`); worksheet: `literature/VERIFY.md` |
| E7 context length (128 → 64K prompt tokens) | L40S Llama BF16 + INT4 complete; 5 groups running, 1 queued; `configs/e7_context.yaml` |
| E8 output length (128 → 4K) | A6000 complete; L40S running; `configs/e8_output.yaml` |
| E9 open-loop Poisson arrivals + latency | **complete** (A6000, L40S; 8 groups × 18 runs); `configs/e9_openloop.yaml` |
| E10 tensor parallel (2 × A6000) | queued; `configs/e10_tp.yaml` |
| E11 MoE (Qwen3-30B-A3B, Qwen's FP8 / GPTQ-Int4) | L40S running, A6000 queued; `configs/e11_moe.yaml` |
| Latency targets, TDP audit | done (from E3); in the paper (Sec. "Latency targets", Q2) |

Headline (756 valid runs, 0 excluded): batching 1→64 cuts J/token by a median of 18.7×,
precision by 2.31× (worst/best), GPU generation by 1.19×. Shapley split of the largest
reduction (55×): batch 76%, precision 20%, hardware 4%. NVML's energy counter on the
RTX A6000 under-reports when polled (−11% at 100 ms, −90% at 1 ms); the harness reads it at
window edges only.

`harness/target/release/jpt status` prints done/expected runs per (GPU, model, precision).

### Jobs in flight (2026-10-19 22:40 EDT)

These are ordinary `sbatch` jobs (`scripts/worker.sbatch`, account `edu`, `-p short --qos=h012`,
`--exclude=ins082,ins058`). They do not need any interactive session to stay open. Workers claim
groups at run time (`results/claims/`), so the group a pending job will take is a guess; a worker
skips runs that already exist. Log: `results/logs/slurm/jpt-worker_<job>.out`. Finished workers show
`FAILED 0:13` (SIGPIPE at exit) in `sacct`; the log's last line `worker done` is what counts.

| job | experiment, GPU | group (at 22:40) | state | submitted with |
|---|---|---|---|---|
| 13551261 | E7, A6000 | Granite BF16 (123/126 runs) | running | `sbatch --time=12:00:00 --constraint=A6000 scripts/worker.sbatch --config configs/e7_context.yaml` |
| 13551262 | E7, A6000 | Granite INT4 (38/144; ~17 runs/h, ends ~04:30, near the 12 h limit) | running | same |
| 13551263 | E7, A6000 | Llama BF16 (43/102) | running | same |
| 13551264 | E7, A6000 | Llama INT4 (expected) | pending | same |
| 13551265 | E7, L40S | Granite BF16 (118/126) | running | same with `--constraint=l40s` |
| 13551267 | E7, L40S | Granite INT4 (103/144) | running | same with `--constraint=l40s` |
| 13551279 | E8, L40S | Granite BF16 | running | `sbatch --time=8:00:00 --constraint=l40s scripts/worker.sbatch --config configs/e8_output.yaml` |
| 13551280 | E8, L40S | Llama BF16 | running | same |
| 13551281 | E10, 2 × A6000 | all three models, BF16, TP=2 (stages Qwen BF16, 61 GB) | pending | `sbatch --time=12:00:00 --constraint=A6000 --gres=gpu:2 --cpus-per-task=8 --mem=128G scripts/worker.sbatch --config configs/e10_tp.yaml --no-sensor` |
| 13551445 | E11, L40S | Qwen FP8 (batch 64 over KV capacity → capacity point 50) | running | `sbatch --mem=96G --time=10:00:00 --constraint=l40s scripts/worker.sbatch --config configs/e11_moe.yaml` |
| 13551446 | E11, L40S | Qwen INT4 (expected) | running (staging) | same |
| 13551443, 13551444 | E11, A6000 | Qwen FP8 and INT4 (expected; FP8 MoE on Ampere is weight-only Marlin, untested here) | pending | same with `--constraint=A6000` |

Finished since CP11: E7 L40S Llama BF16 (13551266) and Llama INT4 (13551268); E9 L40S (13551273-76);
E8 A6000 (13551277-78).

**When they are done** (next session):
1. `squeue -u ssb2234 -n jpt-worker`; then `harness/target/release/jpt status --config configs/<e7_context|e8_output|e10_tp|e11_moe>.yaml`
   (takes >2 min). Every group must say `complete`.
2. An incomplete group with no worker left (e.g. a job hit its time limit): resubmit the same `sbatch` line.
   Its stale claim is re-claimed automatically and finished runs are skipped. A group with failure records:
   read the log first.
3. `bash paper/build.sh`; re-read the E7, E10, E11 text against `paper/generated.tex`; render pages
   (`scripts/pdf_pages.py`); write `paper/sections/results_e10.tex`; update this table and CLAUDE.md; commit.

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
