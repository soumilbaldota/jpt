# CLAUDE.md — Joules per Token (operational plan + checkpoint)

**Read this whole file first in every session, then resume from the last entry in
"Checkpoint log" (bottom).** README.md "Current state" mirrors it for humans.

Project: *Separating Sources of Energy Efficiency in LLM Inference: Comparing Hardware,
Precision, and Batching* (Scaling LLMs, Fall 2026; Soumil Baldota ssb2234, Ansen Shia as8008).
Task given 2026-10-11 ~14:10 ET: complete the whole proposal (all experiments, Q1 + Q2
analysis) on Insomnia, then write the paper. Budget: 12 h wall clock, so finish by about
2026-10-12 02:00 ET.

## Hard rules

1. **Rust where it earns its place, Python where it is much simpler** (user, 2026-10-11:
   "as much as possible in Rust", then "if something is wayyy easier in python then that
   deserves to be kept in python"). Rust: the measurement harness (`harness/`: NVML
   meter, load generator, vLLM lifecycle, run protocol, grid, Slurm worker, status).
   Python (`src/jpt`, `py/`): analysis + figures (pandas/matplotlib), Q2 table, sensor
   check (torch matmul load), prompt tokenization, quantization (llm-compressor),
   accuracy (lm-eval), Zeus sidecar. The JSON schema in `harness/src/bench.rs` is the
   contract with `src/jpt/analyze.py` (tested by `tests/test_harness_contract.py`).
2. **Never create, edit or "fix" measured data** (`results/raw`, `results/traces`,
   `results/sensor`, `results/accuracy`). Analysis only reads them. A bad run is rerun
   or excluded by a rule stated in the paper, never edited (proposal §10).
3. A run is valid only if trace and counter agree within 5% (proposal A.2). The analysis
   reports exclusions; it never drops data silently.
4. Every run records its provenance: GPU UUID, host, driver, package versions, vLLM
   command, kernel lines, and the git commit of the harness.
5. Results must be reproducible: pinned versions (`envs/*.lock.txt`, `Cargo.lock`),
   pinned model revisions plus SHA-256 (`models/MANIFEST.json`), and seeded prompts.
6. Published figures (Q2) are entered from the paper text with an exact source location
   and `entered_by=claude`, `status=entered`. A human must verify them (`status=verified`);
   the paper says which rows are still unverified.
7. Commit at every milestone (small commits; never commit models, venvs or `results/raw`).

## Environment facts (verified 2026-10-11)

* Slurm account `edu`. Use `-p short --qos=h012` (priority 200, max 12 h; PreemptMode=REQUEUE,
  so jobs can be requeued and every stage must resume).
* GPU types: `A6000` (Ampere sm86, 48 GB GDDR6, 300 W), `l40s` (Ada sm89, 48 GB, 350 W),
  `l40` (Ada sm89, 48 GB, 300 W), `h100` (Hopper, 80 GB HBM3), `R6000` = **RTX PRO 6000
  Blackwell Server Edition** (sm120, 96 GB GDDR7, 600 W). **No L4 on Insomnia.**
* **ins082 has a broken A6000** (NVML: "Unable to determine the device handle") and **ins058 has an L40S
  with uncorrectable ECC errors** (GPU-4ffa2c08-d262-424c-8812-2ba0bb72826d, 2026-10-14). All jobs use
  `--exclude=ins082,ins058`. The worker also checks NVML at startup and exits non-zero if it fails.
* Driver 575.57.08 (CUDA ≤ 12.9) on RTX PRO 6000 nodes, 550.54.14 (CUDA ≤ 12.4) on L40S/L40/H100. PyPI's default torch/vLLM are CUDA 13 and will not run.
  We use `vllm-0.30.0+cu129` (GitHub release wheel) and `torch==2.13.0+cu129`.
* /insomnia001 was 99% full on 2026-10-11; on 2026-10-12 it has 475 TB free.
  Node-local `/local` (200 GB) is used for scratch.
* No HF token. Llama-3-8B is gated, so we use `NousResearch/Meta-Llama-3-8B`. It is byte-identical:
  the git object ids of all LFS pointer files equal the official `meta-llama/Meta-Llama-3-8B`
  ones (checked 2026-10-11), and we verify the SHA-256 after download.
* Tools live in the repo (gitignored): `.tools/` (rustup, cargo, uv, python), `.venv`
  (serve), `.venv-quant`, `models/`, `checkpoints/`, `cache/`. `source scripts/env.sh`.

## Deviations from the proposal (decided; the paper must state them)

1. **GPUs.** There is no L4, and the user said "pick any GPU that is available, instead of
   sticking to a GPU". Workers take any free GPU (A6000, L40S, L40, H100, RTX PRO 6000) and
   detect its type. One (GPU type, model, precision) group always runs on a single board.
   Priority: complete the A6000 (anchor, no FP8 units) plus at least one FP8-capable card
   (Ada or Blackwell). Others are best-effort. Board-to-board variation is measured with a
   per-job "board fingerprint" (idle power, J per fixed matmul).
2. **Memory limits batch** (L4 24 GB) cannot be measured directly. Instead: (a) report the KV
   capacity vLLM logs on each card; (b) optional E6 ablation, a 24 GB memory cap on a 48 GB
   card; (c) analytic L4 capacity from `jpt plan`.
3. **Harness in Rust** (NVML through `nvml-wrapper`; load generator in tokio/reqwest).
   Zeus runs as a Python sidecar on the same NVML counter (headline energy). The Rust
   counter read and the 100 ms trace are the cross-checks, as in proposal A.1.
4. **First experiment = the grid's own Granite BF16 batch {1, 4} runs** (same run ids),
   run first on the first GPU and checked against the 5% gate before workers fan out.
   (The old config said batch 8; the proposal text says 4.)
5. **FP8 accuracy is GPU-dependent.** W8A8 on Ada/Blackwell/Hopper and weight-only on the
   A6000 are different numerics, so FP8 accuracy is run on both kinds of card.
6. **Extensions E7-E11 (added 2026-10-19 after review; not in the proposal).** MoE = Qwen3-30B-A3B
   with **Qwen's official FP8 (128x128 block) and GPTQ-Int4 checkpoints**, not our llm-compressor
   recipe; its BF16 (61 GB) runs only with TP=2 (E10, two A6000s, energy summed over both boards).
   Open-loop capacity = E3 batch-64 request throughput (`configs/openloop_rates.json`).
   The `/insomnia001/depts/edu` fileset is at its 5 TB quota, so Qwen weights are staged per job on
   node-local disk and SHA-256-checked against `models/MANIFEST_staged.json`. All stated in method.tex.

## Experiment plan (status in the checkpoint log)

Workload: 1,024-token WikiText prompts sent as token ids; exactly 1,024 output tokens
(`ignore_eos`, `min_tokens`); prefix caching off; seed 0. Batches {1, 4, 16, 28, 64}.
Phases: decode, and prefill-only (`max_tokens=1`). 3 repetitions, with the batch order
shuffled per repetition. Each run: 15 s idle, 1 warmup wave, a measured window ≥ 120 s
of whole requests, then 5 s cooldown.

| id | what | where | output |
|---|---|---|---|
| E0 | sensor characterisation (steady, update period, step, square wave 10 ms–2 s) | first job on each GPU type | `results/sensor/<gpu>/` |
| E1 | FP8-dynamic + W4A16-GPTQ checkpoints (llm-compressor) | any GPU | `checkpoints/` + `MANIFEST` |
| E2 | first experiment: Granite BF16, batch 1 and 4, 3 reps; must pass 5% | first FP8-capable GPU and the A6000 | `results/raw` |
| E3 | full grid: 2 models × {bf16, fp8, int4} × 5 batches × 2 phases × 3 reps | every GPU type we get | `results/raw`, `results/traces` |
| E4 | accuracy: gsm8k(5), arc_challenge(25), hellaswag(10), mmlu(5) | 6 (model, precision) + FP8 on both kinds of card | `results/accuracy` |
| E5 | ablation: INT4 weights with a 16-bit KV cache (`int4-kv16`) | A6000 + one other | `results/raw` |
| E6 | ablation (optional): 24 GB memory cap (L4-like capacity) | one 48 GB card | `results/raw` |
| Q2 | published figures [3, 6–12] → `literature/published_figures.csv` | login node | `results/analysis/published_comparison.*` |
| A | `python -m jpt.analyze`: summary, decode split, factor ratios, Shapley, main effects, figures | login node | `results/analysis/` |
| P | paper (`paper/main.tex` → `paper/main.pdf`) | login node | |

## Code map

```
harness/ (Rust, binary harness/target/release/jpt)
  src/main.rs     CLI: grid | worker | status | meter
  src/config.rs   YAML (+ base inheritance), RunSpec/run ids, SplitMix64 batch shuffle, capacity plan
  src/meter.rs    NVML source (nvml-wrapper) + mock; 100 ms sampler thread; counter windows; trace .csv.gz
  src/zeus.rs     client for py/zeus_sidecar.py (Zeus window = headline energy)
  src/server.rs   vLLM process group, /health, KV capacity + kernel lines from the log, /metrics parsing
  src/client.rs   prompt pool (.u32), streaming SSE load generator (closed loop), mock backend
  src/bench.rs    one run: idle -> warmup -> measured window -> JSON (atomic) + trace
  src/grid.rs     one vLLM server per (model, precision); resumable; provenance; failure records
  src/worker.rs   Slurm worker: detect GPU, sensor/fingerprint, claim groups (O_EXCL + read-back), stale-claim recovery
src/jpt/ (Python)
  workload.py     WikiText -> cache/prompts/<model>_wikitext_2048x1024_s0.u32 (+ .json with SHA-256)
  sensor_check.py E0 microbenchmarks; --fingerprint per job (results/boards/)
  energy.py       pynvml meter used by sensor_check only
  quantize.py     E1 (llm-compressor, .venv-quant), atomic output
  accuracy.py     E4 (lm-eval vLLM backend), results tagged by GPU type
  analyze.py      Q1 tables + figures;  published.py: Q2;  plan.py: capacity/time estimates
py/zeus_sidecar.py
scripts/  env.sh, setup_python.sh, download_models.sh, verify_models.py, worker|quantize|accuracy|first.sbatch
```

## Resume protocol (do this at the start of every session)

1. `source scripts/env.sh`; read the last checkpoint below; `git log --oneline | head`;
   `git fetch --all && git branch -r` (work also happens on other machines/branches, e.g.
   `origin/a100-experiments` from a standalone A100 VM; see CP14).
2. `squeue -u ssb2234 -n <jpt-*>`: what is running or queued. Tail `results/logs/slurm/*`.
3. `harness/target/release/jpt status`: per (gpu, model, precision) runs done/expected, failed
   gates, claims (stale claims are re-claimable automatically).
4. Continue with the first unchecked item in the checkpoint's "Next" list. Never delete
   results to "start clean"; use `--force` only for a specific, documented rerun.
5. Append a new checkpoint entry (time, what changed, next steps) and update README.

## Checkpoint log (append only; newest last)

### 2026-10-11 14:40 — CP0: plan written
* Done: surveyed cluster (GPU types, broken ins082, driver 575/CUDA 12.9, disk 99%);
  installed rustup (1.99) + uv (0.13) into `.tools/`; verified the Llama mirror; started
  the `.venv` build (vLLM 0.30.0+cu129).
* Next: (1) Rust crate: models downloader → start downloads; (2) quant venv + E1 jobs;
  (3) Rust harness (nvml, client, server, bench, grid, worker, sensor) with mock tests;
  (4) E0 + E2 on the first GPU, inspect by hand; (5) fan out workers (E3); (6) E4 accuracy jobs;
  (7) literature Q2; (8) analysis; (9) paper.

### 2026-10-12 16:55 — CP1: harness built and tested; first GPU jobs queued
* Session resumed ~25 h after CP0 (usage limit); the 12 h budget is moot, keep going.
* Disk is no longer a constraint (/insomnia001 grew to 1.7 PB, 475 TB free).
* **Driver differs by node type**: L40S/L40/H100 nodes run 550.54 (CUDA 12.4); RTX PRO 6000
  nodes run 575.57 (CUDA 12.9). cu129 wheels rely on CUDA minor-version compatibility on 550.
  Check this works in the first L40S/L40/H100 job (vLLM startup log).
* Done: models downloaded + verified (`models/MANIFEST.json`, ALL OK); `.venv` (vLLM 0.30.0+cu129,
  torch 2.13.0+cu129, Zeus 0.16.0, lm-eval 0.4.13); `.venv-quant` (llm-compressor 0.12.0.1,
  compressed-tensors 0.17.1, torch 2.11.0+cu129); prompts exported for both models;
  Rust harness (15 unit tests) + Python tests (10, incl. Rust->analysis contract) all pass.
  Commit 7076e23.
* Queued: quantization 13360699-702 (granite/llama x fp8/int4); first experiment
  13360703 (A6000), 13360704 (FP8-capable card).
* Next: (1) when the first jobs run, inspect `results/logs/slurm/jpt-first_*.out`,
  `results/sensor/<gpu>/summary.json` and the first raw JSON by hand (trace/counter, zeus/counter,
  concurrency, token counts, capacity parse, kernel notes); (2) then `sbatch` ~8 workers
  (`scripts/worker.sbatch`, half with `--extra-precisions int4-kv16`); (3) accuracy jobs once
  checkpoints exist; (4) literature Q2 meanwhile; (5) analysis; (6) paper.

### 2026-10-12 17:05 — CP2: two blocking issues found and fixed on the first A6000 job
* **NVML energy counter is perturbed by polling on the RTX A6000 (driver 575.57).** In the pilot
  sensor check, with the counter read every 100 ms, it reported ~255 W while
  GetPowerUsage/instant power read ~299 W at the 300 W cap (steady diff 14.6%). During a 1 ms
  counter-polling window, it advanced at ~30 W under the same load. Fix: the counter is read only at
  window edges (`measurement.trace_counter: false`; Python PowerSampler `read_counter=False`).
  Pilot data moved unmodified to `results/sensor_pilot/`. Characterisation job per GPU type:
  `scripts/counter_test.sbatch` (jobs 13361062-5) -> `results/sensor/<gpu>/counter_poll__<job>.json`.
  **Decide after it runs:** if the edges-only counter matches board power at the cap, keep Zeus
  as the headline. If not, the counter covers less than the board (e.g. no GDDR6), so report
  board power (trace) as primary on that GPU and say so in the paper.
* **vLLM failed to start**: PyPI torchcodec 0.17.0 is a CUDA 13 build (libnvrtc.so.13), and vLLM
  imports it at startup. Fixed with `torchcodec==0.17.0+cpu` (in setup_python.sh + lock).
* Done: granite/llama FP8 checkpoints (`checkpoints/*-fp8-dynamic`); INT4 GPTQ running (13360700/702).
  Literature Q2 table entered (commit 75bc438). Paper: intro + method drafted (`paper/`).
* Queued: first experiment A6000 13361076 (resubmitted), FP8-capable 13360704.
* Next: inspect the counter-test + first-experiment outputs, then fan out workers.

### 2026-10-12 17:11 — CP3: everything queued behind the first-experiment gate
* Gate: `src/jpt/gate.py` (proposal §7). The CPU job 13361118 runs after the A6000 first
  experiment 13361076 (`afterany`). The 12 grid workers depend on it with `afterok`:
  A6000 13361121-26, other GPUs (l40s|l40|h100|R6000) 13361127-32. All run with
  `--extra-precisions int4-kv16` (E5 after the grid). **If the gate fails, the workers sit in
  DependencyNeverSatisfied**: read `results/logs/slurm/jpt-gate_13361118.out`, fix, rerun
  first.sbatch + gate, `scancel` the stale workers and resubmit.
* Accuracy (E4): bf16 13361134/37; fp8 on A6000 13361135/38; fp8 on FP8-capable 13361136/39;
  int4 13361140/41 (afterok on quant 13360700/702).
* Counter-polling tests: 13361062 (A6000), 63 (L40S/L40), 64 (H100), 65 (RTX PRO 6000).
* FP8-capable first experiment 13360704 still queued (it is not a gate for the workers; the
  per-run 5% rule + per-GPU sensor check apply).
* Next: inspect gate output + counter tests; then monitor workers (`jpt status`); analysis;
  paper (sections/results.tex, q2.tex, discussion.tex, abstract.tex still to write).

### 2026-10-13 23:10 — CP4: A6000 grid half done; three harness/env fixes; workers resubmitted
* Session resumed ~29 h after CP3. The gate PASSED (A6000 first experiment, 12/12 runs, trace/counter
  <= 0.08%). Workers then ran: A6000 granite bf16/fp8 + llama bf16 complete; granite int4 and llama
  fp8 partial (workers hit the 8 h limit). **Every L40/L40S group failed** (see the 2nd fix below).
* **Counter-polling result (src/jpt/counter_test.py, results/sensor/*/counter_poll__*.json):** on the
  RTX A6000 the NVML energy counter under-reports in proportion to how often it is read (edges-only
  299.0 W = board power; 1 s 295.6; 100 ms 266; 10 ms 105; 1 ms 31 W; matmul rate unchanged).
  L40S (driver 550) and RTX PRO 6000 (driver 575) are unaffected at every rate, so this is
  GPU-specific, not a driver issue. The harness reads the counter at window edges only, and
  Zeus == counter (diff <= 0.06%), so **Zeus stays the headline.** Paper: put this in the sensor section.
* Fix 1: **prefill windows overshot B-fold.** In compute-bound prefill vLLM serves a wave's prompts
  one after another, and the waves were estimated from the first completion (2,780 s at b28).
  The waves are now estimated from the first full wave (client.rs, new test). Old prefill runs stay valid.
* Fix 2: **VLLM_USE_FLASHINFER_SAMPLER=0** (server.rs + env.sh). FlashInfer's top-k/top-p sampler
  JIT-compiled at warmup on Ada (needs ninja/nvcc). Greedy decoding never uses it.
* Fix 3: CPU request 8 -> 4 (free GPUs often have few free CPUs).
* A6000 observations: decode always at the 300 W cap (even batch 1), reps agree <1%.
* Quantization E1 done (4 checkpoints). Accuracy done: fp8 on A6000 (both models).
* Submitted (commit a512b91): workers A6000 13390835-39, L40S 13390840-45, RTX PRO 6000 13390846-49,
  L40 13390850-51, H100 13390852-53; accuracy bf16 13390854/57, fp8 FP8-capable 13390855/58,
  int4 13390856/59. H100 counter test 13361064 still queued.
* Next: monitor; analysis on partial data; paper results; final rerun of analysis + paper build.

### 2026-10-13 23:30 — CP5: L40S/L40 measuring; paper pipeline ready
* The sampler fix works on Ada: L40S granite bf16 b1 decode 6.38 J/tok (43 tok/s, 272 W), trace/counter 0.00%.
  vLLM startup on Ada nodes takes ~11 min (cold torch.compile + model load from GPFS). Runs take ~2.3 min;
  a group takes ~1.4 h.
* Running: L40S 13390840/41, L40 13390850/51. Others pending (nodes reserved for owner partitions).
* E6 (`bf16-mem24`, 21.6 GB budget) added to the config (the earlier edit had silently not applied);
  worker 13390965 (A6000|l40s, `--precisions bf16-mem24 --no-sensor`).
* Paper: `paper/build.sh` regenerates analysis -> Q2 -> tables/macros/figures -> PDF.
  `python -m jpt.paper` writes generated.tex (claim macros), tables/*.tex, figures/ (incl. q2_comparison.png).
  Visual check: `uv run --no-project --with pymupdf==1.26.5 python -I scripts/pdf_pages.py paper/main.pdf paper/preview`.
  Still to write once the data is complete: sections/results_gpu.tex, results_extra.tex (accuracy, E5, E6),
  q2_results.tex, discussion_results.tex, abstract.tex. Also check that every claim in results_q1.tex
  still holds on the full data.

### 2026-10-14 01:50 — CP6: two more environment fixes (ins058 ECC, FlashInfer JIT)
* **ins058 L40S GPU-4ffa2c08 has uncorrectable ECC errors** (fingerprint matmul failed). Job cancelled
  before it measured anything; all jobs now `--exclude=ins082,ins058`; the worker aborts (exit 2)
  if the fingerprint fails.
* **INT4 (FP8 KV) failed on every Ada node.** FP8 KV makes vLLM pick the FlashInfer attention backend,
  which JIT-compiles kernels (ninja + nvcc). The A6000 node ins093 has a system CUDA toolkit, so it
  JIT-compiled there (71 s "Warming up FlashInfer attention"); Ada nodes have no nvcc. Fixed with
  FlashInfer's official AOT cache `flashinfer-jit-cache==0.6.18.post1+cu129` (contains the exact
  modules). `.venv/bin` is now on PATH (ninja).
  **To check in the analysis:** A6000 granite int4 r0/r1 (node-JIT kernels, commit 4033d5c) vs the later
  runs (AOT kernels). They must agree within run-to-run noise; state it in the paper.
* Progress at 01:23: complete: A6000 granite bf16/fp8, llama bf16; L40 granite/llama bf16;
  L40S granite bf16/fp8, llama bf16. Running: L40 fp8 (both), L40S llama fp8, L40S int4-kv16 (both).

### 2026-10-14 04:40 — CP7: main grid COMPLETE on A6000, L40S, L40; paper drafted end-to-end
* **E3 main grid complete** on all three GPU types (2 models x 3 precisions x 5 batches x 2 phases
  x 3 reps): 694 runs total so far, **0 excluded** (max trace/counter 1.7%). L40S E5 ablation complete.
  E6 Granite complete (21.6 GB budget -> max batch 10, J/token 2.96x the full-card batch-64 value).
* Remaining (running/queued): E5 int4-kv16 on A6000 + L40 (both models), E6 Llama (A6000),
  accuracy (26/32 files), RTX PRO 6000/H100 workers (queued, best-effort; never got nodes so far).
* Audits done: (1) 218 runs have git_dirty=true, but the uncommitted files were analysis code or
  unbuilt Rust edits (reconstructed from history); provenance now records dirty_files + binary_sha256.
  (2) The A6000 INT4 group was split across boards/FlashInfer builds; the 0.2-3.3% difference matches
  the 2.2% fingerprint difference of the two boards (board variation, not kernels).
  (3) Prefill claim corrected: low-bit weights do not help prefill on the A6000 (weight-only), but do
  on Ada. (4) All data-derived numbers in the paper come from `paper/generated.tex` macros.
* Key results: batch 1->64 median 18.7x; precision worst/best 2.31x; GPU 1.19x; Shapley (Llama, A6000 BF16 b1
  -> L40S INT4 b64 = 55.5x): batch 76%, precision 20%, GPU 3.9% of the log-reduction; R^2 0.996.
  Q2: all 15 convertible published figures within 10^0.9 of our closest cell.
* Next: when the jobs finish, run `bash paper/build.sh`, write `paper/sections/accuracy_text.tex`, re-audit
  every claim against the final macros (grep the sections for literals with the Python scan in this
  session), render pages (`scripts/pdf_pages.py`) and check them visually, update the README, commit.

### 2026-10-19 — CP8: all measurement finished; paper rebuilt on the final data
* Session resumed ~5 days after CP7. No jobs queued or running (the RTX PRO 6000 / H100 workers
  never got nodes and are gone from the queue; those cards appear only in the sensor tests).
* Final data: **756 valid runs, 0 excluded** (+ 26 `capacity__*` KV-capacity records in results/raw,
  which are not runs). E3 complete on A6000, L40S, L40 (180 runs each); E5 int4-kv16 complete on all
  three (60 each); E6 bf16-mem24 complete on the A6000 (18 per model). E4 accuracy complete:
  8 (model, precision, GPU) rows x 4 tasks.
* The last accuracy job (Llama INT4 MMLU on the A6000, 13390859) finished after the CP7 build:
  63.2 +- 0.4 (-2.3 vs BF16). INT4 range unchanged (-5.5 to -0.8 points), so the accuracy text holds.
  `bash paper/build.sh`: only the accuracy table and two macros changed; no undefined refs or overfull
  boxes; pages rendered and checked. method.tex now says which GPUs ran. Commit b366302.
* Next (human): verify the 21 rows of `literature/published_figures.csv` (`status=verified`); the
  Q2 table caption says they are unverified until then. After verifying, run `bash paper/build.sh`.

### 2026-10-19 16:55 — CP9: extensions E7-E11 implemented; E7/E8/E9/E10 jobs queued
* User asked (after review critique): context-length sweep (exponential, log-scale plot), broader
  workloads (TP, MoE, long context, open-loop arrivals, latency targets), and to address "Q2 is
  derived, not measured". WaferLLM/NorthPole cannot run on GPUs (hardware); we match workloads instead.
* Harness (commits 61bd79e..): `experiment: e<N>` tag prefixes run ids/capacity/claims (main grid
  unchanged, regression-checked); `grid.lengths` sweeps; per-model `max_context`; open loop
  (`phase: open`, Poisson, window stretched to >=48 arrivals, drain); TP (`server.tensor_parallel_size`,
  NVML/Zeus sum GPUs, label a6000x2); node-local staging (`python -m jpt.stage`) because
  **/insomnia001/depts/edu fileset is FULL (5 TB quota; ~30 GB free after deleting a partial download)**.
  Configs: e7_context, e8_output, e9_openloop (+configs/openloop_rates.json), e10_tp, e11_moe.
  Qwen3-30B-A3B: BF16 (TP=2, E10), Qwen official FP8 / GPTQ-Int4 (E11); models/ keeps tokenizer only.
* Analysis: `src/jpt/extensions.py` -> results/analysis/ext/ (tables, figures, report_ext.md, TDP audit,
  SLO table, q2_matched). Early results from E3: A6000 draws 99-100% of TDP (TDP-based J/token accurate
  there); L40S 67-95% (TDP overstates up to 1.5x). p90 TPOT <= 25 ms: BF16 often only at batch 1
  (22-28x unconstrained J/token), INT4 still at batch 28-64.
* Q2 worksheet: `python3 scripts/verify_sheet.py` -> literature/VERIFY.md (human verifies, rule 6).
* Jobs: E7 A6000 13551261-64, L40S 13551265-68 (12 h); E9 A6000 13551269-72, L40S 13551273-76;
  E8 A6000 13551277-78, L40S 13551279-80; E10 TP2 A6000 13551281 (stages Qwen BF16 61 GB).
  E11 NOT yet submitted: `sbatch --mem=96G --constraint=A6000 scripts/worker.sbatch --config configs/e11_moe.yaml`
  (x2, and x2 with --constraint=l40s). Check first that the INT4 staging test passed
  (/local/jpt-stage-ssb2234 on ins072 had the 17 GB download; SHA check was running).
* Next: (1) inspect first E7 runs (results/logs/slurm/jpt-worker_13551261.out; trace/counter, capacity,
  long-context prefill), first E9 open-loop run (drain, tokens in window), E10 TP log (NCCL, both GPUs
  metered); (2) submit E11; (3) `python -m jpt.analyze`, look at ext figures; (4) paper: new sections
  (workload sensitivity E7/E8/E9 + SLO, TP/MoE, TDP audit in Q2, WaferLLM 4K matched cell), limitations
  update, macros via jpt.paper; (5) README + checkpoint; Shapley table formatting fix (tuples) still open.

### 2026-10-19 18:45 — CP10: extension jobs running; paper has TDP audit + latency targets
* E11 submitted after the staging test passed: A6000 13551443-44, L40S 13551445-46 (--mem=96G).
* Running at 18:30: E7 A6000 granite-bf16 (13551261) + all four E7 L40S; E8 A6000 x2; E9 A6000 x4 + L40S x1.
  Queued: E7 A6000 13551262-64, E8 L40S, E9 L40S x3, E10 13551281, E11. All runs so far valid
  (trace/counter <= 0.43%). Two E9 servers on ins089 hit the 1500 s startup timeout once (cold start
  under GPFS load; retried fine, failure records kept; the retry overwrote the vLLM log of the failed start).
* Paper (commit 96176bb): `src/jpt/paper_ext.py` (macros/tables from results/analysis/ext, guarded so
  the paper builds with partial data); Q2 now has the measured TDP audit (tab:tdp) and the
  L40S rows rescaled to measured power; new `sections/results_ext.tex` with "Latency targets" (tab:slo).
* User invoked /google-workspace without a request; asked what they want (Sheet of the worksheet?
  Doc of the paper?). No answer yet.
* Next: when E7/E8/E9 groups complete -> analysis, look at ext figures, add E7/E8/E9 macros to
  paper_ext.py and text to results_ext.tex (context, output length, open loop incl. open-loop latency
  targets, WaferLLM 4K matched cell in Q2); then E10/E11; limitations + abstract update.

### 2026-10-19 20:50 — CP11: E9 A6000 complete; paper text tied to final-shaped data
* Complete: E9 A6000 (4 groups x 18), E8 A6000 Granite (48; b64 x 2K/4K outputs over KV capacity).
  Running: E7 A6000 x3, E7 L40S x4, E8 A6000 Llama, E9 L40S x2. Queued (priority): E7 A6000 llama int4,
  E8 L40S x2, E9 L40S llama int4, E10 13551281, E11 13551443-46. All extension runs valid; no drain timeouts.
* Open-loop arrival counts are consistent with Poisson (mean arrived/offered 1.02); arrival draws are
  shared across GPU/model for a given (rep, load) by design (paired comparison; stated in method).
* At load 0.9 vLLM queues (waiting 1-4 on average) and p90 TTFT jumps to 1.5-5 s (<=0.44 s up to 3/4).
  Open/closed residual: median -8% at 1/16 load, +6% at 0.9 (text uses macros for these).
* Paper (5ea6c7a, fab07a1): method subsection E7-E11 (sec:extmethod), E9 text rewritten, WaferLLM
  4K matched cell in Q2 (L40S 6.37 J decode-only = 1.14x WSE-2, 1.03x our 1K value), abstract +
  limitations cover the extensions (guarded by \ifdefined), Shapley table formatting fixed,
  extension provenance macros (all extension runs: one harness binary cdfa88fa6849).
* NOTE: sweep macros use cells with n_reps>=3 even if a group is incomplete. Before the final build
  confirm with `jpt status --config configs/e{7..11}*.yaml` that every group is complete.
* Next: (1) when E10/E11 start, check the log (NCCL, both GPUs metered, label a6000x2; Qwen staging,
  FP8 MoE on A6000); (2) write results_e10/e11 (guarded) once directions are known; (3) final build
  when all complete: re-read every E7/E8/E9 sentence against the macros (ranges like "1.97-1.97x"
  collapse when N=1), render pages, README + checkpoint, commit.

### 2026-10-19 22:40 — CP12: E9 complete; E11 running on L40S; session paused until the jobs finish
* User paused the session overnight; jobs keep running without it. **The job table with exact sbatch
  lines and the resume checklist is in README.md "Jobs in flight".**
* Complete: E9 (all 8 groups x 18), E8 A6000, E7 L40S Llama BF16 + INT4. All 901 extension runs valid.
* E11 L40S (13551445): Qwen staging + SHA OK (FP8 32.5 GB, INT4 17.0 GB, ~11 min per job). FP8 KV capacity
  104K tokens -> batch 64 skipped, capacity point 50. First runs: MoE/dense Llama J/token 0.44x at b1 but
  1.4x at b16 (1 rep). Uniform-routing model (paper_ext.moe_params_read, from the Qwen config; reproduces
  30.5B total / 3.35B active): b4 touches 23% of experts = 8.1B params/step (= dense 8.0B), b16 64% = 20B.
* Paper: extension sections + abstract/discussion clauses guarded by \Ready<Name> (jpt.paper defines it only
  when every macro the section uses exists; fixes a build break when E7 BF16 cells finished before INT4).
  E9 TTFT sentence rewritten on final data (queue empty up to 3/4; at 0.9 queue non-empty in all 8 cells,
  p90 TTFT x2.3-13 to 0.36-5.2 s). results_e11.tex drafted (hidden until ReadyMoe). MoE batch gain now
  1->28 like for like (FP8 MoE stops at 50). E11 figure: dense line from the main grid.
* Next: (1) README checklist: confirm all groups complete, resubmit any timed-out group (13551262 is
  closest to its 12 h limit); (2) check E11 A6000 (FP8 MoE on Ampere = Marlin) and E10 logs (NCCL, both
  GPUs metered, label a6000x2); (3) write results_e10.tex (macros TpOverOne*, MoE BF16 TP=2 vs Llama TP=2
  is the like-for-like BF16 MoE comparison); check results_e11.tex claims (crossover phrase, "advantage does
  not survive batching") against all cells; (4) final build, re-read E7/E10/E11 text and abstract, render
  pages, README + checkpoint, commit.

### 2026-10-19 22:55 — CP12b: Drive backup
* `scripts/backup_drive.sh` (rclone v1.68.2 in .tools/rclone; remote `jpt-gdrive` in ~/.config/rclone, signed in
  as ssb2234@columbia.edu) -> Drive folder `tpu` (1XEN12sn5kQjCslV32Tyb1B2NT87z-Erb), `jpt-backup/<stamp>/`:
  results/raw, traces, logs, lm_eval_raw, git bundle (all commits; 66 not on GitHub), MANIFEST.txt.
  First snapshot 2026-10-19_2250 (120 MiB, rclone check: 0 differences) taken while jobs still ran.
  Checkpoint SHA-256: models/MANIFEST_checkpoints.json (GPTQ checkpoints not uploaded; `--gptq` does).
* Next: after all jobs finish, run `bash scripts/backup_drive.sh` again (final snapshot).
* 23:00: user moved the backup folder to My Drive: `jpt-backup` = 1yktujQPDTev85vbmBjwzwNt8A8_bVmju (script
  default; snapshots at `<folder>/<stamp>/`). User asked for all four quantized checkpoints too (FP8 + GPTQ,
  27.5 GB): `--checkpoints` copies them once to `<folder>/checkpoints/` (incremental) and rclone-checks them.

### 2026-10-29 02:30 — CP13: all extension jobs complete, paper updated end-to-end (12 pages)
* Resumed session. Inspected all slurm logs on disk (`jpt-worker_13551261..13551446.out`): all completed
  cleanly (`worker done`). Verified status across all experiment configs (`configs/experiment.yaml`,
  `e7_context.yaml`, `e8_output.yaml`, `e9_openloop.yaml`, `e10_tp.yaml`, `e11_moe.yaml`).
* Every group across all experiments is **complete**:
  - Main grid E3 + E5 + E6: 756 valid runs, 0 excluded.
  - E7 Context length: 954 runs (8 groups), 0 excluded.
  - E8 Output length: 195 runs (4 groups), 0 excluded.
  - E9 Open loop: 144 runs (8 groups), 0 excluded.
  - E10 Tensor parallel: 90 runs (3 groups), 0 excluded.
  - E11 Mixture of Experts: 120 runs (4 groups), 0 excluded.
  - Total runs across all experiments: **2,259 valid runs, 0 excluded**.
* Implemented remaining items:
  - Created `paper/sections/results_e10.tex` for Tensor Parallelism (E10), analyzing the 4–19% energy overhead
    (median 1.09x) while halving latency, and detailing Qwen3-30B-A3B BF16 enablement on TP=2.
  - Verified `results_e11.tex` claims against final MoE data (b1 ratio 0.45–0.63x, crossover at b4 or b16,
    batch 1 to 28 gain 4.60–6.58x vs dense 12.3–14.4x).
  - Updated `paper/sections/discussion.tex` to link to `sec:tp` and `sec:moe`.
  - Re-ran `jpt.analyze`, `jpt.published`, and `jpt.paper`. All 5 extension sections are now active
    (`\ReadyContext`, `\ReadyOutLen`, `\ReadyOpen`, `\ReadyTp`, `\ReadyMoe`).
  - Compiled paper (`bash paper/build.sh`): 12 pages, 0 LaTeX warnings, 0 undefined references, 0 overfull boxes.
  - Rendered preview pages (`paper/preview/page01.png`..`page12.png`).
* Next: commit changes; optional Drive backup update (`bash scripts/backup_drive.sh`).

### 2026-11-06 — CP14: E12 incomplete (resubmitted); A100 branch results noted here
* Commit 98c6f7d (2026-10-30, not yet pushed) added **E12 model size** (`configs/e12_modelsize.yaml`: Qwen2.5
  0.5B/1.5B/3B x {bf16, int4} x 5 batches x 2 phases x 3 reps; 8B points come from the main grid) and **E13
  serving engine** (`configs/e13_framework.yaml`, HF backend `scripts/hf_serve`). The 30 Oct jobs
  (`scripts/worker_e12.sbatch`, `burst` QOS, 4 h) all ended on time limits:
  - E12 L40S: bf16 0.5B/1.5B/3B and int4 0.5B complete; int4 1.5B 25/30 (+1 run failing the 5% gate), int4 3B 21/30.
  - E12 A6000 (13728806, ins094) and RTX PRO 6000 (13728816, ins046): **0 runs**. Every vLLM start failed:
    A6000 always `Model architectures ['Qwen2ForCausalLM'] failed to be inspected` (~25 min per attempt);
    RTX PRO 6000 once the same, then `Engine core initialization failed`. The L40S also hit the engine-core error once
    per group and passed on retry, so it is intermittent, not GPU-specific. Root cause unknown: the harness
    overwrites the vLLM log on each retry (`server.rs` `File::create`), and the subprocess stderr is not in the tail.
  - E13: l40/l40s 0.5B complete, 1.5B 2-3/30; rtxpro6000 0.5B 29/30 (the HF backend runs on that node).
  - **Paper is ahead of the data**: `sections/results_e12.tex` + `tables/modelsize.tex` (98c6f7d) were written on the
    partial L40S data. Recheck every E12 claim (esp. "INT4 gain grows with size", which leans on 3B INT4) after completion.
  - All 166 E12 runs used harness binary 5423d04ea1d1 (commit 85dba01, dirty = the uncommitted E12 code); the binary
    is unchanged now, so new E12 runs are like for like. Do not rebuild the harness until E12 is done.
* **A100 (branch `origin/a100-experiments`, head cea577b; runs on a standalone VM; A100 work stopped for now, the
  remaining sweeps run there later).** NVIDIA A100-SXM4-40GB, 400 W cap, driver 580.82.07 (CUDA 13.0), container
  host (`/content/jpt`, Colab-style), harness binary ec67b65e3ce4 (built on the VM; all A100 runs). vLLM 0.30.0+cu129,
  torch 2.13.0+cu129 as on Insomnia, but transformers 5.22.0/5.22.1 (Insomnia 5.19.0). Raw data is only in
  `results/backups/a100_snapshot_latest.tar.gz` on that branch (snapshot 2026-10-30 20:59); **not unpacked into main's results/**.
  - Done on the A100: E0 sensor (`results/sensor/a100/`, update period 100 ms, 10-90% rise 0.2 s; counter-polling test
    not run); E3 180/180; E5 int4-kv16 60/60; E6 bf16-mem24 36/36 (max batch Granite 10, Llama 13); E8 12 runs
    (Granite BF16, rep 0 only). 288 runs, 0 invalid, max |trace/counter| 2.61%. Granite BF16 batch 64 -> capacity point 61
    (40 GB card). E7 failed at start (missing `cache/prompts/granite-3.3-8b_wikitext_2048x128_s0.u32` on the VM);
    E9, E4 accuracy, E12, E13 not run.
  - Results (mean over 3 reps, A100 / A6000): decode BF16 0.48-0.61x, FP8 0.51-0.69x, INT4 0.59-0.80x;
    prefill 0.61-0.78x. A100 / L40S: decode BF16 0.55-0.65x, INT4 0.74-0.96x; prefill BF16 0.83-1.00x but
    FP8/INT4 prefill 1.20-1.60x (A100 has no FP8 tensor cores; L40S does). Including the A100 would raise the GPU
    factor well above the paper's 1.19x and change the Shapley split; the paper does not include it yet.
  - Before the A100 enters the analysis: (a) its INT4 checkpoints were re-quantized on the VM (GPTQ calibration in
    `results/logs/quant_*_int4.log` of the tarball), so compare SHA-256 with `models/MANIFEST_checkpoints.json` or state
    it; (b) state the transformers version difference and the non-Insomnia host; (c) the tarball in git bypasses rule 7
    (unpack to `results/` on the analysis machine, do not merge the tarball into main).
* Submitted 2026-11-06 (`-p short --qos=h012 --time=12:00:00`, overriding the script's burst/4 h): E12 L40S workers
  13822280-81; diagnostic `jpt-debug` jobs 13822278 (A6000), 13822279 (R6000) (one-off script copied to
  `results/logs/slurm/debug_vllm.sbatch.txt`; inspects Qwen2ForCausalLM with the subprocess stderr, then one full
  `vllm serve` start with its own log `results/logs/debug_vllm__qwen2.5-0.5b__<job>.log`). Not measurements.
* Next: (1) read the debug output, fix the A6000 vLLM start, then submit A6000 E12 workers (6 groups, ~1.5 h each);
  (2) when L40S + A6000 E12 are complete: `jpt.analyze`, `jpt.paper`, recheck `results_e12.tex`, build, render pages;
  (3) E13 1.5B groups (not yet resubmitted); (4) A100: unpack + provenance checks above, later sweeps on the VM.

### 2026-11-06 18:00 — CP14b: vLLM start diagnosis; A6000 E12 workers submitted
* Diagnostic 13822278 (A6000, ins086): Qwen2ForCausalLM inspection OK (vLLM import 235 s from GPFS), `vllm serve`
  healthy after 251 s. So the 30 Oct A6000 failures were confined to ins094 that evening (all 6 attempts; cause not
  recorded). The E12 A6000 workers exclude ins094 as a precaution (`--exclude=ins082,ins058,ins094`).
* Diagnostic 13822279 (RTX PRO 6000, ins046): reproducible **segfault in `cuModuleLoad`** while the EngineCore loads
  a Triton/Inductor-compiled kernel during torch.compile (log `results/logs/debug_vllm__qwen2.5-0.5b__13822279.log`).
  Blackwell sm120 + Triton 3.7.1 + driver 575.57 (CUDA 12.9); not model-specific. vLLM has never run on this card
  here (the main grid never got a node), so E12 on it would have no 8B counterpart: **E12 = L40S + A6000 only**.
  A fix would mean e.g. `TRITON_PTXAS_PATH` to a CUDA 12.9 ptxas, or eager mode (different kernels, not like for like).
* Submitted: E12 A6000 workers 13822538-41 (`-p short --qos=h012 --time=12:00:00 --constraint=A6000
  --exclude=ins082,ins058,ins094 scripts/worker_e12.sbatch`); L40S 13822280-81 still pending.
* Next: as in CP14 (when E12 is complete: analyze, paper, recheck results_e12.tex, build, render, commit).

### 2026-11-06 21:50 — CP14c: the "start failures" are startup timeouts; E12 timeout raised to 3600 s
* L40S workers 13822280 (ins057; finished 1.5B INT4, exited) and 13822281 (ins061; 3B INT4 at r2, 24/30) needed 4-5
  attempts per vLLM start; the successful starts took 1489 s and 1369 s (limit 1500 s). Timeline of a good start:
  CLI import 8.5 min before the banner, 9.5 min to EngineCore (inspection subprocess + EngineCore re-import vLLM),
  then load+compile+graphs 4.5 min. So the "Qwen2ForCausalLM failed to be inspected" / "Engine core initialization
  failed" / cv2 / transformers import tails were the harness killing a slow start at 1500 s (each failed attempt
  lasted ~25 min), not model or GPU faults (the RTX PRO 6000 segfault, CP14b, is a separate real fault).
  The 251 s start in diagnostic 13822278 was a quiet-GPFS moment. Fix: `server.startup_timeout_s: 3600` in
  `configs/e12_modelsize.yaml` (startup only; not part of run ids or measurements; picked up by the pending A6000
  workers 13822538-41 when they start).
* **Trace/counter at prefill batch 1 on Qwen2.5-1.5B (L40S):** all 6 reps (bf16 + int4) at 2.1-6.3%; int4 r1 (6.28%)
  and r2 (5.94%) fail the 5% gate and are excluded (rule 3; not rerun: systematic). Requests are ~20 ms power pulses
  that the 100 ms trace aliases; the counter (Zeus, headline) is unaffected. That cell has 1 valid rep (r0).
  The E12 paper text must state this exclusion.
* Next: as in CP14.

### 2026-11-07 03:00 — CP15: E12 COMPLETE on A6000 + L40S; paper rebuilt; E13 held out of the paper
* The last E12 group (A6000 Qwen2.5-0.5B BF16) had 6 failure records from ins094 (30 Oct), so the worker refused it
  (`worker.rs`: >= 6 failures). `scripts/grid_group.sbatch <gpu> <config> <model> <prec>` runs one named group with
  `jpt grid` and the same board fingerprint (failure records kept): job 13825566 (ins093), 30/30 runs in 74 min.
  Slurm shows FAILED 0:13 after "complete" = SIGPIPE at exit, harmless (as for the workers).
* `jpt status --config configs/e12_modelsize.yaml`: all 12 groups complete (6 A6000 + 6 L40S), 360 runs, 2 excluded
  (L40S Qwen2.5-1.5B INT4 prefill b1 r1/r2, CP14c). A6000 max |trace/counter| 0.82%. One harness binary 5423d04ea1d1.
* E12 results (decode J/token; `results/analysis/ext/e12_modelsize.csv`, `paper/tables/modelsize.tex`):
  INT4 gain at b1 rises with size on both GPUs: A6000 1.41 / 2.00 / 2.18 / 2.67-2.87 (0.5B / 1.5B / 3B / 8B), L40S
  1.43 / 2.23 / 2.49 / 2.96-3.00; at b64 A6000 1.12 -> 1.63-1.70, L40S 1.28 -> 1.86-1.88. Power-law exponent of BF16
  J/token vs params: A6000 0.87 (b1) / 0.83 (b64), L40S 0.92 / 0.91. BF16 batch gain 1->64: 23-30x, non-monotonic in
  size (peaks at 3B on both). MoE / Qwen2.5-3B INT4: 1.15-1.16x at b1, 2.4-2.8x at b64.
* Paper: every E12 sentence rechecked against the final macros. Fixed: the exclusion explanation (request length
  alone does not explain the L40S 1.5B prefill gap: 0.5B prefill requests are shorter, 10 ms vs 20 ms, and agree
  within 0.3%; trace > counter in all 6 reps); method provenance sentence (now E7-E13, 1{,}962 runs, 2 binaries,
  and it names the one harness edit in the dirty E12/E13 tree: optional `server.exe`, used only by E13);
  "Five further experiments" -> workload (E7-E11), model size (E12), engine (E13).
* **E13 held out of the paper** (`HOLD = {"Framework"}` in `src/jpt/paper.py`): with this analysis run all E13 macros
  existed, so `\ReadyFramework` would have shown `results_e13.tex` and the abstract clause for the first time. Their text
  contradicts the macros (claims batching "invariance" / "replicates the exact batch amortization curves ... within
  4-100%" while the HF batch 1->16 gain is 1x vs vLLM 24x; HF/vLLM J/token 1.5-65x), and E13 1.5B groups are incomplete.
  The E13 sentences in intro, discussion ("neither artifacts of vLLM ... fundamental properties of GPU memory
  hierarchies") are now inside `\ifdefined\ReadyFramework`; method says E13 is not complete. Nothing was deleted.
  To show E13: finish its groups, rewrite results_e13.tex + those clauses against the macros, remove "Framework" from HOLD.
* Build: `pdflatex` is NOT installed on the login nodes (2402-login-001/002); it is on compute nodes (/usr/bin, TeX
  Live 2020). `bash paper/build.sh` runs the analysis and then stops at pdflatex on a login node; run the LaTeX passes with
  `srun -A edu -p short --qos=h012 -c 2 --mem=4G -t 15 --exclude=ins082,ins058 bash -c 'cd paper && pdflatex ... '`
  (same four commands as build.sh). Result: 14 pages, 0 undefined refs, 0 overfull boxes; pages rendered and checked.
* Not touched (flag for a human): Fig. 7 (E10 TP) has a clipped legend; the A100 branch data is still not in the analysis.
* Next: (1) E13: resubmit 1.5B groups (`configs/e13_framework.yaml`; stale claims from 13728805/07/18 are re-claimable),
  then rewrite its text as above; (2) A100 (CP14 provenance checks, sweeps on the VM later); (3) Drive backup
  (`bash scripts/backup_drive.sh`) now that E12 raw data is final; (4) human: verify the Q2 published figures.

### 2026-11-07 15:30 — CP16: E13 redesigned (vLLM vs SGLang vs llama.cpp); 12 groups queued
* User (2026-11-07): "I would like 3 serving engines, llama.cpp, vLLM, SGLang". The HF-backend E13 (configs/e13_framework.yaml)
  is retired: its runs stay in results/raw (exp e13, precision bf16) but are not analysed; its generated outputs were removed.
* Design (`configs/e13_engines.yaml`, exp e13): main-grid workload, batches, phases, 3 reps; BF16, same weights; models
  Qwen2.5-0.5B, Qwen2.5-1.5B, Llama-3-8B; GPUs A6000 + L40S. Engines are precision keys `bf16-sglang`, `bf16-llamacpp`
  (run ids distinct from the HF runs). vLLM = E12 runs (Qwen2.5) and main grid (Llama-3-8B), same GPUs. 12 groups.
  Harness binary unchanged (5423d04ea1d1): `server.exe: scripts/engine_serve` maps the vLLM-style args to each engine
  (context per request 2176, 64 seqs, prefill budget, mem fraction, no prefix cache, seed; unknown args = error).
* SGLang: `.venv-sglang` (`bash scripts/setup_python.sh sglang`), **0.5.19** = last release with CUDA 12.9 kernels
  (sglang-kernel 0.4.6.post1+cu129 from GitHub; PyPI kernels >= 0.4.7 link libcudart.so.13, need driver >= 580). Same torch
  2.13.0+cu129 / FlashInfer 0.6.18.post1 (+ cu129 AOT cache) as the vLLM venv; overrides in `envs/sglang-overrides.txt`
  (cuda-python 12.9, torchvision 0.28.0+cu129: 0.29.2 broke the import with "torchvision::nms does not exist").
  Default attention backend on sm86/89 = FlashInfer. Import verified on an A6000 node; not yet run on a GPU.
* llama.cpp: tag **b12189**, `scripts/build_llamacpp.sh` (static, sm86;89) with the A6000 nodes' system CUDA 12.9 toolkit
  (`cuda/12.3` module points to a toolkit missing on most nodes; pip nvcc wheels ship only ptxas; build with CPUs only on an
  A6000 node: `srun ... --constraint=A6000` without --gres). Runtime cudart/cuBLAS 12.9 from the serve venv (LD_LIBRARY_PATH in
  engine_serve). cpp-httplib keep-alive raised to 1 h, no per-connection cap (smoke: every batch-64 run lost a request,
  "error sending request", on keep-alive connections the server was closing after 5 s; uvicorn has no request cap).
  Flags: `-np 64 -c 64*2176` (per-slot KV, 2304 tokens after llama.cpp's padding), `-ngl 999 --fit off --no-cache-prompt
  --cache-ram 0`. BF16 GGUFs: `scripts/convert_gguf.sh` (llama.cpp's converter in `.venv-gguf`), `cache/gguf/`, SHA-256 in
  `models/MANIFEST_gguf.json`.
* Smoke tests (`cache/smoke_e13/`, not results/): A6000 llama.cpp b1 OK (exact token counts, so no extra BOS on Llama-3;
  Llama-3-8B decode b1 6.95 J/tok = vLLM's 6.95; Qwen2.5-0.5B b1 0.72 vs vLLM 0.63; b64 0.115 vs 0.027 at only 104 W) before the
  keep-alive fix. **ins091 (A6000): NVML energy counter returns NOT_READY (code 27)**; excluded in worker_e13.sbatch.
* Slurm: priority = fair-share only (QoS/partition factors are 0; short and burst share nodes and tier). A6000 is the most
  contested GPU. Queued 2026-11-07 15:00 on `burst --time=04:00:00` (jobs requeue on time limit): workers 13832436-38
  (A6000 sglang), 13832439-41 (A6000 llamacpp), 13832442-44 (L40S sglang), 13832445-47 (L40S llamacpp), each
  `--precisions <engine>`; A6000 smoke 13831744 (sglang), 13831927 (llamacpp). Estimates: L40S 18:27 Nov 7 to 02:25 Nov 8;
  A6000 Nov 9-10.
* E13 paper section stays on HOLD (`HOLD` in `src/jpt/paper.py`); analysis already rewritten (`engines_table`, `plot_engines`,
  `paper_ext.framework` -> `\Engine*` macros, `tables/engines.tex`); `results_e13.tex` text still the old HF text: rewrite it
  against the macros, then remove "Framework" from HOLD.
* Next: (1) `jpt status --config configs/e13_engines.yaml`; read `results/logs/slurm/jpt-e13_*.out` (batch-64 runs, token counts,
  trace/counter); failures in `results/logs/failures/e13__*`; (2) if an engine fails systematically, cancel its workers, fix,
  resubmit; (3) when the L40S groups are done: analyze, look at the figure, write results_e13.tex (or L40S only if the A6000
  is still queued); (4) A100 and Q2 verification as before.

### 2026-11-08 04:00 — CP17: SGLang + ablation complete; llama.cpp prefill hang = scheduler starvation, fixed; workers queued
* **SGLang complete** (6 groups x 30, A6000 + L40S x Qwen2.5-0.5B/1.5B/Llama-3-8B, 0 excluded). Decode J/token within
  0.960-1.00x of vLLM up to batch 28; at batch 64 0.5B 1.35x (A6000) / 1.44x (L40S), 1.5B 1.17x / 1.02x, 8B 1.00x / 0.970x.
  Cause: SGLang's default decode CUDA graphs stop at batch 32 on 35-60 GB cards. **Ablation complete**
  (`configs/e13_sglang_graphs.yaml`, key `bf16-sglang-cg64`, decode b64, 3 reps, 6 cells; A6000 job 13833864 shows FAILED =
  SIGPIPE after "worker done"): graphs to 64 -> 0.939-1.01x of vLLM, gain 1.01-1.42x. Prefill SGLang/vLLM 1.01-1.24 at b1,
  0.944-1.05 from b4.
* **llama.cpp prefill batch 64 never finished**, with both HTTP patches. Server log (quick tests 13835187 L40S, 13835188 A6000,
  `cache/smoke_e13/quick64_*`): 61-63 slots stuck "processing" for the whole 20 min while slots 0-2 served ~52-68K requests.
  `update_slots` fills the logical batch (-b, default 2048 = two 1,024-token prompts) in slot-index order, and freed low-index
  slots are refilled first by the closed loop -> starvation. Not the HTTP patch (the earlier "2-3 in flight" diagnosis was this).
  Fix: `engine_serve --llamacpp-batch-size N` -> `-b N`; new key **`bf16-llamacpp-fullbatch`** (-b 139264 = 64 x 2176 = KV size);
  physical batch unchanged. The 14 `bf16-llamacpp` runs (two builds: b60bbb return-true patch; none from bacf850a) are kept, not
  analysed (`extensions.ENGINE_OF`; provenance.csv `analysed=False`; macros `\NEngineRetiredLlamacpp`, `\NEngineRetiredHf` = 99 HF runs).
* Build in use: llama-server sha256 bacf850a (Connection: close patch, no OpenSSL), commit 7b1518b. Decode b64 passes on both GPUs.
* llama.cpp decode is host-bound at high batch (retired runs: 0.5B A6000 990 tok/s at b16, 1,100 at b64; quick test L40S b64 at
  100 W vs 88 W idle). Diagnostic 13835508 (`cache/smoke_e13/diag_bs.*`): decode b64 with CPU (default) vs GPU
  (`--backend-sampling`, experimental) sampling on one node. Use it only to explain, not as a result, unless rerun as an ablation.
* Queued: quick tests 13835469 (L40S), 13835470 (A6000) for the new key (prefill + decode b64, 20 min cap); workers
  13835471-73 (L40S), 13835474-76 (A6000), `-p short --qos=h012 --time=08:00:00 scripts/worker_e13.sbatch --precisions
  bf16-llamacpp-fullbatch`. **If a quick test hangs in prefill, scancel the workers.**
* Paper: method E13 paragraph rewritten (engines, mappings, both llama.cpp deviations, retired runs); results_e13.tex rewritten
  for SGLang + ablation (llama.cpp paragraph still to write); "Framework" still in HOLD.
* Next: (1) quick-test + diagnostic results; (2) when the 6 llama.cpp groups are complete: analyze, paper, write the llama.cpp
  paragraph + abstract/intro/discussion clauses (inside `\ifdefined\ReadyFramework`; current clauses are the old HF claims and must
  be rewritten), remove "Framework" from HOLD, build via srun pdflatex, render, README, commit.

### 2026-11-08 10:15 — CP18: E13 COMPLETE (vLLM vs SGLang vs llama.cpp + two ablations); E13 in the paper
* All E13 groups complete, 0 excluded (`jpt status --config configs/e13_engines.yaml` / `e13_sglang_graphs.yaml` /
  `e13_llamacpp_sampling.yaml`): SGLang 180, llama.cpp (`bf16-llamacpp-fullbatch`) 180, SGLang graphs-to-64 18, llama.cpp
  GPU sampling (`bf16-llamacpp-gpusampling`, decode b1/16/64) 54 = 432 analysed runs. Retired, kept, not analysed: 99 HF + 14
  `bf16-llamacpp`. Quick tests 13835469/70 passed (prefill b64 ends with -b = KV size). Workers 13835471-76 (llama.cpp) and
  13835689/90 (ablation) all "worker done"; Slurm FAILED 0:13 = SIGPIPE. One harness binary 5423d04ea1d1; llama-server bacf850a.
* llama.cpp results (decode, vs vLLM same cell): b1 0.939-0.987x (8B), 1.05-1.39x (Qwen2.5); b64 1.21-1.32x (8B), 1.97-7.86x
  (Qwen2.5); batch gain 4.19-20.8x (vLLM 23.1-28.3x). Qwen2.5 b64: 95-114 W (idle 69-92 W; vLLM 267-299 W), 594-1,082 tok/s
  regardless of size (8B 737-798) = host-bound. 8B b16/b28: 0.80-0.98x vLLM's power, 0.45-0.51x its tok/s, 1.91-2.27x J.
  Prefill 1.20-1.65x (b1), 1.24-2.21x (b>=4).
* GPU-sampling ablation: Qwen2.5 J falls 1.39-3.47x at b64, 1.67-2.35x at b16 (most for 0.5B), to 1.42-2.27x vLLM; 8B 1.48-1.80x
  at b16 (so the 8B mid-batch gap is partly host time although power is near vLLM's), <=1.07x at b64; batch gain 12.6-22.5x.
* Paper: E13 un-held (`HOLD = set()` in src/jpt/paper.py). results_e13.tex: SGLang, llama.cpp, "What carries over" (batch gain
  for 8B 20.4-27.7x across all three engines; for small models it needs an engine that keeps the GPU fed). Old "engine-invariant /
  fundamental GPU memory hierarchy" claims in abstract, intro (v), discussion replaced by macro-backed statements. Method: both
  ablations. New macros in paper_ext.framework (Small/Eightb ranges, power ratios, GPU-sampling per size); E13 table/macros keep
  trailing zeros (15.0, 0.0200). Fig. 10 (E13) is page-wide 2x3 with plain tick labels; Fig. 7 (E10) legend no longer clipped and
  the two models have distinct markers. Build: 15 pages, 0 undefined refs, 0 overfull boxes; pages rendered and checked.
* Not touched: Table 9 (model size) still prints "0.02", "26x" (generic fmt drops trailing zeros); A100 branch data; Q2 human
  verification; Drive backup of the final raw data (`bash scripts/backup_drive.sh`).
* Next: (1) Drive backup; (2) A100 (CP14); (3) human: verify Q2 published figures.

### 2026-11-09 — CP19: all experiments confirmed complete; midpoint progress report (one page)
* `jpt status` on every config (main, e7..e13): every analysed group complete. Main grid 756 runs, 0 excluded;
  E7 954, E8 195, E9 144, E10 90, E11 120 (0 excluded); E12 12/12 groups (2 excluded, CP14c); E13 SGLang +
  llama.cpp-fullbatch 12/12 groups, cg64 + gpusampling ablations 6/6 each. Incomplete rows are only the retired
  E13 keys (HF `bf16`, first-build `bf16-llamacpp`), kept and not analysed. No jobs since 2026-11-08 09:48.
  Each `jpt status` reads all ~3,300 raw JSONs on GPFS (~1-2 min per config from the login node).
* `literature/published_figures.csv`: all 21 rows are now `status=verified` (by ssb2234).
* New `report/` (user request: one-page midpoint report, "taxonomy of approaches and first comparison results",
  framed by datacenter power planning): `progress.tex` (numbers = `paper/generated.tex` macros),
  `progress.bib` (NERC Jan 2025 incident review of the 10 Jul 2024 1,500 MW load loss; PJM Inside Lines
  2026-08-11 on the 22 Jul 2026 ~3,800 MW event; IEA Energy and AI; HPCwire/TechInsights 98% share),
  `progress_figure.py` -> `fig_levers.pdf`, `build.sh` (run via srun; pdflatex only on compute nodes).
  No documented brownout has been caused by datacenter demand; the report cites load-loss near-misses instead.
* Next: (1) A100 (CP14); (2) if wanted, carry the datacenter-power framing into paper/sections/intro.tex;
  (3) Drive backup.

### 2026-11-21 — CP20: power dynamics (steps, ramps, swings) from the existing traces; not yet run on Insomnia
* User picked improvement 2 of a list (goal 4, datacenter power planning): read load steps, ramp times and swings from the
  100 ms traces already in `results/traces` (no new measurements; rule 2: read only).
* New `src/jpt/power_dynamics.py` (`python -m jpt.power_dynamics`; also called at the end of `jpt.analyze`) ->
  `results/analysis/power/` (power_runs/cells/steps/swing.csv, figures/power_traces.png + power_swing.png, report.md;
  per-run cache `power_runs_cache.csv`, invalidated by `VERSION`). Valid runs only. Metrics in the module docstring:
  step_on (window mean - idle), rise_s (to 80% of the step), fall_s (80% of the drop), settle_s (within 2% TDP of the
  idle floor), 1 s swing (largest change between consecutive 1 s means). Tests: `tests/test_power_dynamics.py`.
* **Sensor limit drives the framing:** E0 step rise_90 is ~1.0-1.09 s on A6000/L40S/L40/RTX PRO 6000 (A6000 reading also
  updates only every 0.5 s), so swings are on 1 s bins and all rise/drop times are upper bounds ("as fast as the sensor shows").
* Dry run on the A100 snapshot only (Insomnia unreachable from this laptop: SSH times out, VPN): 288 runs; idle->load step
  42-87% of TDP, rise <= 0.57 s, 80% drop <= 0.25 s, then a ~2 s plateau before the idle floor (two-stage drop, hence
  settle_s); post/pre idle 0.99-1.07 (no lasting elevation). Closed-loop decode b64 shows synchronized waves (prefill burst
  ~1.0x TDP, decode ~0.78x); 1 s swing median: decode b1 6%, peak 29% at b16, prefill b1 15%, b64 6% of TDP.
* Paper: `paper_ext.power` -> `\Pow*` macros + `tables/power.tex`; new `sections/results_power.tex` (input from
  results_ext.tex under `\ReadyPower`) and a clause in discussion.tex "Measurement boundary". **"Power" is in HOLD**
  (`src/jpt/paper.py`): the text was written on the A100 snapshot; its directional statements (batch-1 decode "steady",
  "batched decode swings more", wave synchronization) must be checked against the A6000/L40S/L40 numbers before showing it.
* Local analysis env (this Mac's conda numpy is broken): `PYTHONPATH=src uv run --no-project --python 3.12 --with pandas==3.0.6
  --with numpy==2.3.5 --with matplotlib==3.11.2 --with pyyaml==6.0.3 --with pytest==9.1.1 python -m pytest -q`.
* User: do not push for now (commit locally only).
* Next: (1) on Insomnia: `python -m jpt.power_dynamics` (first pass reads ~3,300 traces from GPFS; then cached), look at
  `results/analysis/power/report.md` + figures; (2) recheck every sentence of results_power.tex against the macros, remove
  "Power" from HOLD, `python -m jpt.paper`, LaTeX via srun, render pages; (3) then items 1 (planning units) / 7 (A100) of the list.

### 2026-11-21 — CP20b: power variability vs time between output tokens (uncommitted, per user)
* User asked to visualize power variability vs time between output tokens, and not to commit yet. Changes are in the
  working tree only: `src/jpt/power_dynamics.py` (`tpot_table`, `plot_tpot`; outputs `power_tpot.csv`,
  `power_tpot_corr.csv` (Spearman per GPU), `figures/power_tpot.png`), `src/jpt/paper_ext.py` (`\PowTpot*` macros),
  `paper/sections/results_power.tex` (paragraph + page-wide Fig. `fig:powertpot`; section still on HOLD), new test.
* Per decode cell (closed-loop main grid + E9 open loop): p50 TPOT (x, log) vs 1 s CV of power and largest 1 s change / TDP.
  TPOT (7-30 ms) is far below the ~1 s sensor response, so this compares runs, not tokens.
* A100 dry run: variability rises then falls with batch (CV 1.3-3.0% at b1, 8.6-12.1% at b28, 2.5-9.3% at b64), so TPOT
  and variability are not monotonic (Spearman 0.18); INT4 reaches the same CV at ~half BF16's TPOT. Check on Insomnia data.

### 2026-11-21 — CP21: appendix figures (uncommitted, per user: do not commit or push yet)
* New `paper/sections/appendix.tex` (input after the bibliography in main.tex), figures in the order the user asked:
  power + throughput vs batch, E7 prefill + E8 output length, latency-target frontier, trace-vs-counter histogram,
  repetitions/boards (app_variation), Shapley per path, prefill share of decode J/token, accuracy vs energy, KV capacity,
  sensor E0 (step response + counter polling). Captions quote only design constants; data numbers stay in figures/macros.
* New `src/jpt/appendix.py` (`python -m jpt.appendix`; also called at the end of `jpt.analyze`) builds the six app_*.png
  from tracked analysis CSVs + results/sensor + results/boards (so it runs on a laptop), and `accuracy_energy.csv`.
  `GPU_COLORS`/`GPU_MARKERS` now live in analyze.py (validated palette: A6000 violet, L40S red, L40 yellow, RTX PRO green).
* Fixed `analyze.plot_agreement`: it cycled 2 colors over 3 GPUs (A6000 and L40S both blue, L40 hidden); now step
  histograms in GPU colors with run counts. Regenerated from results/analysis/runs.csv (756 runs, max 1.67%).
* Not built: no pdflatex on this Mac (build via srun on Insomnia, CP15). Next: build, check appendix float placement
  (11 figures, mostly figure*), render pages.

### 2026-11-21 — CP22: Fig. 1 redrawn; paper prose rewritten in a classic systems-paper voice
* Fig. 1 (measurement architecture, `docs/figures/make_diagrams.py` `hld()`): job container, GPU layer, straight
  arrows, one short line per box. Pushed to main as 20584ef.
* User: commits go to **main**, author/committer `Soumil Baldota <soumilbaldot@gmail.com>`, one-line message, no
  Co-Authored-By trailer.
* Paper prose rewritten (all main-text sections; appendix unchanged): requirements-first methodology, contribution
  list + roadmap in the intro, "Lessons from measuring GPU energy" + "Limitations" in the discussion. Every macro,
  label, ref and \ifdefined guard kept (checked against the old files). Built here (TeX Live via apt): 21 pages,
  0 undefined refs, 0 overfull boxes.
* Open: the abstract prints "1.81--1.81x" (Ctx*PrecGainMaxK range collapses at N=1, see CP11); results_e10.tex still
  has hand-typed numbers (474 W, 3.73/7.30 J, 0.435 J, 560 W, 23-25/13-14 ms, 4-19%) instead of macros.
