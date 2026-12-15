# SLLM Final Project: Separating Sources of Energy Efficiency in LLM Inference

> **Course:** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team

- **Team ID:** [TXX]
- **Theme:** [Theme number and name, e.g., Own theme: Energy-Efficient LLM Inference]
- **Members:**
  - Soumil Baldota (`ssb2234`, GitHub: [@soumilbaldota](https://github.com/soumilbaldota))
  - Ansen Shia (`as8008`, GitHub: [@ans3n](https://github.com/ans3n))

### Contribution statements

- **Soumil Baldota:** Designed and implemented the Rust measurement harness, Slurm experiment pipeline, and Python analysis/paper-generation scripts (`harness/`, `src/jpt/`, `scripts/`); ran the main grid (E0–E6) and extensions (E7–E13) on Columbia's Insomnia cluster; transcribed and verified the published accelerator figures (Q2, `literature/`); and drafted the main paper sections.
- **Ansen Shia:** Implemented the power-dynamics analysis and unit tests (`src/jpt/power_dynamics.py`, `tests/test_power_dynamics.py`); built the diagnostic appendix figure suite and accuracy–energy analysis (`src/jpt/appendix.py`, `paper/sections/appendix.tex`); and contributed to literature review, experimental analysis, and paper editing.

## Links

| Item | Link |
| --- | --- |
| Repository | https://github.com/soumilbaldota/jpt |
| Final paper | [`deliverables/T[XX]_SLLM_Final_Paper.pdf`](deliverables/) |
| Final presentation | [`deliverables/T[XX]_SLLM_Final_Presentation.pptx`](deliverables/) |
| Experiment tracking (optional) | Logs, configs, and analysis CSVs in [`results/`](results/) (full raw/trace backups on Google Drive; see Section 7) |

---

## 1. Theme and questions

Once an LLM is deployed, the energy spent per generated token (J/token) determines both operating cost and how many users a power-limited data center can serve. Because autoregressive decode is memory-bandwidth bound, three levers reduce J/token—batching, lower numeric precision, and hardware specialization—yet published comparisons routinely change all three at once and measure power at incompatible boundaries. We answer two questions: **(Q1)** how much does J/token change with GPU type, precision, and batch size when each lever is varied with the other two held fixed, and **(Q2)** how do our measured GPU figures compare with published figures for specialized accelerators (NorthPole, WaferLLM, SHIP, TPU v4) once model size, batch, and measurement boundary are lined up?

**Changes since the proposal:**
1. *GPUs:* Columbia's Insomnia cluster has RTX A6000, L40S, and L40 GPUs rather than an L4, so we anchor the hardware comparison on the RTX A6000 and emulate the L4's 24 GB memory budget in E6.
2. *Energy counter polling:* Polling NVML's energy counter every 100 ms caused under-reporting on the RTX A6000 (−11% at 100 ms, −90% at 1 ms), so every run reads the counter only at window edges (via Zeus) and cross-checks it against an independent 100 ms power trace.
3. *Rust harness:* The load generator and NVML sampler were implemented in Rust (`harness/`) so the measurement process never opens a CUDA context and adds negligible CPU load; Python handles analysis, quantization, and accuracy evaluation.
4. *Llama weights:* Llama-3-8B is served from a byte-identical ungated mirror (`NousResearch/Meta-Llama-3-8B`, SHA-256 verified against Meta's LFS pointers).
5. *Extensions E7–E13:* Added after midpoint review to test context length (E7), output length (E8), open-loop Poisson arrivals (E9), 2-GPU tensor parallelism (E10), MoE serving with Qwen3-30B-A3B (E11), dense model scaling 0.5B–8B (E12), and serving engines vLLM vs. SGLang vs. llama.cpp (E13).

## 2. Map of the field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| Serving engines & continuous batching | Amortizing off-chip weight reads across concurrent decode requests | vLLM (Kwon et al., SOSP '23) |
| Post-training quantization | Shrinking weight bytes moved per token and KV-cache footprint | GPTQ (Frantar et al., ICLR '23), AWQ (Lin et al., MLSys '24) |
| Specialized inference accelerators | Eliminating off-chip HBM energy via on-chip SRAM or wafer-scale weights | NorthPole (Modha et al., Science '23; Appuswamy et al., HPEC '24; DeBole et al., '25), WaferLLM (He et al., OSDI '25), SHIP (Bitar et al., MLSys '26), TPU v4 (Jouppi et al., ISCA '23) |
| Energy measurement & benchmarking | Avoiding TDP overestimation, sensor lag/bias, and inconsistent boundaries | Zeus (You et al., NSDI '23), Yang et al. (SC '24), MLPerf Power (Tschand et al., HPCA '25), ML.ENERGY (Chung et al., NeurIPS '25), Samsi et al. (HPEC '23), Fernandez et al. (ACL '25), Elsworth et al. (Google '25) |

## 3. Methods and setup

| Method | Category | Why we chose it | Implementation and version |
| --- | --- | --- | --- |
| Baseline: BF16, batch 1 (RTX A6000) | Reference point | Unquantized, unbatched serving baseline on Ampere GPU | `vllm 0.30.0+cu129` |
| Continuous batching (batch 4, 16, 28, 64) | Serving & batching | Isolates weight-read amortization (batch 28 matches NorthPole) | `vllm 0.30.0+cu129` (`--no-enable-prefix-caching`) |
| Dynamic FP8 quantization | Post-training quantization | Tests 8-bit weights + FP8 tensor cores on Ada (L40S/L40) vs. Ampere (A6000) | `llm-compressor 0.12.0.1` (FP8-dynamic), served in `vllm 0.30.0+cu129` |
| W4A16 INT4 GPTQ (+ INT4 w/ FP16 KV ablation) | Post-training quantization | Tests 4-bit weight compression with Marlin kernels | `llm-compressor 0.12.0.1` (W4A16-GPTQ), served in `vllm 0.30.0+cu129` |
| Hardware generation (RTX A6000 vs. L40 vs. L40S) | Hardware | Isolates GPU architecture/process at fixed model, precision, and batch | NVIDIA RTX A6000 (Ampere), L40 & L40S (Ada Lovelace) |
| Alternative serving engines (E13) | Serving engines | Tests whether batch/precision gains generalize beyond vLLM | `SGLang 0.5.19`, `llama.cpp b12189` |

Every method and the baseline use the same setup:

- **Models & licenses:**
  - `ibm-granite/granite-3.3-8b-instruct` (8.17B, Apache-2.0)
  - `meta-llama/Meta-Llama-3-8B` via byte-identical mirror `NousResearch/Meta-Llama-3-8B` (8.03B, Meta Llama 3 Community License)
  - Extensions: `Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct` and `Qwen/Qwen3-30B-A3B` (Apache-2.0); pinned revisions and SHA-256 digests in [`models/MANIFEST.json`](models/MANIFEST.json)
- **Data or benchmark:** WikiText-103 (CC BY-SA 3.0; 2,048 distinct 1,024-token prompts per model, sent as exact token IDs); quality evaluated via `lm-evaluation-harness` on GSM8K (5-shot strict match), ARC-Challenge (25-shot `acc_norm`), HellaSwag (10-shot `acc_norm`), and MMLU (5-shot `acc`).
- **Software:** `vllm 0.30.0+cu129`, `torch 2.13.0+cu129`, `llm-compressor 0.12.0.1`, `zeus`, `lm-evaluation-harness`, `sglang 0.5.19`, `llama.cpp b12189`, Rust measurement harness (`harness/Cargo.lock`). Exact pinned versions in [`requirements.txt`](requirements.txt) and [`envs/`](envs/).
- **Hardware:** Single-GPU jobs on Columbia Insomnia cluster: NVIDIA RTX A6000 (48 GB, 300 W TDP), L40 (48 GB, 300 W TDP), L40S (48 GB, 350 W TDP); 2× RTX A6000 for E10 tensor parallelism.
- **Fixed settings:** 1,024 prompt tokens + 1,024 output tokens (`ignore_eos`, `min_tokens=1024`), `gpu_memory_utilization=0.90`, `max_model_len=2176`, `max_num_seqs=64`, `max_num_batched_tokens=8192`, prefix caching disabled (`--no-enable-prefix-caching`).
- **Samples and seeds:** Fixed `seed=0` for prompt pool sampling and vLLM decoding; 3 independent repetitions per cell (batch order shuffled per repetition); ≥ 120 s measured window per run (whole requests only); 15 s loaded-model idle baseline + 1 unmeasured warmup wave.
- **Metrics:** Board energy per output token (J/token, total and idle-subtracted via Zeus NVML window), J/request, output tokens/s, TTFT, TPOT, board power (W), KV-cache capacity, and 4-task accuracy (%).
- **Compute used:** 65.3 GPU-hours for the 756-run main grid (E3) on RTX A6000, L40S, and L40 (~245 GPU-hours total including E0–E2, E4–E13 across 2,851 valid runs). All comparisons within each table use the same Insomnia cluster and are anchored to the same-GPU baseline.

## 4. Results

Main grid decode energy (J/output token, mean of 3 repetitions on L40S; full 3-GPU grid in [`paper/tables/j_per_token.tex`](paper/tables/j_per_token.tex)):

| Method (L40S, 1k+1k decode) | Granite-3.3-8B (J/token) | Llama-3-8B (J/token) | Quality (MMLU / GSM8K, Granite) | Source (file) |
| --- | --- | --- | --- | --- |
| Baseline: BF16, batch 1 | 6.32 | 6.19 | 65.0% / 65.0% (L40) | [`paper/tables/j_per_token.tex`](paper/tables/j_per_token.tex) |
| Continuous batching: BF16, batch 64 | 0.267 (23.7×) | 0.235 (26.3×) | Lossless (identical weights) | [`paper/tables/j_per_token.tex`](paper/tables/j_per_token.tex) |
| Dynamic FP8, batch 1 → batch 64 | 3.52 → 0.194 | 3.52 → 0.175 | 64.7% / 68.8% | [`paper/tables/j_per_token.tex`](paper/tables/j_per_token.tex), [`paper/tables/accuracy.tex`](paper/tables/accuracy.tex) |
| W4A16 INT4 GPTQ, batch 1 → batch 64 | 2.14 → 0.144 | 2.06 → 0.125 | 61.6% / 62.8% | [`paper/tables/j_per_token.tex`](paper/tables/j_per_token.tex), [`paper/tables/accuracy.tex`](paper/tables/accuracy.tex) |
| Hardware (A6000 → L40S, INT4 b64) | 0.172 → 0.144 (1.19×) | 0.154 → 0.125 (1.23×) | Same weights | [`paper/tables/j_per_token.tex`](paper/tables/j_per_token.tex) |

**How we measured:** Every run measures 15 s idle power, 1 unmeasured warmup wave, and ≥ 120 s of steady-state closed-loop serving (whole requests only), repeated 3 times with shuffled batch order. Headline energy comes from a Zeus NVML window read at window edges only, cross-checked against an integrated 100 ms `nvmlDeviceGetPowerUsage` trace. Every one of the 756 main-grid runs passes our 5% agreement gate (max discrepancy 1.7%, median 0.057%; run-to-run CV < 1.5%).

**Quality check:** Evaluated 8 `(model, precision, GPU)` checkpoints across GSM8K, ARC-Challenge, HellaSwag, and MMLU (`lm-evaluation-harness`). FP8 stays within −0.5 to +3.8 pp of BF16 (within ~1 pp except +3.8 pp on Granite GSM8K); W4A16 INT4 loses 0.8–5.5 pp (largest drop: −5.5 pp on Llama GSM8K).

**Compared with the papers:**

| System / Paper | Paper reports | We measured (closest cell) | Why they agree or differ |
| --- | --- | --- | --- |
| NorthPole rack (DeBole et al., 2025) | 1.05 J/token (server, 8B, b28) / ≤ 0.44 J/token (card bound) | 0.190 J/token (L40, Granite INT4 b28) | Server boundary includes host/rack overhead (~2×); card bound is close to our batched INT4 GPU |
| NorthPole appliance (Appuswamy et al., 2024) | 0.0237 J/token (card, 3B, W4A4+INT4 KV, b28) | 0.190 J/token (L40, 8B INT4 b28) | 3B vs. 8B model + W4A4/INT4 KV cache + on-chip SRAM architecture |
| NorthPole GPU rows (Appuswamy et al., 2024) | 1.45 J/token (L40S b1) / 0.117 J/token (L40S b28) | 2.02 J/token (L40S b1) / 0.185 J/token (L40S b28) | Paper divides throughput by rated TDP instead of measuring power; different model size (3B vs. 8B) |
| WaferLLM (He et al., 2025) | ~5.57 J/token (WSE-2, Llama-3-8B FP16 b1, inferred from A100 ratio) | 5.90 J/token (L40, Llama-3-8B BF16 b1) | Within ~1.1× at batch 1; WaferLLM's 7× claim compares against 16 A100s at rated 400 W TDP |

**Main finding:** Across 756 validated main-grid runs, **batching (1 → 64) cuts J/token by a median of 18.7×**, **precision (BF16 → INT4) by 2.31×**, and **GPU generation by 1.19×**; an exact Shapley decomposition of the 55× total reduction attributes **76% to batching, 20% to precision, and 4% to hardware**.

## 5. Discussion

The three levers interact according to where memory traffic originates. At batch 1, weight reads dominate, so W4A16 INT4 yields its largest gain (2.6–3.0× on 8B models) and scales up with model size (1.41× at 0.5B → 2.96× at 8B in E12). At batch 64, KV-cache reads and compute overtake weight reads, shrinking the INT4 gain to ~1.7–1.9× while allowing FP8 tensor cores to pay off. Under strict latency targets (25 ms p90 TPOT), BF16 hits the latency ceiling at smaller batch sizes than INT4, widening the effective precision advantage. Across serving engines (E13), SGLang matches vLLM, whereas llama.cpp trails on small models (0.5B/1.5B) at high batch due to CPU sampling bottlenecks. Finally, NVML board energy excludes host CPU, DRAM, and PUE (~1.7–2.4× in production), and frequent NVML energy-counter polling severely under-reports on RTX A6000—highlighting why independent trace cross-checks are essential.

![Factor summary comparing batching, precision, and GPU generation](paper/figures/factor_summary.png)

## 6. Repository layout

```text
.
├── README.md
├── LICENSE                   # MIT License
├── requirements.txt          # pinned Python versions (serve environment)
├── deliverables/             # final paper PDF and presentation slides
├── overleaf/                 # self-contained single-file IEEEtran main.tex + figures/ + refs.bib
├── paper/                    # modular LaTeX sources, generated.tex, tables/, figures/, build.sh
├── harness/                  # Rust out-of-band measurement harness (Cargo.toml, Cargo.lock)
├── src/jpt/                  # Python analysis, Q2 comparison, sensor check, quantization, plotting
├── py/                       # Zeus sidecar for Rust harness
├── configs/                  # experiment YAML configs (main grid + E7–E13)
├── scripts/                  # setup, model download, Slurm sbatch workers, backup
├── envs/                     # pinned lock files for serve, quant, sglang, gguf, llamacpp
├── literature/               # verified published accelerator figures (Q2)
├── models/                   # pinned model revisions and SHA-256 manifests
├── results/                  # sensor logs, board profiles, analysis CSVs & figures
└── tests/                    # pytest unit and harness contract tests
```

## 7. How to reproduce

### Regenerate all tables, figures, and paper numbers from committed analysis data

```bash
git clone https://github.com/soumilbaldota/jpt.git
cd jpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m jpt.paper
```

### Full end-to-end reproduction on a Slurm GPU cluster (Insomnia) or standalone GPU VM

```bash
# Standalone GPU VM (idempotent setup + BF16 grid):
bash scripts/setup_vm.sh --run

# Slurm cluster (full pipeline):
source scripts/env.sh
bash scripts/setup_python.sh serve
bash scripts/setup_python.sh quant
bash scripts/download_models.sh              # pinned revisions, SHA-256 verified
.venv/bin/python -m jpt.workload             # deterministic WikiText-103 prompt pools (seed=0)
(cd harness && cargo build --release && cargo test --release)
for m in granite-3.3-8b llama-3-8b; do
  for p in fp8 int4; do sbatch scripts/quantize.sbatch $m $p; done
done
sbatch --constraint=A6000 scripts/first.sbatch   # E0 sensor check + E2 gate
sbatch scripts/worker.sbatch                     # E3 main grid
sbatch scripts/accuracy.sbatch granite-3.3-8b int4
.venv/bin/python -m jpt.analyze && .venv/bin/python -m jpt.published compare --all
```

**Requirements:** Python 3.10+, Rust 1.75+, CUDA 12.4–12.9 (`+cu129` wheels), NVIDIA GPU with ≥ 48 GB VRAM (RTX A6000 / L40 / L40S; 24 GB emulated in E6).

**Main result:** Reproducing the main-grid analysis tables and figures from committed results takes under **1 minute** on CPU:

```bash
python -m jpt.paper
```

Re-running a single full `(GPU, model, precision)` batch sweep (batch 1–64 × 3 reps) takes about **45 minutes** on one RTX A6000 or L40S:

```bash
harness/target/release/jpt run --config configs/experiment.yaml --model granite-3.3-8b --precision bf16
```

**Large files and checkpoints:** Base model weights are downloaded from Hugging Face at pinned revisions via `scripts/download_models.sh` (verified against `models/MANIFEST.json`). Raw per-run JSON logs, 100 ms traces, and the four quantized checkpoints (27.5 GB, SHA-256 in `models/MANIFEST_checkpoints.json`) are kept out of git (< 100 MB rule) and archived in [`My Drive/jpt-backup`](https://drive.google.com/drive/folders/1yktujQPDTev85vbmBjwzwNt8A8_bVmju).

## 8. AI tool use

| Tool | What we used it for | Where | How we checked it |
| --- | --- | --- | --- |
| Claude (Anthropic) | Writing Rust harness boilerplate, Slurm worker scripts, Python analysis/plotting code, and drafting/editing paper & README prose | `harness/`, `src/jpt/`, `scripts/`, `paper/`, `overleaf/main.tex`, `README.md` | Verified with `cargo test`, `pytest`, 5% NVML counter-vs-trace agreement gate, and cross-checking every reported number against `results/analysis/*.csv` (AI never generated or edited raw experimental data) |

## 9. License and citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{tXX2026sllm,
  title  = {Separating Sources of Energy Efficiency in LLM Inference: Comparing Hardware, Precision, and Batching},
  author = {Baldota, Soumil and Shia, Ansen},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/soumilbaldota/jpt}
}
```
