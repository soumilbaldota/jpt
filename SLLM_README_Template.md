# SLLM Final Project: [Project Title]

> **Course:** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

*This template is a guide, not a fixed format. Rename, reorder, merge or drop sections that don't fit your project. What matters is that someone can see what you compared and rerun your main result. Replace the `[bracketed]` items and delete these italic notes.*

---

## Team

- **Team ID:** [T01 to T16]
- **Theme:** [theme number and name, or "own theme: ..."]
- **Members:**
  - [Full Name] ([UNI], GitHub: [@handle])
  - [Full Name] ([UNI], GitHub: [@handle])

### Contribution statements

*Each member writes their own, 2 to 4 sentences: papers you surveyed, experiments you ran, files you wrote. Use the same text in the paper.*

- **[Full Name]:** [statement]
- **[Full Name]:** [statement]

## Links

| Item | Link |
| --- | --- |
| Repository | https://github.com/[org]/[repo] |
| Final paper | [`deliverables/T[ID]_SLLM_Final_Paper.pdf`](deliverables/) |
| Final presentation | [`deliverables/T[ID]_SLLM_Final_Presentation.pptx`](deliverables/) |
| Experiment tracking (optional) | [dashboard link, or "logs in results/"] |

---

## 1. Theme and questions

[2 to 4 sentences: the theme, why it matters for scaling LLMs, and the questions you answer.]

**Changes since the proposal:** [what changed and why, or "none"]

## 2. Map of the field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| [e.g., token eviction] | [e.g., KV cache grows with context] | [H2O, SnapKV] |
| [category] | [problem] | [papers] |

## 3. Methods and setup

| Method | Category | Why we chose it | Implementation and version |
| --- | --- | --- | --- |
| Baseline: [e.g., BF16, full KV cache] | n/a | reference point | [library, version] |
| [Method A] | [category] | [reason] | [library, version or commit] |
| [Method B] | [category] | [reason] | [library, version or commit] |
| [Method C, or your own method] | [category] | [reason] | [library, version or commit] |

*Three or more methods in total. If you built your own method, it counts as one of them.*

Every method and the baseline use the same setup:

- **Model:** [name, size, precision]
- **Data or benchmark:** [name, subset, size, license]
- **Software:** [framework and versions]
- **Hardware:** [GPU type and count]
- **Fixed settings:** [batch size, context length, anything else held constant]
- **Samples and seeds:** [tasks or requests per method, seeds, how intervals are computed]
- **Metrics:** [throughput, TTFT, TPOT, memory, accuracy, energy, ...]
- **Compute used:** [total GPU-hours and where. If runs used different hardware, say which numbers came from which.]

## 4. Results

| Method | [Metric 1, units] | [Metric 2, units] | [Quality metric] | Source (file or run) |
| --- | --- | --- | --- | --- |
| Baseline | | | | |
| [Method A] | | | | |
| [Method B] | | | | |
| [Method C] | | | | |

**How we measured:** [runs, warm-up, timing method, spread or confidence interval. Differences inside the spread count as no measurable difference.]

**Quality check:** [what you checked, for example that outputs stay unchanged for lossless methods, and the result]

**Compared with the papers:**

| Method | Paper reports | We measured | Why they agree or differ |
| --- | --- | --- | --- |
| [Method A] | [number and its setup] | [our number] | [explanation] |

**Main finding:** [one or two sentences, with numbers]

## 5. Discussion

[Trade-offs, where each method works and where it doesn't, what didn't work, and the limits of your comparison. Add a figure from results/ if it helps.]

![Comparison of methods](results/figures/[figure].png)

## 6. Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt        # pinned versions
├── configs/                # one config per method or experiment
├── scripts/                # data download and run scripts
├── src/
├── results/                # logs, tables, figures
└── deliverables/           # final paper PDF and slides
```

## 7. How to reproduce

```bash
git clone https://github.com/[org]/[repo].git
cd [repo]
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh       # data is not committed
bash scripts/run_all.sh             # baseline and every method
```

**Requirements:** Python [3.10+], CUDA [12.x], GPU with at least [XX] GB.

**Main result:** these commands reproduce the main finding in Section 4 in about [XX] minutes on [hardware]:

```bash
[command]
```

**Large files and checkpoints:** [link, or "not needed"]

## 8. AI tool use

| Tool | What we used it for | Where | How we checked it |
| --- | --- | --- | --- |
| [e.g., Claude, Copilot] | [e.g., wrote the plotting scripts] | [e.g., scripts/plot.py] | [e.g., compared plots with the raw logs] |

[Or: "We did not use AI tools."]

## 9. License and citation

Released under the [MIT] License. See [`LICENSE`](LICENSE).

```bibtex
@misc{t[ID]2026sllm,
  title  = {[Project Title]},
  author = {[Last1, First1 and Last2, First2]},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/[org]/[repo]}
}
```
