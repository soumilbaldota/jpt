"""Generate the paper's numbers and tables from results/analysis/*.csv (nothing typed by hand).

    python -m jpt.paper            # -> paper/generated.tex, paper/tables/*.tex, paper/figures/*.png

Run after `python -m jpt.analyze` and `python -m jpt.published compare --all`.
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
from pathlib import Path

import pandas as pd

from .analyze import ANCHOR_GPU, GPU_LABEL, GRID_BATCHES, GRID_PRECISIONS
from .config import RESULTS, ROOT

PAPER = ROOT / "paper"
PREC_LABEL = {"bf16": "BF16", "fp8": "FP8", "int4": "INT4", "int4-kv16": "INT4/KV16", "bf16-mem24": "BF16 (24 GB)"}
MODEL_LABEL = {"granite-3.3-8b": "Granite-3.3-8B", "llama-3-8b": "Llama-3-8B"}


def _read(a: Path, name: str) -> pd.DataFrame:
    p = a / name
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()


def macro_name(*parts) -> str:
    """LaTeX macro names may only contain letters: digits are spelled out."""
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
             "7": "Seven", "8": "Eight", "9": "Nine"}
    s = "".join(str(p).title() for p in parts)
    s = "".join(words.get(c, c) for c in s)
    return re.sub(r"[^A-Za-z]", "", s)


def fmt(x, digits=3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{digits}g}"


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def table(path: Path, header: list[str], rows: list[list[str]], align: str, caption: str, label: str, wide=False):
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[t]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(RESULTS))
    a = ap.parse_args(argv)
    an = Path(a.results) / "analysis"
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    M: dict[str, str] = {}

    runs, summ = _read(an, "runs.csv"), _read(an, "summary.csv")
    fr, gva, sh = _read(an, "factor_ratios.csv"), _read(an, "gpu_vs_anchor.csv"), _read(an, "shapley.csv")
    split, acc, abl = _read(an, "decode_split.csv"), _read(an, "accuracy.csv"), _read(an, "ablation_kv.csv")
    sensor, boards, cap = _read(an, "sensor.csv"), _read(an, "boards.csv"), _read(an, "capacity.csv")
    q2 = _read(an, "published_comparison.csv")

    # ---------------------------------------------------------------- headline macros
    if not runs.empty:
        M["NRuns"] = str(len(runs))
        M["NValid"] = str(int(runs.valid.sum()))
        M["NExcluded"] = str(int((~runs.valid).sum()))
        M["NGpuTypes"] = str(runs.gpu.nunique())
        M["GpuList"] = ", ".join(GPU_LABEL.get(g, g) for g in sorted(runs.gpu.unique()))
        v = runs[runs.valid]
        M["AgreeMedianPct"] = fmt(100 * v.trace_vs_counter.median(), 2)
        M["AgreeMaxPct"] = fmt(100 * v.trace_vs_counter.max(), 2)
        if "zeus_vs_counter" in v and v.zeus_vs_counter.notna().any():
            M["ZeusMaxPct"] = fmt(100 * v.zeus_vs_counter.max(), 2)
        M["GpuHours"] = fmt(runs.duration_s.sum() / 3600, 3)
    if not fr.empty:
        for (f, m), g in fr.groupby(["factor", "model"]):
            k = macro_name(f, m.split("-")[0])
            M[k + "Median"] = fmt(g.ratio_worst_over_best.median(), 2)
            M[k + "Min"] = fmt(g.ratio_worst_over_best.min(), 2)
            M[k + "Max"] = fmt(g.ratio_worst_over_best.max(), 2)
    dec = summ[(summ.phase == "decode")] if not summ.empty else summ
    if not dec.empty:
        lo = dec.loc[dec.j_per_output_token_mean.idxmin()]
        hi = dec.loc[dec.j_per_output_token_mean.idxmax()]
        M["JMin"] = fmt(lo.j_per_output_token_mean, 3)
        M["JMinCell"] = esc(f"{GPU_LABEL.get(lo.gpu, lo.gpu)}, {MODEL_LABEL.get(lo.model, lo.model)}, {PREC_LABEL.get(lo.precision, lo.precision)}, batch {lo.batch}")
        M["JMax"] = fmt(hi.j_per_output_token_mean, 3)
        M["JMaxCell"] = esc(f"{GPU_LABEL.get(hi.gpu, hi.gpu)}, {MODEL_LABEL.get(hi.model, hi.model)}, {PREC_LABEL.get(hi.precision, hi.precision)}, batch {hi.batch}")
        M["JSpan"] = fmt(hi.j_per_output_token_mean / lo.j_per_output_token_mean, 3)
        M["CvMedianPct"] = fmt(100 * dec.j_per_output_token_cv.median(), 2)
    if not boards.empty:
        cv = boards.groupby("gpu").mj_per_matmul.agg(lambda x: x.std() / x.mean() if len(x) > 1 else float("nan"))
        M["BoardCvMaxPct"] = fmt(100 * cv.max(), 2)
        M["NBoards"] = str(boards.uuid.nunique())

    # counter-polling test (results/sensor/<gpu>/counter_poll__<job>.json)
    import json

    cp_rows = []
    for f in sorted((Path(a.results) / "sensor").glob("*/counter_poll__*.json")):
        d = json.loads(f.read_text())
        df = pd.DataFrame(d["rows"])
        g = df.groupby("mode").agg(counter_w=("counter_w", "mean"), power_w=("power_usage_end_w", "mean"),
                                    mmps=("matmul_per_s", "mean"))
        ref = g.loc["edges_only", "power_w"]
        cp_rows.append((f.parent.name, d["gpu"].get("driver"), g, ref))
    if cp_rows:
        modes = [("edges_only", "edges"), ("counter_1000ms", "1\\,s"), ("counter_100ms", "100\\,ms"),
                 ("counter_10ms", "10\\,ms"), ("counter_1ms", "1\\,ms")]
        rows = []
        for gpu, drv, g, ref in cp_rows:
            rows.append([esc(GPU_LABEL.get(gpu, gpu)), esc(str(drv)), fmt(ref, 3),
                         *[fmt(100 * (g.loc[m, "counter_w"] / ref - 1), 2) if m in g.index else "--" for m, _ in modes]])
            if gpu == ANCHOR_GPU:
                for m, _ in modes:
                    if m in g.index:
                        M[macro_name("CounterPoll", m.replace("counter_", ""))] = fmt(100 * (g.loc[m, "counter_w"] / ref - 1), 2)
        table(PAPER / "tables" / "counterpoll.tex", ["GPU", "Driver", "Board W", *[f"{lab}" for _, lab in modes]], rows,
              "llr" + "r" * len(modes), "Energy-counter error (\\%) relative to board power while a matmul load holds the "
              "card at its power cap, by how often the counter is read during the 20\\,s window (mean of 2 repeats). "
              "``edges'': read only at the start and end.", "tab:counterpoll")

    (PAPER / "generated.tex").write_text(
        "% Generated by python -m jpt.paper from results/analysis; do not edit.\n"
        + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")

    # ---------------------------------------------------------------- tables
    if not fr.empty:
        rows = []
        for f in ["batch", "precision", "gpu"]:
            for m in sorted(fr.model.unique()):
                g = fr[(fr.factor == f) & (fr.model == m)]
                if g.empty:
                    continue
                best = g.best.astype(str).value_counts().idxmax()
                rows.append([f, MODEL_LABEL.get(m, m), str(len(g)), fmt(g.ratio_worst_over_best.median(), 3),
                             f"{fmt(g.ratio_worst_over_best.min(), 3)}--{fmt(g.ratio_worst_over_best.max(), 3)}",
                             esc(GPU_LABEL.get(best, PREC_LABEL.get(best, best)))])
        table(PAPER / "tables" / "factor_ratios.tex", ["Factor", "Model", "Cells", "Median", "Range", "Usual best"], rows,
              "llrrll", "Q1: J/token of the worst setting divided by the best setting of one factor, with the other two "
              "held fixed. Median and range over all cells where the factor was varied.", "tab:factors")
    if not gva.empty:
        rows = []
        for (g, p), d in gva.groupby(["gpu", "precision"]):
            rows.append([esc(GPU_LABEL.get(g, g)), PREC_LABEL.get(p, p), str(len(d)), fmt(d.ratio_gpu_over_anchor.median(), 3),
                         f"{fmt(d.ratio_gpu_over_anchor.min(), 3)}--{fmt(d.ratio_gpu_over_anchor.max(), 3)}"])
        table(PAPER / "tables" / "gpu_vs_anchor.tex", ["GPU", "Precision", "Cells", "Median", "Range"], rows, "llrrl",
              f"J/token on each GPU divided by J/token on the {GPU_LABEL[ANCHOR_GPU]} at the same model, precision and "
              "batch (< 1: the other GPU uses less energy per token).", "tab:gpu")
    if not dec.empty:
        gpus = [g for g in [ANCHOR_GPU, "l40s", "l40", "h100", "rtxpro6000"] if g in set(dec.gpu)]
        rows = []
        d = dec[dec.precision.isin(GRID_PRECISIONS)]
        for m in sorted(d.model.unique()):
            for p in GRID_PRECISIONS:
                for b in sorted(set(d[(d.model == m) & (d.precision == p)].batch)):
                    r = [MODEL_LABEL.get(m, m).split("-")[0], PREC_LABEL[p], str(b)]
                    for g in gpus:
                        c = d[(d.model == m) & (d.precision == p) & (d.batch == b) & (d.gpu == g)]
                        r.append(fmt(c.j_per_output_token_mean.iloc[0], 3) if len(c) else "--")
                    rows.append(r)
        table(PAPER / "tables" / "j_per_token.tex", ["Model", "Prec.", "Batch", *[esc(GPU_LABEL.get(g, g)) for g in gpus]],
              rows, "llr" + "r" * len(gpus), "GPU energy per output token (J), mean of valid repetitions; 1,024-token "
              "prompts and outputs; includes prefill and idle power. Batches not in \\{1,4,16,28,64\\} are capacity points.",
              "tab:jpt", wide=True)
    if not sh.empty:
        s = sh.copy()
        s["target"] = s.target.astype(str)
        s = s.sort_values("total_ratio", ascending=False).groupby("model").head(4)
        rows = [[MODEL_LABEL.get(r.model, r.model).split("-")[0], esc(r.target), fmt(r.total_ratio, 3), fmt(r.gpu_factor, 3),
                 fmt(r.precision_factor, 3), fmt(r.batch_factor, 3)] for r in s.itertuples()]
        table(PAPER / "tables" / "shapley.tex", ["Model", "Target (GPU, prec., batch)", "Total", "GPU", "Prec.", "Batch"], rows,
              "llrrrr", f"Shapley split of the J/token reduction from {GPU_LABEL[ANCHOR_GPU]}$\\cdot$BF16$\\cdot$batch 1 to the "
              "targets with the largest total reduction; the three factors multiply to the total.", "tab:shapley")
    if not sensor.empty:
        rows = [[esc(GPU_LABEL.get(r.gpu, r.gpu)), fmt(r.update_power_usage_ms, 3), fmt(r.update_energy_counter_ms, 3),
                 fmt(r.step_rise_90_ms, 3), fmt(r.idle_w, 3), fmt(r.steady_w, 3), fmt(100 * r.steady_trace_vs_counter, 2),
                 fmt(100 * r.square_worst_trace_vs_counter, 2)] for r in sensor.itertuples()]
        table(PAPER / "tables" / "sensor.tex", ["GPU", "$\\Delta t_P$ (ms)", "$\\Delta t_E$ (ms)", "Rise 90\\% (ms)", "Idle (W)",
                                                 "Load (W)", "Steady diff (\\%)", "Square worst (\\%)"], rows, "lrrrrrrr",
              "NVML sensor characterisation: update periods of the power reading ($\\Delta t_P$) and energy counter "
              "($\\Delta t_E$), step response, and counter-vs-trace disagreement at steady and square-wave load.", "tab:sensor", wide=True)
    if not acc.empty:
        main_metric = {"gsm8k": "exact_match", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "mmlu": "acc"}
        flt = acc[acc.apply(lambda r: r.metric == main_metric.get(r.task) and (r.task != "gsm8k" or r["filter"] == "strict-match"), axis=1)]
        flt = flt[flt.task.isin(main_metric)]
        if not flt.empty:
            pv = flt.pivot_table(index=["model", "precision", "gpu"], columns="task", values="value")
            se = flt.pivot_table(index=["model", "precision", "gpu"], columns="task", values="stderr")
            tasks = [t for t in main_metric if t in pv.columns]
            order = {p: i for i, p in enumerate(["bf16", "fp8", "int4"])}
            keys = sorted(pv.index, key=lambda k: (k[0], order.get(k[1], 9), k[2]))
            rows = [[MODEL_LABEL.get(k[0], k[0]).split("-")[0], PREC_LABEL.get(k[1], k[1]), esc(GPU_LABEL.get(k[2], k[2])),
                     *[f"{100 * pv.loc[k, t]:.1f}$\\pm${100 * se.loc[k, t]:.1f}" if pd.notna(pv.loc[k, t]) else "--" for t in tasks]]
                    for k in keys]
            table(PAPER / "tables" / "accuracy.tex", ["Model", "Prec.", "GPU", *[esc(t) for t in tasks]], rows,
                  "lll" + "r" * len(tasks), "Accuracy (\\%) with lm-evaluation-harness (gsm8k 5-shot strict match, "
                  "ARC-Challenge 25-shot acc\\_norm, HellaSwag 10-shot acc\\_norm, MMLU 5-shot acc).", "tab:acc")
    if not q2.empty:
        d = q2[q2.our_gpu.notna()].copy()
        rows = []
        for pid, g in d.groupby("id", sort=False):
            first = g.iloc[0]
            best = g.loc[g.our_j_per_token.idxmin()]
            anc = g[g.our_gpu == ANCHOR_GPU]
            rows.append([esc(first.system.split(" (")[0]), esc(first.ref), esc(first.boundary.split(" (")[0]),
                         fmt(first.published_j_per_token, 3),
                         fmt(anc.our_j_per_token.iloc[0], 3) if len(anc) else "--",
                         f"{fmt(best.our_j_per_token, 3)} ({esc(GPU_LABEL.get(best.our_gpu, best.our_gpu))})",
                         fmt(best.ratio_ours_over_published, 2)])
        table(PAPER / "tables" / "q2.tex", ["System", "Ref", "Boundary", "Published", GPU_LABEL[ANCHOR_GPU], "Our best (GPU)", "Ratio"],
              rows, "llllrrr", "Q2: published J/token next to our closest cell (same model where possible, closest "
              "precision and batch). Ratio = our best / published. Differences are listed in "
              "\\texttt{published\\_comparison.csv}, not corrected. Published values are not yet human-verified.",
              "tab:q2", wide=True)

    # ---------------------------------------------------------------- figures
    for f in (an / "figures").glob("*.png"):
        shutil.copy(f, PAPER / "figures" / f.name)
    print(f"wrote {PAPER / 'generated.tex'} ({len(M)} macros) and {len(list((PAPER / 'tables').glob('*.tex')))} tables")


if __name__ == "__main__":
    main()
