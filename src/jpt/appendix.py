"""Appendix figures built from the analysis tables and the sensor / board files (called by `python -m jpt.analyze`).

    python -m jpt.appendix                     # reads results/analysis/*.csv, results/sensor, results/boards

Writes results/analysis/figures/app_*.png (jpt.paper copies them into paper/figures):
  app_variation.png       run-to-run CV of J/token per cell; board fingerprints (J per fixed matmul, idle W)
  app_shapley.png         Shapley split of every A6000-BF16-batch-1 -> target reduction (log10 contributions)
  app_decode_split.png    share of each output token's energy spent on its prompt's prefill, vs batch
  app_accuracy_energy.png accuracy change vs BF16 against decode J/token at batch 64 (same GPU as the accuracy run)
  app_capacity.png        largest batch whose KV cache fits, per GPU, model and precision
  app_sensor.png          E0 step response (normalised) and NVML counter vs polling interval
Every block runs only when its input exists, so the module works on partial results.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import (
    ANCHOR_GPU,
    GPU_COLORS,
    GPU_LABEL,
    GPU_MARKERS,
    GRID_BATCHES,
    GRID_PRECISIONS,
    INK,
    INK2,
    PREC_COLORS,
    _style,
)
from .config import RESULTS

MODEL_LABEL = {"llama-3-8b": "Llama-3-8B", "granite-3.3-8b": "Granite-3.3-8B"}
MODEL_MARKERS = {"llama-3-8b": "o", "granite-3.3-8b": "s"}
MODEL_LS = {"llama-3-8b": "-", "granite-3.3-8b": "--"}
FACTOR_COLORS = {"batch": "#2a78d6", "precision": "#eb6834", "gpu": "#1baf7a"}  # same three hues as the precision set
ACC_METRIC = {"gsm8k": ("exact_match", "strict-match"), "arc_challenge": ("acc_norm", "none"),
              "hellaswag": ("acc_norm", "none"), "mmlu": ("acc", "none")}  # = paper.py (tab:acc)
ACC_LABEL = {"gsm8k": "GSM8K (5-shot)", "arc_challenge": "ARC-Challenge (25-shot)", "hellaswag": "HellaSwag (10-shot)",
             "mmlu": "MMLU (5-shot)"}
SURFACE = "#fcfcfb"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _gpus(xs):
    return sorted(set(xs), key=lambda g: (g != ANCHOR_GPU, g))


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()


def _save(fig, path: Path, plt):
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _batch_axis(ax, xs=GRID_BATCHES):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()


# ------------------------------------------------------------------ 6: variation

def plot_variation(summary: pd.DataFrame, boards: pd.DataFrame, path: Path):
    """(a) CV of J/token over the repetitions of each main-grid cell, by GPU and phase; (b) J per fixed matmul and
    (c) idle power of every board fingerprint (one dot per job; boards with several jobs share an x position)."""
    if summary.empty:
        return
    plt = _mpl()
    s = summary[summary.precision.isin(GRID_PRECISIONS)].copy()
    s["cv_pct"] = 100 * s.j_per_output_token_std / s.j_per_output_token_mean
    gpus = _gpus(s.gpu)
    ncol = 3 if not boards.empty else 1
    fig, axes = plt.subplots(1, ncol, figsize=(3.4 * ncol, 3.0), squeeze=False, facecolor=SURFACE)
    ax = axes[0][0]
    _style(ax)
    rng = np.random.default_rng(0)
    for i, gpu in enumerate(gpus):
        for k, (phase, dx) in enumerate([("decode", -0.17), ("prefill", 0.17)]):
            v = s[(s.gpu == gpu) & (s.phase == phase)].cv_pct.dropna()
            x = i + dx + rng.uniform(-0.08, 0.08, len(v))
            ax.plot(x, v, ls="none", marker=GPU_MARKERS.get(gpu, "o"), ms=4, color=GPU_COLORS.get(gpu, INK2),
                    mfc=GPU_COLORS.get(gpu, INK2) if phase == "decode" else "none", mew=1, alpha=0.8)
            if len(v):
                ax.plot([i + dx - 0.13, i + dx + 0.13], [v.median()] * 2, color=INK, lw=1.5)
    ax.set_xticks(range(len(gpus)), [GPU_LABEL.get(g, g) for g in gpus])
    ax.set_ylabel("CV of J/token over 3 reps (%)", fontsize=8, color=INK2)
    ax.set_ylim(bottom=0)
    ax.set_title("(a) repetitions (filled: decode, hollow: prefill)", fontsize=8, color=INK)
    if not boards.empty:
        b = boards.copy()
        for j, (col, ylabel, title) in enumerate([("mj_per_matmul", "J per 4096$^3$ matmul (mJ)", "(b) board fingerprint"),
                                                  ("idle_w", "idle power (W)", "(c) idle power per board")]):
            ax = axes[0][j + 1]
            _style(ax)
            bg = _gpus(b.gpu)
            for i, gpu in enumerate(bg):
                d = b[b.gpu == gpu]
                uu = sorted(d.uuid.unique())
                for k, u in enumerate(uu):
                    x = i + (k - (len(uu) - 1) / 2) * min(0.6 / max(len(uu), 1), 0.12)
                    v = d[d.uuid == u][col]
                    ax.plot([x] * len(v), v, ls="none", marker=GPU_MARKERS.get(gpu, "o"), ms=4,
                            color=GPU_COLORS.get(gpu, INK2), mec=SURFACE, mew=0.6)
                g = d.groupby("uuid")[col].mean()
                cv = 100 * g.std() / g.mean() if len(g) > 1 else math.nan
                ax.annotate(f"{len(uu)} boards\nCV {cv:.1f}%" if math.isfinite(cv) else f"{len(uu)} board",
                            (i, d[col].max()), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5,
                            color=INK2)
            ax.set_xticks(range(len(bg)), [GPU_LABEL.get(g, g) for g in bg])
            ax.set_ylabel(ylabel, fontsize=8, color=INK2)
            ax.set_title(title, fontsize=8, color=INK)
            ax.margins(y=0.18)
    for row in axes:
        for ax in row:
            ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    _save(fig, path, plt)


# ------------------------------------------------------------------ 7: Shapley

def plot_shapley(sh: pd.DataFrame, path: Path):
    """One horizontal bar per (model, target): length = log10 of the total J/token reduction from A6000 BF16 batch 1,
    split into the Shapley contributions of batch, precision and GPU (a negative contribution is drawn left of 0)."""
    if sh.empty:
        return
    plt = _mpl()
    d = sh.copy()
    d["tgt"] = d.target.map(lambda t: ast.literal_eval(t) if isinstance(t, str) else t)
    models = [m for m in MODEL_LABEL if m in set(d.model)] or sorted(d.model.unique())
    n = max(len(d[d.model == m]) for m in models)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 0.2 * n + 1.3), sharex=True, squeeze=False,
                             facecolor=SURFACE)
    for j, m in enumerate(models):
        ax = axes[0][j]
        _style(ax)
        g = d[d.model == m].sort_values("total_ratio")
        for y, r in enumerate(g.itertuples()):
            tot = math.log10(r.total_ratio)
            pos = neg = 0.0
            for f in ["batch", "precision", "gpu"]:
                c = getattr(r, f"{f}_share_of_log") * tot
                left = pos if c >= 0 else neg + c
                ax.barh(y, abs(c), left=left, height=0.72, color=FACTOR_COLORS[f], edgecolor=SURFACE, linewidth=1)
                if c >= 0:
                    pos += c
                else:
                    neg += c
            ax.text(pos + 0.03, y, f"{r.total_ratio:.1f}$\\times$", va="center", fontsize=6, color=INK2)
        labels = [f"{GPU_LABEL.get(t[0], t[0])} {t[1].upper()} b{t[2]}" for t in g.tgt]
        ax.set_yticks(range(len(g)), labels, fontsize=6.5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("log$_{10}$ J/token reduction from A6000 BF16 batch 1", fontsize=8, color=INK2)
        ax.set_title(MODEL_LABEL.get(m, m), fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color=c, label=f) for f, c in FACTOR_COLORS.items()], loc="lower center", ncol=3,
               fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, path, plt)


# ------------------------------------------------------------------ 8: decode split

def plot_decode_split(split: pd.DataFrame, path: Path):
    """Share of the energy per output token that is the prompt's prefill (decode phase, 1,024 in / 1,024 out),
    per GPU; color = precision, line = model."""
    if split.empty:
        return
    plt = _mpl()
    d = split[split.precision.isin(GRID_PRECISIONS)]
    gpus = _gpus(d.gpu)
    fig, axes = plt.subplots(1, len(gpus), figsize=(3.2 * len(gpus), 2.8), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    for j, gpu in enumerate(gpus):
        ax = axes[0][j]
        _style(ax)
        for (m, p), g in d[d.gpu == gpu].groupby(["model", "precision"]):
            g = g.sort_values("batch")
            ax.plot(g.batch, 100 * g.prefill_share, color=PREC_COLORS.get(p, INK2), ls=MODEL_LS.get(m, ":"), lw=2,
                    marker=MODEL_MARKERS.get(m, "o"), ms=4.5, mec=SURFACE, mew=1,
                    label=f"{p}, {MODEL_LABEL.get(m, m)}")
        _batch_axis(ax)
        ax.set_ylim(bottom=0)
        ax.set_title(GPU_LABEL.get(gpu, gpu), fontsize=9, color=INK)
        ax.set_xlabel("batch", fontsize=8, color=INK2)
        if j == 0:
            ax.set_ylabel("prefill share of J/output token (%)", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, path, plt)


# ------------------------------------------------------------------ 9: accuracy vs energy

def accuracy_energy_table(acc: pd.DataFrame, summary: pd.DataFrame, batch: int = 64) -> pd.DataFrame:
    """One row per (model, precision, GPU, task): main metric, change vs the model's BF16 run, and decode J/token at
    `batch` on the GPU the accuracy was measured on."""
    if acc.empty or summary.empty:
        return pd.DataFrame()
    a = acc[acc.apply(lambda r: r.task in ACC_METRIC and r.metric == ACC_METRIC[r.task][0]
                      and (r.task != "gsm8k" or r["filter"] == ACC_METRIC["gsm8k"][1]), axis=1)].copy()
    a["score"] = 100 * a.value
    base = a[a.precision == "bf16"].groupby(["model", "task"]).score.mean().rename("bf16_score")
    a = a.join(base, on=["model", "task"])
    a["delta_pts"] = a.score - a.bf16_score
    j = summary[(summary.phase == "decode") & (summary.batch == batch)][["gpu", "model", "precision",
                                                                        "j_per_output_token_mean"]]
    return a.merge(j, on=["gpu", "model", "precision"], how="left")


def plot_accuracy_energy(t: pd.DataFrame, path: Path, batch: int = 64):
    if t.empty:
        return
    plt = _mpl()
    tasks = [k for k in ACC_METRIC if k in set(t.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.7 * len(tasks), 2.8), sharex=True, squeeze=False,
                             facecolor=SURFACE)
    for j, task in enumerate(tasks):
        ax = axes[0][j]
        _style(ax)
        ax.axhline(0, color=INK2, lw=0.8)
        for r in t[t.task == task].itertuples():
            c = PREC_COLORS.get(r.precision, INK2)
            ax.errorbar(r.j_per_output_token_mean, r.delta_pts, yerr=100 * r.stderr if pd.notna(r.stderr) else None,
                        fmt=GPU_MARKERS.get(r.gpu, "o"), color=c, mfc=c if r.model == "llama-3-8b" else "none",
                        ms=6, mew=1.3, elinewidth=0.8, capsize=0)
        ax.set_title(ACC_LABEL.get(task, task), fontsize=8, color=INK)
        ax.set_xlabel(f"decode J/token, batch {batch}", fontsize=8, color=INK2)
        if j == 0:
            ax.set_ylabel("change vs BF16 (points)", fontsize=8, color=INK2)
    from matplotlib.lines import Line2D

    hd = [Line2D([], [], color=PREC_COLORS[p], marker="o", ls="none", label=p) for p in GRID_PRECISIONS
          if p in set(t.precision)]
    hd += [Line2D([], [], color=INK2, marker=GPU_MARKERS.get(g, "o"), ls="none", label=GPU_LABEL.get(g, g))
           for g in _gpus(t.gpu)]
    hd += [Line2D([], [], color=INK2, marker="o", ls="none", label="Llama-3-8B (filled)"),
           Line2D([], [], color=INK2, marker="o", mfc="none", ls="none", label="Granite-3.3-8B (hollow)")]
    fig.legend(handles=hd, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, path, plt)


# ------------------------------------------------------------------ 10: KV capacity

def plot_capacity(cap: pd.DataFrame, path: Path):
    """Largest batch of 2,048-token sequences whose KV cache fits (vLLM's reported capacity), per GPU, model and
    precision; the dotted line is the largest batch in the grid (64)."""
    if cap.empty:
        return
    plt = _mpl()
    order = [p for p in ["bf16", "fp8", "int4", "int4-kv16", "bf16-mem24"] if p in set(cap.precision)]
    models = [m for m in MODEL_LABEL if m in set(cap.model)]
    gpus = _gpus(cap.gpu)
    w = 0.8 / len(gpus)
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 2.9), sharey=True, squeeze=False,
                             facecolor=SURFACE)
    for j, m in enumerate(models):
        ax = axes[0][j]
        _style(ax)
        for i, gpu in enumerate(gpus):
            d = cap[(cap.model == m) & (cap.gpu == gpu)].set_index("precision").max_batch_fits
            xs = [k + (i - (len(gpus) - 1) / 2) * w for k, p in enumerate(order) if p in d]
            ys = [d[p] for p in order if p in d]
            ax.bar(xs, ys, width=w * 0.92, color=GPU_COLORS.get(gpu, INK2), edgecolor=SURFACE, linewidth=1,
                   label=GPU_LABEL.get(gpu, gpu))
            for x, y in zip(xs, ys):
                ax.text(x, y + 3, f"{int(y)}", ha="center", va="bottom", fontsize=5.5, color=INK2)
        ax.axhline(64, color=INK2, lw=0.8, ls=":")
        ax.text(len(order) - 0.5, 64, "grid max (64)", ha="right", va="bottom", fontsize=6, color=INK2)
        ax.set_xticks(range(len(order)), order, fontsize=7)
        ax.set_title(MODEL_LABEL.get(m, m), fontsize=9, color=INK)
        if j == 0:
            ax.set_ylabel("largest batch that fits (KV cache)", fontsize=8, color=INK2)
        ax.grid(axis="x", visible=False)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, path, plt)


# ------------------------------------------------------------------ 5: sensor (E0)

def load_step(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "sensor").glob("*/step_response.csv")):
        d = pd.read_csv(f, comment="#", header=None, names=["t", "power_w"])
        rows.append(d.assign(gpu=f.parent.name))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_counter_poll(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(results / "sensor" / "*" / "counter_poll__*.json"))):
        d = json.loads(Path(f).read_text())
        for r in d["rows"]:
            rows.append({"gpu": Path(f).parent.name, **r})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    ref = t[t["mode"] == "edges_only"].groupby("gpu").counter_w.mean().rename("edges_w")
    t = t.join(ref, on="gpu")
    t["interval_ms"] = t["mode"].str.extract(r"counter_(\d+)ms").astype(float)
    t["counter_over_edges"] = t.counter_w / t.edges_w
    return t


def plot_sensor(step: pd.DataFrame, poll: pd.DataFrame, path: Path):
    """(a) normalised NVML power during the E0 step test (full matmul load from t = 0 for ~6 s);
    (b) power implied by the energy counter when it is read every 1 ms .. 1 s, relative to reading it at the window
    edges only (same load)."""
    if step.empty and poll.empty:
        return
    plt = _mpl()
    ncol = int(not step.empty) + int(not poll.empty)
    fig, axes = plt.subplots(1, ncol, figsize=(3.8 * ncol, 2.9), squeeze=False, facecolor=SURFACE)
    k = 0
    if not step.empty:
        ax = axes[0][k]
        k += 1
        _style(ax)
        for gpu in _gpus(step.gpu):
            d = step[step.gpu == gpu].sort_values("t")
            lo = d[d.t < 0].power_w.mean()
            hi = d[(d.t > 2) & (d.t < 5)].power_w.mean()
            ax.plot(d.t, (d.power_w - lo) / (hi - lo), color=GPU_COLORS.get(gpu, INK2), lw=1.4,
                    label=GPU_LABEL.get(gpu, gpu))
        for y in (0.1, 0.9):
            ax.axhline(y, color=INK2, lw=0.6, ls=":")
        ax.set_xlim(-1, 9)
        ax.set_xlabel("s from load start", fontsize=8, color=INK2)
        ax.set_ylabel("NVML power (0 = idle, 1 = load)", fontsize=8, color=INK2)
        ax.set_title("(a) step response", fontsize=8, color=INK)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2)
    if not poll.empty:
        ax = axes[0][k]
        _style(ax)
        p = poll.dropna(subset=["interval_ms"])
        for gpu in _gpus(p.gpu):
            g = p[p.gpu == gpu].groupby("interval_ms").counter_over_edges.mean().sort_index()
            ax.plot(g.index, 100 * g.values, color=GPU_COLORS.get(gpu, INK2), marker=GPU_MARKERS.get(gpu, "o"), lw=2,
                    ms=5, mec=SURFACE, mew=1, label=GPU_LABEL.get(gpu, gpu))
        ax.axhline(100, color=INK2, lw=0.8, ls=":")
        ax.set_xscale("log")
        xs = sorted(p.interval_ms.unique())
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
        ax.minorticks_off()
        ax.set_ylim(0, 110)
        ax.set_xlabel("energy-counter read interval (ms)", fontsize=8, color=INK2)
        ax.set_ylabel("counter power / edges-only (%)", fontsize=8, color=INK2)
        ax.set_title("(b) counter under polling", fontsize=8, color=INK)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2)
    fig.tight_layout()
    _save(fig, path, plt)


# ------------------------------------------------------------------ driver

def run(results: Path, an: Path | None = None) -> list[str]:
    an = an or results / "analysis"
    fig = an / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    summary = _read(an / "summary.csv")
    acc_t = accuracy_energy_table(_read(an / "accuracy.csv"), summary)
    if not acc_t.empty:
        acc_t.to_csv(an / "accuracy_energy.csv", index=False)
    jobs = [("app_variation.png", lambda p: plot_variation(summary, _read(an / "boards.csv"), p)),
            ("app_shapley.png", lambda p: plot_shapley(_read(an / "shapley.csv"), p)),
            ("app_decode_split.png", lambda p: plot_decode_split(_read(an / "decode_split.csv"), p)),
            ("app_accuracy_energy.png", lambda p: plot_accuracy_energy(acc_t, p)),
            ("app_capacity.png", lambda p: plot_capacity(_read(an / "capacity.csv"), p)),
            ("app_sensor.png", lambda p: plot_sensor(load_step(results), load_counter_poll(results), p))]
    done = []
    for name, f in jobs:
        f(fig / name)
        if (fig / name).exists():
            done.append(name)
    print(f"appendix: wrote {len(done)} figures to {fig}")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    a = ap.parse_args(argv)
    run(Path(a.results))


if __name__ == "__main__":
    main()
