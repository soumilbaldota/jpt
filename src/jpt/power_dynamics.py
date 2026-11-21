"""Power dynamics from the 100 ms traces: load steps, ramps and swings (datacenter power planning).

    python -m jpt.power_dynamics                      # reads results/raw + results/traces
    python -m jpt.power_dynamics --results <dir>      # e.g. an unpacked A100 snapshot

Average J/token says how much energy a deployment uses; a grid operator also needs to know how
fast and how far its draw moves. Every run's trace already covers idle (15 s), warmup, the
measured window and the 5 s cooldown, so it shows the idle -> load step, the load -> idle drop and
the swings within the window. Nothing is re-measured; traces and raw JSONs are only read (rule 2),
and only valid runs (rule 3) enter the tables.

Sensor limit (E0, results/analysis/sensor.csv): on every GPU the NVML power reading needs ~1 s to
reach 90% of a step (the A6000 reading also updates only every 0.5 s), so it is effectively a ~1 s
average. Swing metrics are therefore computed on 1 s bins, and a rise/fall time at or below the
sensor's own step response means "as fast as the sensor can show", i.e. an upper bound.

Outputs (results/analysis/power/):
  power_runs.csv     one row per valid run with a trace (per-run metrics; cached by run id)
  power_cells.csv    mean over repetitions per cell
  power_steps.csv    per GPU: idle -> load step and load -> idle drop (W and fraction of TDP), times
  power_swing.csv    per GPU x phase x batch (main grid) and per load (E9): 1 s swing metrics
  power_tpot.csv     decode cells (main grid closed loop, E9 open loop): power variability next to the time
                     between output tokens (p50 / p90 TPOT) and the rank correlation per GPU
  figures/power_traces.png, figures/power_swing.png, figures/power_tpot.png, report.md

Power vs time between output tokens: TPOT (10-100 ms) is far below the ~1 s response of the power
reading, so per-token power cannot be seen; power_tpot compares runs (cells), not tokens.

Metric definitions (P = trace power; `power_instant_w` where available, else `power_w`; TDP = the
board's enforced power limit from provenance, times the number of GPUs for tensor-parallel runs):
  step_on_w      mean window power - idle power (idle window before warmup)
  rise_s         warmup start -> first sample >= idle + 0.8 * step_on
  step_off_w     mean window power - post-run floor (mean of the last 1 s of the cooldown)
  fall_s         window end -> first sample <= floor + 0.2 * step_off, i.e. 80% of the drop (closed
                 loop only: an open-loop window ends before the drain)
  settle_s       window end -> first sample within 2% of TDP of the floor (the drop has two stages:
                 most of it within a few samples, then a short plateau before the idle floor)
  post_over_pre  post-run floor / idle power before the run
  cv_1s          std / mean of the 1 s bin means inside the window
  par_1s         max 1 s bin / mean window power (peak-to-average)
  dp_1s_max_w    largest change between consecutive 1 s bins
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import (ANCHOR_GPU, GPU_LABEL, GRID, GRID_BATCHES, GRID_PRECISIONS, INK, INK2, PREC_COLORS, _md, _style,
                      load_runs)
from .config import RESULTS

CELL_KEYS = ["exp", "gpu", "model", "precision", "phase", "batch", "input_len", "output_len", "load"]
BIN_S = 1.0
MIN_STEP_FRAC = 0.10  # rise/fall times only when the step is >= 10% of TDP (else noise dominates)
METRIC_COLS = ["tdp_w", "n_gpus", "idle_w", "mean_w", "step_on_w", "rise_s", "post_floor_w", "step_off_w", "fall_s",
               "settle_s",
               "post_over_pre", "cv_1s", "par_1s", "dp_1s_max_w", "p1_max_w", "p1_min_w", "cv_100ms", "par_100ms"]
LABEL = {**GPU_LABEL, "a100": "A100 SXM4 40GB", "a6000x2": "2x RTX A6000"}
LAT_COLS = ["tpot_p50_s", "tpot_p90_s"]  # carried from the run JSON (result) into the cells
BATCH_MARKERS = {1: "o", 4: "D", 16: "s", 28: "P", 64: "^"}
MODEL_LS = {"llama-3-8b": "-", "granite-3.3-8b": "--"}
LABEL_MODEL = {"llama-3-8b": "Llama-3-8B", "granite-3.3-8b": "Granite-3.3-8B"}
PHASE_STYLE = {"decode": ("#2a78d6", "o"), "prefill": ("#eb6834", "s"), "open": ("#1baf7a", "^")}
VERSION = 2  # bump when a metric definition changes (invalidates the per-run cache)


# ------------------------------------------------------------------ per run

def power_column(tr: pd.DataFrame) -> str:
    return "power_instant_w" if "power_instant_w" in tr and tr.power_instant_w.notna().mean() > 0.9 else "power_w"


def bin_means(t: np.ndarray, p: np.ndarray, t0: float, t1: float, width: float = BIN_S) -> np.ndarray:
    """Means of P over consecutive whole bins [t0 + k w, t0 + (k+1) w) that lie inside [t0, t1]."""
    n = int(math.floor((t1 - t0) / width + 1e-9))
    if n < 1:
        return np.array([])
    k = np.floor((t - t0) / width).astype(int)
    m = (t >= t0) & (k < n)
    s = pd.Series(p[m]).groupby(k[m]).mean()
    return s.reindex(range(n)).dropna().to_numpy()


def first_crossing(t: np.ndarray, p: np.ndarray, t_from: float, level: float, above: bool, t_to: float) -> float:
    m = (t >= t_from) & (t <= t_to)
    hit = (p[m] >= level) if above else (p[m] <= level)
    return float(t[m][np.argmax(hit)] - t_from) if hit.any() else math.nan


def run_metrics(d: dict, tr: pd.DataFrame, cooldown_s: float | None = None) -> dict:
    """Metrics of one run from its raw JSON (`d`) and trace (times relative to the window start)."""
    col = power_column(tr)
    tr = tr[["t", col]].dropna().sort_values("t")
    t, p = tr.t.to_numpy(float), tr[col].to_numpy(float)
    tl = d["timeline"]
    r0, r1 = tl["run"]
    w0 = tl.get("warmup", [r0])[0]
    gi = d.get("provenance", {}).get("gpu_info", {})
    n_gpus = int(gi.get("n_gpus") or 1)
    limit = gi.get("power_limit_w")
    tdp = float(limit) * n_gpus if limit else math.nan
    idle = float(d["idle"]["mean_power_w"])
    mean = float(d["energy"]["mean_power_w"])
    cd = cooldown_s if cooldown_s is not None else float(d.get("measurement_cfg", {}).get("cooldown_s", 5.0))

    inside = (t >= r0) & (t <= r1)
    pw = p[inside]
    b = bin_means(t, p, r0, r1)
    step_on = mean - idle
    big = lambda s: math.isfinite(tdp) and s >= MIN_STEP_FRAC * tdp  # noqa: E731
    rise = first_crossing(t, p, w0, idle + 0.8 * step_on, True, r1) if big(step_on) else math.nan

    closed = d["spec"].get("phase") in ("decode", "prefill")
    tail = (t > r1 + cd - 1.0) & (t <= r1 + cd + 0.5)
    floor = float(p[tail].mean()) if closed and tail.any() and t.max() >= r1 + cd - 0.5 else math.nan
    step_off = mean - floor
    ok = closed and math.isfinite(floor) and big(step_off)
    fall = first_crossing(t, p, r1, floor + 0.2 * step_off, False, r1 + cd + 0.5) if ok else math.nan
    settle = first_crossing(t, p, r1, floor + 0.02 * tdp, False, r1 + cd + 0.5) if ok else math.nan
    return {
        "power_col": col, "tdp_w": tdp, "n_gpus": n_gpus, "idle_w": idle, "mean_w": mean,
        "step_on_w": step_on, "rise_s": rise, "post_floor_w": floor, "step_off_w": step_off, "fall_s": fall, "settle_s": settle,
        "post_over_pre": floor / idle if idle > 0 else math.nan,
        "cv_1s": float(b.std() / b.mean()) if len(b) >= 3 else math.nan,
        "par_1s": float(b.max() / mean) if len(b) else math.nan,
        "dp_1s_max_w": float(np.abs(np.diff(b)).max()) if len(b) >= 2 else math.nan,
        "p1_max_w": float(b.max()) if len(b) else math.nan,
        "p1_min_w": float(b.min()) if len(b) else math.nan,
        "cv_100ms": float(pw.std() / pw.mean()) if len(pw) >= 3 else math.nan,
        "par_100ms": float(pw.max() / mean) if len(pw) else math.nan,
        "n_bins": len(b),
    }


# ------------------------------------------------------------------ all runs

def per_run(results: Path, runs: pd.DataFrame, cache: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Per-run metrics for every valid run that has a trace. Traces are immutable (rule 2), so
    finished rows are cached by run id. Returns (rows, counts of what was skipped and why)."""
    cached = pd.DataFrame()
    if cache is not None and cache.exists():
        cached = pd.read_csv(cache)
        if "metrics_version" not in cached or (cached.metrics_version != VERSION).any():
            cached = pd.DataFrame()
    done = set(cached.run_id) if not cached.empty else set()
    valid = runs[runs.valid]
    counts = {"runs": len(runs), "invalid": int((~runs.valid).sum()), "no_trace": 0, "unreadable": 0}
    rows = []
    for rid in valid.run_id:
        if rid in done:
            continue
        tp, jp = results / "traces" / f"{rid}.csv.gz", results / "raw" / f"{rid}.json"
        if not tp.exists():
            counts["no_trace"] += 1
            continue
        try:
            d = json.loads(jp.read_text())
            rows.append({"run_id": rid, "metrics_version": VERSION, **run_metrics(d, pd.read_csv(tp))})
        except Exception as e:  # reported, never silently dropped
            counts["unreadable"] += 1
            print(f"power_dynamics: {rid}: {e!r}")
    out = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True) if rows else cached
    if cache is not None and rows:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache, index=False)
    keep = [c for c in CELL_KEYS + ["rep", "run_id"] + LAT_COLS if c in valid]
    out = valid[keep].merge(out, on="run_id", how="inner") if not out.empty else out
    counts["analysed"] = len(out)
    return out, counts


def cells(pr: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in CELL_KEYS if k in pr]
    g = pr.groupby(keys, dropna=False)
    c = g[METRIC_COLS + [x for x in LAT_COLS if x in pr]].mean()
    c["n_reps"] = g.size()
    return c.reset_index()


def _rng(s: pd.Series) -> tuple[float, float]:
    s = s.dropna()
    return (float(s.min()), float(s.max())) if len(s) else (math.nan, math.nan)


def steps_table(pc: pd.DataFrame) -> pd.DataFrame:
    """Per GPU (main grid, closed loop): range of the idle -> load step and load -> idle drop."""
    d = pc[(pc.exp == "grid") & pc.phase.isin(["decode", "prefill"]) & pc.precision.isin(["bf16", "fp8", "int4"])]
    rows = []
    for gpu, g in d.groupby("gpu"):
        on, off = g.step_on_w / g.tdp_w, g.step_off_w / g.tdp_w
        rows.append({"gpu": gpu, "tdp_w": g.tdp_w.median(), "idle_w_min": g.idle_w.min(), "idle_w_max": g.idle_w.max(),
                     "step_on_frac_min": on.min(), "step_on_frac_max": on.max(),
                     "step_off_frac_min": off.min(), "step_off_frac_max": off.max(),
                     "rise_s_median": g.rise_s.median(), "rise_s_max": g.rise_s.max(),
                     "fall_s_median": g.fall_s.median(), "fall_s_max": g.fall_s.max(),
                     "settle_s_median": g.settle_s.median(), "settle_s_max": g.settle_s.max(),
                     "post_over_pre_min": g.post_over_pre.min(), "post_over_pre_max": g.post_over_pre.max(),
                     "n_cells": len(g)})
    return pd.DataFrame(rows)


def swing_table(pc: pd.DataFrame) -> pd.DataFrame:
    """1 s swing metrics per GPU x phase x batch (main grid; ranges over models and precisions) and
    per GPU x offered load (E9 open loop, batch = max concurrency)."""
    rows = []
    grid = pc[(pc.exp == "grid") & pc.precision.isin(["bf16", "fp8", "int4"])]
    grid = grid[grid.batch.isin(GRID_BATCHES)]  # capacity points (e.g. b61 on a 40 GB card) stay in power_cells
    for (gpu, phase, batch), g in grid.groupby(["gpu", "phase", "batch"]):
        rows.append({"source": "closed", "gpu": gpu, "phase": phase, "x": batch, **_swing(g)})
    if "load" in pc:
        for (gpu, load), g in pc[pc.exp == "e9"].groupby(["gpu", "load"]):
            rows.append({"source": "open", "gpu": gpu, "phase": "open", "x": load, **_swing(g)})
    return pd.DataFrame(rows)


def _swing(g: pd.DataFrame) -> dict:
    dp = g.dp_1s_max_w / g.tdp_w
    return {"cv_1s_median": g.cv_1s.median(), "cv_1s_max": g.cv_1s.max(), "par_1s_max": g.par_1s.max(),
            "dp_1s_frac_min": dp.min(), "dp_1s_frac_median": dp.median(), "dp_1s_frac_max": dp.max(),
            "mean_frac_median": (g.mean_w / g.tdp_w).median(), "n_cells": len(g)}


def _spearman(x: pd.Series, y: pd.Series) -> float:
    m = x.notna() & y.notna()
    return float(x[m].rank().corr(y[m].rank())) if m.sum() >= 3 else math.nan


def tpot_table(pc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decode cells with power variability and TPOT; plus the Spearman rank correlation per GPU and source
    between p50 TPOT and each variability measure."""
    if "tpot_p50_s" not in pc:
        return pd.DataFrame(), pd.DataFrame()
    closed = (pc.exp == "grid") & (pc.phase == "decode") & pc.precision.isin(GRID_PRECISIONS) & pc.batch.isin(GRID_BATCHES)
    d = pc[closed | (pc.exp == "e9")].dropna(subset=["tpot_p50_s"]).copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    d["source"] = np.where(d.exp == "e9", "open", "closed")
    d["tpot_p50_ms"], d["tpot_p90_ms"] = 1e3 * d.tpot_p50_s, 1e3 * d.get("tpot_p90_s", np.nan)
    d["cv_1s_pct"], d["dp_1s_pct_tdp"] = 100 * d.cv_1s, 100 * d.dp_1s_max_w / d.tdp_w
    d["mean_pct_tdp"] = 100 * d.mean_w / d.tdp_w
    cols = [c for c in ["source", "gpu", "model", "precision", "batch", "load", "tpot_p50_ms", "tpot_p90_ms", "cv_1s_pct",
                        "dp_1s_pct_tdp", "mean_pct_tdp", "n_reps"] if c in d]
    d = d[cols].sort_values(["source", "gpu", "model", "precision", "batch"])
    rho = [{"source": src, "gpu": gpu, "n_cells": len(g), "spearman_tpot_cv": _spearman(g.tpot_p50_ms, g.cv_1s_pct),
            "spearman_tpot_dp": _spearman(g.tpot_p50_ms, g.dp_1s_pct_tdp)} for (src, gpu), g in d.groupby(["source", "gpu"])]
    return d, pd.DataFrame(rho)


# ------------------------------------------------------------------ figures

def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_traces(results: Path, pr: pd.DataFrame, path: Path, model: str = "llama-3-8b", precision: str = "bf16"):
    """Example traces (P / TDP vs time) for decode/prefill at batch 1 and 64, one row per GPU."""
    plt = _mpl()
    d = pr[(pr.exp == "grid") & (pr.model == model) & (pr.precision == precision) & pr.batch.isin([1, 64])]
    gpus = sorted(d.gpu.unique(), key=lambda g: (g != ANCHOR_GPU, g))
    combos = [("decode", 1), ("decode", 64), ("prefill", 1), ("prefill", 64)]
    if not gpus:
        return
    fig, axes = plt.subplots(len(gpus), 4, figsize=(11, 1.9 * len(gpus) + 0.6), sharey=True, squeeze=False,
                             facecolor="#fcfcfb")
    for i, gpu in enumerate(gpus):
        for j, (phase, batch) in enumerate(combos):
            ax = axes[i][j]
            _style(ax)
            sel = d[(d.gpu == gpu) & (d.phase == phase) & (d.batch == batch)].sort_values("rep")
            if sel.empty:
                ax.set_visible(False)
                continue
            r = sel.iloc[0]
            tr = pd.read_csv(results / "traces" / f"{r.run_id}.csv.gz")
            col = power_column(tr)
            ax.plot(tr.t, tr[col] / r.tdp_w, color=PHASE_STYLE[phase][0], lw=1.2)
            ax.axhline(r.idle_w / r.tdp_w, color=INK2, lw=0.8, ls="--")
            ax.axhline(1.0, color=INK2, lw=0.6, ls=":")
            ax.set_ylim(0, 1.25)
            if i == 0:
                ax.set_title(f"{phase}, batch {batch}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{LABEL.get(gpu, gpu)}\nP / TDP", fontsize=8, color=INK2)
            if i == len(gpus) - 1:
                ax.set_xlabel("s from window start", fontsize=8, color=INK2)
    fig.suptitle(f"{model} {precision}, rep {int(d.rep.min()) if 'rep' in d else 0}: 100 ms trace "
                 "(dashed = idle before the run, dotted = TDP)", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_swing(sw: pd.DataFrame, path: Path):
    """Largest 1 s power change within a run (fraction of TDP) vs batch (closed loop) and vs offered
    load (E9), per GPU: median over models and precisions, band = min..max."""
    if sw.empty:
        return
    plt = _mpl()
    gpus = sorted(sw.gpu.unique(), key=lambda g: (g != ANCHOR_GPU, g))
    has_open = (sw.source == "open").any()
    ncol = 2 if has_open else 1
    fig, axes = plt.subplots(1, ncol, figsize=(3.6 * ncol, 2.8), squeeze=False, facecolor="#fcfcfb")
    ls = {g: s for g, s in zip(gpus, ["-", "--", ":", "-."])}
    ax = axes[0][0]
    _style(ax)
    for gpu in gpus:
        for phase in ["decode", "prefill"]:
            s = sw[(sw.source == "closed") & (sw.gpu == gpu) & (sw.phase == phase)].sort_values("x")
            if s.empty:
                continue
            c, m = PHASE_STYLE[phase]
            ax.fill_between(s.x, s.dp_1s_frac_min, s.dp_1s_frac_max, color=c, alpha=0.12, lw=0)
            ax.plot(s.x, s.dp_1s_frac_median, color=c, marker=m, ls=ls[gpu], lw=2, ms=5, mec="#fcfcfb", mew=1,
                    label=f"{LABEL.get(gpu, gpu)} {phase}")
    ax.set_xscale("log", base=2)
    xs = sorted(sw[sw.source == "closed"].x.unique())
    ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("batch (closed loop)", fontsize=8, color=INK2)
    ax.set_ylabel("largest 1 s power change / TDP", fontsize=8, color=INK2)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6.5, frameon=False)
    if has_open:
        ax = axes[0][1]
        _style(ax)
        c, m = PHASE_STYLE["open"]
        for gpu in gpus:
            s = sw[(sw.source == "open") & (sw.gpu == gpu)].sort_values("x")
            if not s.empty:
                ax.fill_between(s.x, s.dp_1s_frac_min, s.dp_1s_frac_max, color=c, alpha=0.12, lw=0)
                ax.plot(s.x, s.dp_1s_frac_median, color=c, marker=m, ls=ls[gpu], lw=2, ms=5, mec="#fcfcfb", mew=1,
                        label=f"{LABEL.get(gpu, gpu)} open loop")
        ax.set_xlabel("offered load (fraction of capacity, E9)", fontsize=8, color=INK2)
        ax.legend(fontsize=6.5, frameon=False)
        ax.sharey(axes[0][0])
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_tpot(tt: pd.DataFrame, path: Path):
    """Power variability vs time between output tokens (p50 TPOT, log), one column per GPU. Rows: 1 s CV of power,
    largest 1 s change / TDP. Closed loop: color = precision, marker = batch, line = model (batch order).
    Open loop (E9): hollow markers, same colors."""
    if tt.empty:
        return
    plt = _mpl()
    from matplotlib.lines import Line2D

    gpus = sorted(tt.gpu.unique(), key=lambda g: (g != ANCHOR_GPU, g))
    rows = [("cv_1s_pct", "1 s CV of power (%)"), ("dp_1s_pct_tdp", "largest 1 s change (% of TDP)")]
    fig, axes = plt.subplots(2, len(gpus), figsize=(3.4 * len(gpus), 5.0), sharex="col", sharey="row",
                             squeeze=False, facecolor="#fcfcfb")
    for j, gpu in enumerate(gpus):
        g = tt[tt.gpu == gpu]
        for i, (col, ylabel) in enumerate(rows):
            ax = axes[i][j]
            _style(ax)
            cl = g[g.source == "closed"]
            for (model, prec), s in cl.groupby(["model", "precision"]):
                s = s.sort_values("batch")
                c = PREC_COLORS.get(prec, INK2)
                ax.plot(s.tpot_p50_ms, s[col], color=c, ls=MODEL_LS.get(model, ":"), lw=1.2, alpha=0.7, zorder=2)
                for r in s.itertuples():
                    ax.plot(r.tpot_p50_ms, getattr(r, col), color=c, marker=BATCH_MARKERS.get(int(r.batch), "o"), ms=6,
                            mec="#fcfcfb", mew=1, ls="none", zorder=3)
            op = g[g.source == "open"]
            for r in op.itertuples():
                ax.plot(r.tpot_p50_ms, getattr(r, col), color=PREC_COLORS.get(r.precision, INK2), marker="o", ms=6,
                        mfc="none", mew=1.4, ls="none", zorder=3)
            ax.set_xscale("log")
            ticks = [t for t in (2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500) if g.tpot_p50_ms.min() / 1.3 <= t <= g.tpot_p50_ms.max() * 1.3]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(LABEL.get(gpu, gpu), fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=INK2)
            if i == len(rows) - 1:
                ax.set_xlabel("p50 time between output tokens (ms)", fontsize=8, color=INK2)
    hd = [Line2D([], [], color=PREC_COLORS[p], lw=2, label=p) for p in GRID_PRECISIONS if p in set(tt.precision)]
    hd += [Line2D([], [], color=INK2, marker=m, ls="none", ms=6, label=f"batch {b}") for b, m in BATCH_MARKERS.items()
           if b in set(tt[tt.source == "closed"].batch)]
    hd += [Line2D([], [], color=INK2, ls=ls, lw=1.2, label=LABEL_MODEL.get(m, m)) for m, ls in MODEL_LS.items()
           if m in set(tt.model)]
    if (tt.source == "open").any():
        hd.append(Line2D([], [], color=INK2, marker="o", mfc="none", ls="none", ms=6, label="open loop (E9)"))
    fig.tight_layout()
    fig.legend(handles=hd, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ driver

def run(results: Path, out: Path | None = None, runs: pd.DataFrame | None = None) -> dict:
    out = out or results / "analysis" / "power"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    runs = load_runs(results) if runs is None else runs
    if runs.empty or not (results / "traces").exists():
        print(f"power_dynamics: no runs or no traces under {results}")
        return {}
    for k in CELL_KEYS:
        if k not in runs:
            runs = runs.assign(**{k: np.nan})
    pr, counts = per_run(results, runs, cache=out / "power_runs_cache.csv")
    if pr.empty:
        print(f"power_dynamics: no valid runs with traces ({counts})")
        return counts
    pc = cells(pr)
    st, sw = steps_table(pc), swing_table(pc)
    tt, rho = tpot_table(pc)
    for name, df in [("power_runs", pr), ("power_cells", pc), ("power_steps", st), ("power_swing", sw),
                     ("power_tpot", tt), ("power_tpot_corr", rho)]:
        df.to_csv(out / f"{name}.csv", index=False)
    plot_traces(results, pr, out / "figures" / "power_traces.png")
    plot_swing(sw, out / "figures" / "power_swing.png")
    plot_tpot(tt, out / "figures" / "power_tpot.png")
    report = ["# Power dynamics (load steps, ramps, swings)\n",
              f"Runs: {counts['runs']} ({counts['invalid']} invalid, not analysed); valid runs analysed: "
              f"{counts['analysed']}; valid runs without a trace: {counts['no_trace']}; unreadable: {counts['unreadable']}.\n",
              "Times are upper bounds: the NVML power reading itself needs ~1 s to reach 90% of a step (E0).\n",
              "## Idle <-> load steps per GPU (main grid, closed loop)\n", _md(st),
              "## 1 s swings (closed loop per batch; E9 open loop per offered load)\n", _md(sw),
              "## Power variability vs time between output tokens (decode; Spearman rank correlation per GPU)\n", _md(rho),
              "## Figures\n", "![traces](figures/power_traces.png)\n", "![swing](figures/power_swing.png)\n",
              "![tpot](figures/power_tpot.png)\n"]
    (out / "report.md").write_text("\n".join(report))
    print(f"wrote {out}/report.md ({counts['analysed']} runs)")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--out", default=None, help="default: <results>/analysis/power")
    a = ap.parse_args(argv)
    run(Path(a.results), Path(a.out) if a.out else None)


if __name__ == "__main__":
    main()
