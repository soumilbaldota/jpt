"""Aggregate raw runs and answer Q1.

    python -m jpt.analyze                      # reads results/raw, writes results/analysis
    python -m jpt.analyze --results results/smoke

Outputs (results/analysis/):
  runs.csv            one row per measured run (flattened)
  summary.csv         mean / std / CV over repetitions per (gpu, model, precision, phase, batch)
  decode_split.csv    decode-only J/token = (E_decode - n_req * E_prefill_per_req) / output tokens
  factor_ratios.csv   Q1: worst/best J/token across one factor, others held fixed
  shapley.csv         Q1: baseline (L4, BF16, b=1) -> target, log-space Shapley split per factor
  main_effects.csv    log-linear main-effects fit (multiplicative factor per level) + R^2
  accuracy.csv        lm-eval scores per (model, precision, task)
  checks.csv          measurement health: trace/counter agreement, concurrency, preemptions
  figures/*.png, report.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RESULTS

KEYS = ["gpu", "model", "precision", "phase", "batch"]
FACTORS = ["gpu", "precision", "batch"]
METRICS = ["j_per_output_token", "j_per_output_token_idle_sub", "j_per_request", "j_per_input_token",
           "output_tok_per_s", "mean_power_w", "idle_power_w", "ttft_mean_s", "tpot_mean_s",
           "peak_mem_used_gb", "effective_concurrency", "duration_s", "trace_vs_counter", "max_temp_c",
           "mean_sm_clock_mhz", "energy_j", "energy_idle_sub_j", "n_requests", "output_tokens"]


# ------------------------------------------------------------------ loading

def load_runs(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "raw").glob("*.json")):
        if f.name.startswith("capacity__"):
            continue
        d = json.loads(f.read_text())
        row = {**d["spec"], **d["result"], **{k: v for k, v in d["energy"].items()}}
        for k, v in d.get("vllm_metrics", {}).items():
            row[f"vllm_{k}"] = v
        srv = d.get("server", {})
        row["max_batch_fits"] = srv.get("max_batch_fits")
        row["vllm_version"] = d.get("provenance", {}).get("versions", {}).get("vllm")
        row["gpu_name"] = d.get("provenance", {}).get("gpu_info", {}).get("name")
        rows.append(row)
    return pd.DataFrame(rows)


def load_capacity(results: Path) -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted((results / "raw").glob("capacity__*.json"))]
    return pd.DataFrame([{k: r.get(k) for k in ["gpu", "model", "precision", "max_batch_fits", "skipped_batches"]}
                         for r in rows])


def load_accuracy(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "accuracy").glob("*.json")):
        d = json.loads(f.read_text())
        for task, metrics in d["results"].items():
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and "stderr" not in k and k != "alias":
                    rows.append({"model": d["model"], "precision": d["precision"], "gpu": d.get("gpu", "unknown"), "task": task,
                                 "metric": k.split(",")[0], "filter": (k.split(",") + [""])[1],
                                 "value": v, "stderr": metrics.get(k.replace(",", "_stderr,", 1))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ aggregation

def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in METRICS if c in runs]
    g = runs.groupby(KEYS)[cols]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_reps"))
    s["j_per_output_token_cv"] = s["j_per_output_token_std"] / s["j_per_output_token_mean"]
    return s.reset_index()


def decode_split(summary: pd.DataFrame) -> pd.DataFrame:
    """Subtract measured prefill energy (same batch) from decode runs."""
    dec = summary[summary.phase == "decode"].set_index(["gpu", "model", "precision", "batch"])
    pre = summary[summary.phase == "prefill"].set_index(["gpu", "model", "precision", "batch"])
    j = dec.join(pre[["j_per_request_mean", "energy_j_mean", "n_requests_mean"]], rsuffix="_prefill", how="inner")
    if j.empty:
        return pd.DataFrame()
    e_pre = j["n_requests_mean"] * j["j_per_request_mean_prefill"]
    out = pd.DataFrame({
        "j_per_output_token": j["j_per_output_token_mean"],
        "prefill_j_per_request": j["j_per_request_mean_prefill"],
        "prefill_share": e_pre / j["energy_j_mean"],
        "decode_only_j_per_output_token": (j["energy_j_mean"] - e_pre) / j["output_tokens_mean"],
    })
    return out.reset_index()


def factor_ratios(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """For each factor: worst/best of `metric` across its levels, other factors fixed."""
    rows = []
    for f in FACTORS:
        others = ["model"] + [x for x in FACTORS if x != f]
        for key, grp in df.groupby(others):
            grp = grp.dropna(subset=[metric])
            if grp[f].nunique() < 2:
                continue
            best, worst = grp.loc[grp[metric].idxmin()], grp.loc[grp[metric].idxmax()]
            rows.append({"factor": f, **dict(zip(others, key)), "levels": sorted(grp[f].unique().tolist()),
                         "best": best[f], "worst": worst[f], "best_value": best[metric],
                         "worst_value": worst[metric], "ratio_worst_over_best": worst[metric] / best[metric]})
    return pd.DataFrame(rows)


def shapley(df: pd.DataFrame, metric: str, baseline=("l4", "bf16", 1)) -> pd.DataFrame:
    """Split log(J_target / J_baseline) among gpu, precision, batch (exact 3-player Shapley)."""
    rows = []
    n = len(FACTORS)
    for model, grp in df.groupby("model"):
        val = {(r.gpu, r.precision, r.batch): r[metric] for _, r in grp.iterrows() if pd.notna(r[metric])}
        if baseline not in val:
            continue
        for target in val:
            if any(t == b for t, b in zip(target, baseline)):
                continue

            def cfg(S):
                return tuple(target[i] if i in S else baseline[i] for i in range(n))

            corners = {S: cfg(S) for k in range(n + 1) for S in itertools.combinations(range(n), k)}
            if not all(c in val for c in corners.values()):
                continue
            v = {S: math.log(val[c]) for S, c in corners.items()}
            phi = []
            for i in range(n):
                tot = 0.0
                for k in range(n):
                    for S in itertools.combinations([j for j in range(n) if j != i], k):
                        Si = tuple(sorted(S + (i,)))
                        w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                        tot += w * (v[Si] - v[S])
                phi.append(tot)
            rows.append({"model": model, "baseline": baseline, "target": target,
                         "j_baseline": val[baseline], "j_target": val[target],
                         "total_ratio": val[baseline] / val[target],
                         **{f"{FACTORS[i]}_factor": math.exp(-phi[i]) for i in range(n)},
                         **{f"{FACTORS[i]}_share_of_log": phi[i] / sum(phi) if sum(phi) else float("nan")
                            for i in range(n)}})
    out = pd.DataFrame(rows)
    return out.sort_values("total_ratio", ascending=False) if not out.empty else out


def main_effects(df: pd.DataFrame, metric: str, batches: list[int] | None = None) -> tuple[pd.DataFrame, float]:
    d = df.dropna(subset=[metric])
    if batches:
        d = d[d.batch.isin(batches)]
    cols = ["model", "gpu", "precision", "batch"]
    d = d[[*cols, metric]].copy()
    if len(d) < 4:
        return pd.DataFrame(), float("nan")
    for c in cols:
        d[c] = d[c].astype(str)
    X = pd.get_dummies(d[cols], drop_first=True, dtype=float)
    X.insert(0, "intercept", 1.0)
    y = np.log(d[metric].to_numpy(dtype=float))
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    pred = X.to_numpy() @ beta
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum() if len(y) > 1 else float("nan")
    refs = {c: sorted(d[c].unique(), key=lambda s: (len(s), s))[0] for c in cols}
    rows = [{"term": t, "multiplier_vs_reference": math.exp(b)} for t, b in zip(X.columns, beta)]
    out = pd.DataFrame(rows)
    out.attrs["reference_levels"] = refs
    return out, r2


# ------------------------------------------------------------------ plots

PREC_COLORS = {"bf16": "#2a78d6", "fp8": "#eb6834", "int4": "#1baf7a", "int4-kv16": "#4a3aa7"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_vs_batch(summary: pd.DataFrame, metric: str, ylabel: str, path: Path, logy=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    d = summary[summary.phase == "decode"]
    if d.empty:
        return
    models, gpus = sorted(d.model.unique()), sorted(d.gpu.unique())
    fig, axes = plt.subplots(len(models), len(gpus), figsize=(3.6 * len(gpus), 2.8 * len(models)),
                             sharex=True, sharey=True, squeeze=False, facecolor="#fcfcfb")
    for i, m in enumerate(models):
        for j, g in enumerate(gpus):
            ax = axes[i][j]
            _style(ax)
            ends = []
            for prec, sub in d[(d.model == m) & (d.gpu == g)].groupby("precision"):
                sub = sub.sort_values("batch")
                c = PREC_COLORS.get(prec, INK2)
                ax.errorbar(sub.batch, sub[f"{metric}_mean"], yerr=sub.get(f"{metric}_std"), color=c,
                            lw=2, marker="o", ms=4, capsize=2, label=prec)
                last = sub.iloc[-1]
                ends.append((last[f"{metric}_mean"], last.batch, prec))
            placed = []  # direct labels only where they do not collide
            for y, x, prec in sorted(ends):
                ly = math.log10(y) if logy and y > 0 else y
                span = 0.05 if logy else 0.05 * max(e[0] for e in ends)
                if all(abs(ly - q) > span for q in placed):
                    ax.annotate(prec, (x, y), xytext=(5, 0), textcoords="offset points",
                                fontsize=7, color=INK2, va="center")
                    placed.append(ly)
            ax.set_xscale("log", base=2)
            xs = sorted(d.batch.unique())
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.minorticks_off()
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{m} · {g}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=INK2)
            if i == len(models) - 1:
                ax.set_xlabel("concurrent requests (batch)", fontsize=8, color=INK2)
    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_tradeoff(summary: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = summary[summary.phase == "decode"]
    if d.empty or "tpot_mean_s_mean" not in d:
        return
    gpus = sorted(d.gpu.unique())
    fig, axes = plt.subplots(1, len(gpus), figsize=(3.8 * len(gpus), 3), sharey=True, squeeze=False,
                             facecolor="#fcfcfb")
    for j, g in enumerate(gpus):
        ax = axes[0][j]
        _style(ax)
        for (prec, model), sub in d[d.gpu == g].groupby(["precision", "model"]):
            sub = sub.sort_values("batch")
            ax.plot(sub.tpot_mean_s_mean * 1e3, sub.j_per_output_token_mean, color=PREC_COLORS.get(prec, INK2),
                    lw=2, marker="o" if "granite" in model else "s", ms=4, label=f"{prec} · {model}")
        ax.set_yscale("log")
        ax.set_xlabel("time per output token (ms)", fontsize=8, color=INK2)
        ax.set_title(g, fontsize=9, color=INK)
    axes[0][0].set_ylabel("J per output token", fontsize=8, color=INK2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_agreement(runs: pd.DataFrame, path: Path, tol: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "trace_vs_counter" not in runs or runs.trace_vs_counter.dropna().empty:
        return
    fig, ax = plt.subplots(figsize=(4.5, 2.8), facecolor="#fcfcfb")
    _style(ax)
    for k, (g, sub) in enumerate(runs.groupby("gpu")):
        ax.hist(sub.trace_vs_counter * 100, bins=30, color=["#2a78d6", "#eb6834"][k % 2], alpha=0.75,
                label=g, edgecolor="#fcfcfb", linewidth=1)
    ax.axvline(tol * 100, color=INK2, lw=1, ls="--")
    ax.text(tol * 100, ax.get_ylim()[1] * 0.95, f" {tol * 100:.0f}% tolerance", fontsize=7, color=INK2, va="top")
    ax.set_xlabel("|trace − counter| / counter (%)", fontsize=8, color=INK2)
    ax.set_ylabel("runs", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ------------------------------------------------------------------ report

def _md(df: pd.DataFrame, floatfmt=".4g") -> str:
    if df is None or df.empty:
        return "_(no data yet)_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else format(x, floatfmt))
    rows = [["" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v) for v in r]
            for r in d.values.tolist()]
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--metric", default="j_per_output_token",
                    help="J/token variant for Q1 (j_per_output_token | j_per_output_token_idle_sub)")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--grid-batches", nargs="*", type=int, default=[1, 4, 16, 28, 64],
                    help="batches used for the main-effects fit (capacity points excluded)")
    a = ap.parse_args(argv)
    res = Path(a.results)
    out = res / "analysis"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    runs = load_runs(res)
    if runs.empty:
        print(f"no runs in {res}/raw")
        return
    runs.to_csv(out / "runs.csv", index=False)
    summ = summarize(runs)
    summ.to_csv(out / "summary.csv", index=False)
    split = decode_split(summ)
    split.to_csv(out / "decode_split.csv", index=False)
    cap = load_capacity(res)
    cap.to_csv(out / "capacity.csv", index=False)

    dec = summ[summ.phase == "decode"].rename(columns={f"{a.metric}_mean": "J"})
    fr = factor_ratios(dec, "J")
    fr.to_csv(out / "factor_ratios.csv", index=False)
    sh = shapley(dec, "J")
    sh.to_csv(out / "shapley.csv", index=False)
    me, r2 = main_effects(dec, "J", a.grid_batches)
    me.to_csv(out / "main_effects.csv", index=False)
    acc = load_accuracy(res)
    acc.to_csv(out / "accuracy.csv", index=False)

    check_cols = [c for c in ["run_id", "duration_s", "trace_vs_counter", "zeus_vs_counter", "agreement_ok",
                              "effective_concurrency", "vllm_running_mean", "vllm_waiting_max",
                              "vllm_preemptions", "vllm_prefix_cache_hits", "short_run", "max_temp_c"] if c in runs]
    checks = runs[check_cols]
    checks.to_csv(out / "checks.csv", index=False)

    plot_vs_batch(summ, a.metric, "J per output token", out / "figures" / "j_per_token_vs_batch.png")
    plot_vs_batch(summ, "mean_power_w", "mean GPU power (W)", out / "figures" / "power_vs_batch.png", logy=False)
    plot_vs_batch(summ, "output_tok_per_s", "output tokens / s", out / "figures" / "throughput_vs_batch.png")
    plot_tradeoff(summ, out / "figures" / "energy_latency_tradeoff.png")
    plot_agreement(runs, out / "figures" / "trace_vs_counter.png", a.tolerance)

    # factor summary: median / range of the worst/best ratio per factor
    fsum = (fr.groupby("factor")["ratio_worst_over_best"]
            .agg(["count", "median", "min", "max"]).reset_index()) if not fr.empty else pd.DataFrame()

    n_bad = int((~runs.agreement_ok.astype(bool)).sum()) if "agreement_ok" in runs else 0
    tbl = summ[summ.phase == "decode"][["gpu", "model", "precision", "batch", "n_reps",
                                        f"{a.metric}_mean", f"{a.metric}_std", "output_tok_per_s_mean",
                                        "mean_power_w_mean", "tpot_mean_s_mean"]]
    report = [
        "# Joules per token — analysis report\n",
        f"Runs: {len(runs)} | metric: `{a.metric}` | trace/counter disagreement > {a.tolerance:.0%}: "
        f"{n_bad} runs | vLLM: {sorted(runs.vllm_version.dropna().unique().tolist())}\n",
        "## Q1 — factor ratios (worst / best, other factors fixed)\n", _md(fsum),
        "Full table: `factor_ratios.csv`.\n",
        "## Q1 — Shapley split, baseline L4 · BF16 · batch 1 → target\n",
        "`*_factor` = multiplicative J/token reduction attributed to that factor; their product equals "
        "`total_ratio`. Only targets whose 8 corner configurations were all measured appear.\n",
        _md(sh.head(12)[[c for c in sh.columns if c != "baseline"]] if not sh.empty else sh),
        f"## Q1 — main-effects log-linear fit (R² = {r2:.3f})\n", _md(me),
        "## Batch limits from KV-cache capacity\n", _md(cap),
        "## Decode-phase table\n", _md(tbl),
        "## Prefill / decode split\n", _md(split),
        "## Accuracy\n", _md(acc.pivot_table(index=["model", "precision", "gpu"], columns=["task", "metric"],
                                              values="value").reset_index() if not acc.empty else acc),
        "## Figures\n",
        *[f"![{p.stem}](figures/{p.name})\n" for p in sorted((out / "figures").glob("*.png"))],
    ]
    (out / "report.md").write_text("\n".join(report))
    print(f"wrote {out}/report.md ({len(runs)} runs)")


if __name__ == "__main__":
    main()
