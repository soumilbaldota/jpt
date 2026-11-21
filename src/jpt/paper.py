"""Generate the paper's numbers and tables from results/analysis/*.csv (nothing typed by hand).

    python -m jpt.paper            # -> paper/generated.tex, paper/tables/*.tex, paper/figures/*.png

Run after `python -m jpt.analyze` and `python -m jpt.published compare --all`.
"""
from __future__ import annotations

import argparse
import ast
import json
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
PL = {"a6000": 300, "l40s": 350, "l40": 300, "h100": 350, "rtxpro6000": 600}  # enforced power limits (W), from NVML


def _read(a: Path, name: str) -> pd.DataFrame:
    p = a / name
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()


def macro_name(*parts) -> str:
    """LaTeX macro names may only contain letters: digits are spelled out."""
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
             "7": "Seven", "8": "Eight", "9": "Nine"}
    toks = [t for p in parts for t in re.split(r"[^A-Za-z0-9]+", str(p)) if t]
    s = "".join(t[0].upper() + t[1:] for t in toks)
    s = "".join(words.get(c, c) for c in s)
    return re.sub(r"[^A-Za-z]", "", s)


def fmt(x, digits=3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if digits == 3 and 1 <= abs(x) < 10:
        return f"{x:.2f}"  # keep trailing zeros: 1.00, 2.90
    if digits == 3 and 0.1 <= abs(x) < 1:
        return f"{x:.3f}"  # 0.900, not 0.9
    return f"{x:.{digits}g}"


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def table(path: Path, header: list[str], rows: list[list[str]], align: str, caption: str, label: str, wide=False,
          fit=True):
    """booktabs table; fit=True shrinks it to the column/text width if (and only if) it is wider."""
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    tab = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule",
           *[" & ".join(r) + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"]
    if fit:
        tab = [rf"\fitto{{{width}}}{{%"] + tab + ["}"]
    lines = [rf"\begin{{{env}}}[t]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}", *tab, rf"\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n")


def _short_model(m) -> str:
    m = str(m).lower()
    if m.startswith("3b"):
        return "3B"
    if "granite" in m:
        return "Granite-8B"
    if "llama" in m:
        return "Llama-8B"
    return ""


def plot_q2(q2: pd.DataFrame, path: Path):
    """Published J/token vs. our closest cells (log x). Filled diamond = measured published value,
    hollow = rated/derived/upper bound. Ours: A6000 (anchor) and, if different, the best GPU."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    from .analyze import INK, INK2, _style

    d = q2[q2.our_gpu.notna() & q2.published_j_per_token.notna()]
    if d.empty:
        return
    ids = list(dict.fromkeys(d.id))
    fig, ax = plt.subplots(figsize=(6.6, 0.4 * len(ids) + 1.3), facecolor="#fcfcfb")
    _style(ax)
    labels, seen = [], set()

    def lab(k):
        if k in seen:
            return None
        seen.add(k)
        return k

    for y, pid in enumerate(ids):
        g = d[d.id == pid]
        first = g.iloc[0]
        pub = first.published_j_per_token
        bnd = str(first.boundary)
        measured = not any(w in bnd for w in ["rated", "derived", "assumed"]) and "envelope" not in pid
        anc = g[g.our_gpu == ANCHOR_GPU]
        best = g.loc[g.our_j_per_token.idxmin()]
        xs = [pub, best.our_j_per_token] + ([anc.our_j_per_token.iloc[0]] if len(anc) else [])
        ax.plot([min(xs), max(xs)], [y, y], color="#e4e3df", lw=2, zorder=1)
        ax.plot(pub, y, "D", ms=6, zorder=3, color=INK, mfc=INK if measured else "#fcfcfb", mew=1.4,
                label=lab("published, measured" if measured else "published, rated / derived / bound"))
        if len(anc):
            ax.plot(anc.our_j_per_token.iloc[0], y, "o", color="#2a78d6", ms=7, mec="#fcfcfb", mew=1.5, zorder=4,
                    label=lab(f"ours, {GPU_LABEL[ANCHOR_GPU]}"))
        if best.our_gpu != ANCHOR_GPU:
            ax.plot(best.our_j_per_token, y, "s", color="#eb6834", ms=6, mec="#fcfcfb", mew=1.5, zorder=4,
                    label=lab("ours, best other GPU"))
            ax.annotate(GPU_LABEL.get(best.our_gpu, best.our_gpu), (best.our_j_per_token, y), xytext=(0, -9),
                        textcoords="offset points", fontsize=6, color=INK2, ha="center")
        name = first.system.split(" (")[0]
        b = f", b{int(first.batch)}" if pd.notna(first.get("batch")) else ""
        labels.append(f"{name} {first.ref}, {_short_model(first.published_model)}{b} [{bnd.split(' (')[0]}]")
    ax.set_yticks(range(len(ids)), labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("J per output token (log scale)", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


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
        commits = sorted(runs.git_commit.dropna().str[:7].unique())
        M["NHarnessCommits"] = str(len(commits))
        M["HarnessCommits"] = ", ".join(rf"\texttt{{{c}}}" for c in commits)
        M["NDirtyRuns"] = str(int(runs.git_dirty.fillna(False).astype(bool).sum())) if "git_dirty" in runs else "0"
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
    # ---------------------------------------------------------------- claim-specific macros
    if not dec.empty and not runs.empty:
        lim = runs.groupby("gpu").apply(lambda g: g.get("power_limit_w", pd.Series(dtype=float)).max()
                                        if "power_limit_w" in g else float("nan"))
        d0 = dec[dec.precision.isin(GRID_PRECISIONS)]
        for g, sub in d0.groupby("gpu"):
            limit = PL.get(g)
            if limit:
                M[macro_name("CapShare", g)] = fmt(100 * (sub.mean_power_w_mean >= 0.97 * limit).mean(), 3)
                M[macro_name("PowerMin", g)] = fmt(sub.mean_power_w_mean.min(), 3)
                M[macro_name("PowerMax", g)] = fmt(sub.mean_power_w_mean.max(), 3)
        piv = d0.pivot_table(index=["gpu", "model", "batch"], columns="precision", values="j_per_output_token_mean")
        for p_ in ["fp8", "int4"]:
            if p_ in piv and "bf16" in piv:
                r = (piv["bf16"] / piv[p_]).dropna().reset_index()
                for b in [1, 64]:
                    v = r[r.batch == b][0]
                    if len(v):
                        M[macro_name(p_, "Gain", "B", b, "Median")] = fmt(v.median(), 3)
                        M[macro_name(p_, "Gain", "B", b, "Min")] = fmt(v.min(), 3)
                        M[macro_name(p_, "Gain", "B", b, "Max")] = fmt(v.max(), 3)
        # per-GPU precision gains (median over models) at batch 1 and 64
        if "bf16" in piv:
            for p_ in ["fp8", "int4"]:
                if p_ not in piv:
                    continue
                r = (piv["bf16"] / piv[p_]).dropna().reset_index()
                for (g, b), v in r.groupby(["gpu", "batch"])[0]:
                    if b in (1, 64):
                        M[macro_name(p_, "Gain", g, "B", b)] = fmt(v.median(), 3)
        bt = d0.pivot_table(index=["gpu", "model", "precision"], columns="batch", values="j_per_output_token_mean")
        if 1 in bt and 64 in bt:
            r = (bt[1] / bt[64]).dropna()
            M["BatchOneToSixtyFourMedian"] = fmt(r.median(), 3)
            M["BatchOneToSixtyFourMin"] = fmt(r.min(), 3)
            M["BatchOneToSixtyFourMax"] = fmt(r.max(), 3)
    if not abl.empty:
        for b in [1, 64]:
            v = abl[abl.batch == b]
            if len(v):
                M[macro_name("KvEightGain", "B", b, "Median")] = fmt((1 / v.kv8_over_kv16).median(), 3)
                M[macro_name("KvEightGain", "B", b, "Min")] = fmt((1 / v.kv8_over_kv16).min(), 3)
                M[macro_name("KvEightGain", "B", b, "Max")] = fmt((1 / v.kv8_over_kv16).max(), 3)
                M[macro_name("WeightGain", "B", b, "Median")] = fmt(v.weights_effect_bf16_over_int4kv16.median(), 3)
        M["AblationGpus"] = ", ".join(GPU_LABEL.get(g, g) for g in sorted(abl.gpu.unique()))
    if not sh.empty:
        top = sh.sort_values("total_ratio", ascending=False).iloc[0]
        tgt = eval(top.target) if isinstance(top.target, str) else top.target
        M["ShapTopModel"] = MODEL_LABEL.get(top.model, top.model)
        M["ShapTopTarget"] = esc(f"{GPU_LABEL.get(tgt[0], tgt[0])}$\\cdot${PREC_LABEL.get(tgt[1], tgt[1])}$\\cdot$batch~{tgt[2]}")
        M["ShapTopTotal"] = fmt(top.total_ratio, 3)
        for f_ in ["gpu", "precision", "batch"]:
            M[macro_name("ShapTop", f_)] = fmt(top[f"{f_}_factor"], 3)
            M[macro_name("ShapTop", f_, "SharePct")] = fmt(100 * top[f"{f_}_share_of_log"], 2)
        # shares of log reduction, median over all fully measured targets
        for f_ in ["gpu", "precision", "batch"]:
            M[macro_name("ShapAll", f_, "SharePctMedian")] = fmt(100 * sh[f"{f_}_share_of_log"].median(), 2)
    if not dec.empty:  # TPOT at NorthPole's operating point (Granite, INT4, batch 28)
        c = dec[(dec.model == "granite-3.3-8b") & (dec.precision == "int4") & (dec.batch == 28)]
        if len(c):
            M["TpotNpPointMinMs"] = fmt(1e3 * c.tpot_mean_s_mean.min(), 3)
            M["TpotNpPointMaxMs"] = fmt(1e3 * c.tpot_mean_s_mean.max(), 3)
    # E6: L4-sized memory budget (bf16-mem24) vs the full card at the same GPU
    if not cap.empty and not dec.empty:
        for _, c in cap[cap.precision == "bf16-mem24"].iterrows():
            fit = c.max_batch_fits
            if pd.isna(fit):
                continue
            fit = int(fit)
            k = macro_name("ESix", str(c.model).split("-")[0])
            capcell = dec[(dec.gpu == c.gpu) & (dec.model == c.model) & (dec.precision == "bf16-mem24") & (dec.batch == fit)]
            full = dec[(dec.gpu == c.gpu) & (dec.model == c.model) & (dec.precision == "bf16") & (dec.batch == 64)]
            M[k + "Fit"] = str(fit)
            if len(capcell) and len(full):
                M[k + "JCap"] = fmt(capcell.j_per_output_token_mean.iloc[0], 3)
                M[k + "JSixFour"] = fmt(full.j_per_output_token_mean.iloc[0], 3)
                M[k + "Penalty"] = fmt(capcell.j_per_output_token_mean.iloc[0] / full.j_per_output_token_mean.iloc[0], 3)
    if not cap.empty:  # vLLM-reported KV capacity (max concurrent 2,048-token requests)
        for _, c in cap[cap.max_batch_fits.notna()].iterrows():
            M[macro_name("Cap", c.gpu, str(c.model).split("-")[0], c.precision)] = str(int(c.max_batch_fits))
    # accuracy: change vs BF16 (percentage points) per model / task / precision, and FP8 numerics check
    if not acc.empty:
        main_metric = {"gsm8k": ("exact_match", "strict-match"), "arc_challenge": ("acc_norm", "none"),
                       "hellaswag": ("acc_norm", "none"), "mmlu": ("acc", "none")}
        am = acc[acc.apply(lambda r: r.task in main_metric and r.metric == main_metric[r.task][0]
                           and (r.task != "gsm8k" or r["filter"] == "strict-match"), axis=1)]
        val = am.groupby(["model", "precision", "task"]).value.mean() * 100  # mean over GPUs where repeated
        for (m, t), v in val.xs("bf16", level="precision").items() if "bf16" in val.index.get_level_values(1) else []:
            for p_ in ["fp8", "int4"]:
                if (m, p_, t) in val.index:
                    M[macro_name("AccDelta", m.split("-")[0], p_, t)] = f"{val[(m, p_, t)] - v:+.1f}"
        deltas = {}
        for p_ in ["fp8", "int4"]:
            ds = [val[(m, p_, t)] - val[(m, "bf16", t)] for m in val.index.get_level_values(0).unique()
                  for t in main_metric if (m, p_, t) in val.index and (m, "bf16", t) in val.index]
            if ds:
                M[macro_name("AccDelta", p_, "Min")] = f"{min(ds):+.1f}"
                M[macro_name("AccDelta", p_, "Max")] = f"{max(ds):+.1f}"
                M[macro_name("AccDelta", p_, "N")] = str(len(ds))
        f8 = am[am.precision == "fp8"].pivot_table(index=["model", "task"], columns="gpu", values="value") * 100
        if ANCHOR_GPU in f8 and f8.shape[1] > 1:
            other = [c for c in f8.columns if c != ANCHOR_GPU]
            diff = (f8[other].sub(f8[ANCHOR_GPU], axis=0)).abs().stack().dropna()
            if len(diff):
                M["AccFpEightNumericsMaxDiff"] = f"{diff.max():.1f}"
        se = am.groupby("task").stderr.median() * 100
        for t, v in se.items():
            M[macro_name("AccStderr", t)] = f"{v:.1f}"
    # sensor characterisation numbers quoted in the text
    if not sensor.empty:
        for _, r in sensor.iterrows():
            M[macro_name("UpdPowerMs", r.gpu)] = f"{r.update_power_usage_ms:.0f}"
            M[macro_name("UpdCounterMs", r.gpu)] = f"{r.update_energy_counter_ms:.0f}"
        M["RiseNinetyMaxS"] = f"{sensor.step_rise_90_ms.max() / 1000:.1f}"
        M["SquareWorstMaxPct"] = f"{100 * sensor.square_worst_trace_vs_counter.max():.0f}"
    pilot = Path(a.results) / "sensor_pilot"
    for f in pilot.glob("*/summary.json"):
        d = json.loads(f.read_text())
        M["PilotSteadyDiffPct"] = f"{100 * d['steady']['trace_vs_counter']:.0f}"
    # boards behind the split A6000 INT4 group (node-JIT vs AOT FlashInfer): fingerprint difference
    if not runs.empty and "flashinfer_build" in runs and not boards.empty:
        r4 = runs[(runs.gpu == ANCHOR_GPU) & runs.flashinfer_build.isin(["node-jit", "aot"])]
        fp = boards.groupby("uuid").mj_per_matmul.mean()
        u = {b: r4[r4.flashinfer_build == b].gpu_uuid.dropna().unique() for b in ["node-jit", "aot"]}
        if all(len(v) == 1 and v[0] in fp.index for v in u.values()):
            M["SplitBoardDiffPct"] = f"{100 * (fp[u['aot'][0]] / fp[u['node-jit'][0]] - 1):.1f}"
    # analytic capacity model (jpt.plan): L4 predictions and validation against vLLM's measured capacity
    from .config import load_config
    from .plan import max_batch as plan_max_batch

    cfgx = load_config("configs/experiment.yaml")
    for m in ["granite-3.3-8b", "llama-3-8b"]:
        for p_ in GRID_PRECISIONS:
            M[macro_name("PlanLFour", m.split("-")[0], p_)] = str(plan_max_batch(cfgx, "l4", m, p_))
    if not cap.empty:
        errs = []
        for _, c in cap[cap.precision.isin(GRID_PRECISIONS) & cap.max_batch_fits.notna()].iterrows():
            if c.gpu in cfgx["gpus"]:
                errs.append(abs(plan_max_batch(cfgx, c.gpu, c.model, c.precision) - int(c.max_batch_fits)) / int(c.max_batch_fits))
        if errs:
            M["PlanCapErrMaxPct"] = fmt(100 * max(errs), 2)
    kbc = _read(an, "kernel_build_check.csv")
    if not kbc.empty:
        M["KernelBuildMaxDevPct"] = fmt(100 * (kbc.aot_over_jit - 1).abs().max(), 2)
        M["KernelBuildNCells"] = str(len(kbc))
    if not gva.empty:
        for (g, p_), v in gva.groupby(["gpu", "precision"]).ratio_gpu_over_anchor:
            M[macro_name("Gpu", g, p_, "Median")] = fmt(v.median(), 3)
            M[macro_name("Gpu", g, p_, "Min")] = fmt(v.min(), 3)
            M[macro_name("Gpu", g, p_, "Max")] = fmt(v.max(), 3)
            M[macro_name("Gpu", g, p_, "SavePctMedian")] = fmt(100 * (1 - v.median()), 2)
    if not split.empty:
        M["PrefillShareMaxPct"] = fmt(100 * split.prefill_share.max(), 3)
        M["PrefillShareBOneMaxPct"] = fmt(100 * split[split.batch == 1].prefill_share.max(), 2)
        pre = split.pivot_table(index=["gpu", "model", "batch"], columns="precision", values="prefill_j_per_request")
        # prefill energy per prompt relative to BF16 (< 1: the low-bit variant is cheaper), median per GPU
        for p_ in ["fp8", "int4"]:
            if p_ in pre and "bf16" in pre:
                r = (pre[p_] / pre["bf16"]).dropna().reset_index()
                for g, v in r.groupby("gpu")[0]:
                    M[macro_name("Prefill", p_, "Ratio", g)] = fmt(v.median(), 3)
    me = _read(an, "main_effects.csv")
    rep = (an / "report.md").read_text() if (an / "report.md").exists() else ""
    mm = re.search(r"main-effects log-linear fit \(R² = ([0-9.]+)\)", rep)
    if mm:
        M["MainEffectsRTwo"] = mm.group(1)
    if not fr.empty:
        for f_, g_ in fr.groupby("factor"):
            M[macro_name(f_, "AllMedian")] = fmt(g_.ratio_worst_over_best.median(), 3)
            M[macro_name(f_, "AllMin")] = fmt(g_.ratio_worst_over_best.min(), 3)
            M[macro_name(f_, "AllMax")] = fmt(g_.ratio_worst_over_best.max(), 3)

    if not boards.empty:
        cv = boards.groupby("gpu").mj_per_matmul.agg(lambda x: x.std() / x.mean() if len(x) > 1 else float("nan"))
        M["BoardCvMaxPct"] = fmt(100 * cv.max(), 2)
        rng = boards.groupby("gpu").mj_per_matmul.agg(lambda x: (x.max() / x.min() - 1) if len(x) > 1 else float("nan"))
        M["BoardRangeMaxPct"] = fmt(100 * rng.max(), 2)
        if ANCHOR_GPU in rng.index:
            M["BoardRangeAnchorPct"] = fmt(100 * rng[ANCHOR_GPU], 2)
        M["NBoards"] = str(boards.uuid.nunique())

    # counter-polling test (results/sensor/<gpu>/counter_poll__<job>.json)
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
            rows.append([esc(GPU_LABEL.get(gpu, gpu)), esc(str(drv).split(".")[0]), f"{ref:.0f}",
                         *[f"{100 * (g.loc[m, 'counter_w'] / ref - 1):+.1f}" if m in g.index else "--" for m, _ in modes]])
            if gpu == ANCHOR_GPU:
                for m, _ in modes:
                    if m in g.index:
                        err = 100 * (g.loc[m, "counter_w"] / ref - 1)
                        M[macro_name("CounterPoll", m.replace("counter_", ""))] = fmt(err, 2)
                        M[macro_name("CounterPollAbs", m.replace("counter_", ""))] = f"{abs(err):.1f}" if abs(err) < 2 else f"{abs(err):.0f}"
        table(PAPER / "tables" / "counterpoll.tex", ["GPU", "Driver", "Board W", *[f"{lab}" for _, lab in modes]], rows,
              "llr" + "r" * len(modes), "Energy-counter error (\\%) relative to board power while a matmul load holds the "
              "card at its power cap, by how often the counter is read during the 20\\,s window (mean of 2 repeats). "
              "``edges'': read only at the start and end. Driver: major version.", "tab:counterpoll", fit=True)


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
        models = sorted(dec.model.unique())
        d = dec[dec.precision.isin(GRID_PRECISIONS)]

        def fj(x):  # J/token with a fixed number of decimals
            return "--" if pd.isna(x) else (f"{x:.3f}" if x < 1 else f"{x:.2f}")

        rows = []
        for p_ in GRID_PRECISIONS:
            for b in GRID_BATCHES:
                r = [PREC_LABEL[p_] if b == GRID_BATCHES[0] else "", str(b)]
                for m in models:
                    for g in gpus:
                        c = d[(d.model == m) & (d.precision == p_) & (d.batch == b) & (d.gpu == g)]
                        r.append(fj(c.j_per_output_token_mean.iloc[0]) if len(c) else "--")
                rows.append(r)
            if p_ != GRID_PRECISIONS[-1]:
                rows.append([r"\addlinespace"])
        head1 = " & ".join(["", ""] + [rf"\multicolumn{{{len(gpus)}}}{{c}}{{{MODEL_LABEL.get(m, m)}}}" for m in models])
        cm = "".join(rf"\cmidrule(lr){{{3 + k * len(gpus)}-{2 + (k + 1) * len(gpus)}}}" for k in range(len(models)))
        header = ["Prec.", "Batch", *[esc(GPU_LABEL.get(g, g)) for _ in models for g in gpus]]
        body = [" & ".join(r) + r" \\" if r != [r"\addlinespace"] else r"\addlinespace" for r in rows]
        lines = [r"\begin{table*}[t]\centering\small",
                 r"\caption{GPU energy per output token (J), mean of valid repetitions, decode runs with 1{,}024-token "
                 r"prompts and outputs (includes prefill and idle power).}\label{tab:jpt}",
                 r"\fitto{\textwidth}{%", rf"\begin{{tabular}}{{lr{'r' * len(gpus) * len(models)}}}", r"\toprule",
                 head1 + r" \\", cm, " & ".join(header) + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
                 "}", r"\end{table*}"]
        (PAPER / "tables" / "j_per_token.tex").write_text("\n".join(lines) + "\n")
    if not sh.empty:
        s = sh.copy()
        s = s.sort_values("total_ratio", ascending=False).groupby("model").head(4)

        def target(t: str) -> str:  # "('l40s', 'int4', 64)" -> "L40S, INT4, 64"
            g, prec, b = ast.literal_eval(t) if isinstance(t, str) else t
            return esc(f"{GPU_LABEL.get(g, g)}, {prec.upper()}, {b}")

        rows = [[MODEL_LABEL.get(r.model, r.model).split("-")[0], target(r.target), f"{r.total_ratio:.1f}",
                 f"{r.gpu_factor:.2f}", f"{r.precision_factor:.2f}", f"{r.batch_factor:.1f}"] for r in s.itertuples()]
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
        pub_raw = _read(ROOT / "literature", "published_figures.csv")
        unverified = pub_raw.empty or (pub_raw.status != "verified").any()
        ver_note = "Published values are not yet human-verified." if unverified else "Published values verified against the source publications."
        table(PAPER / "tables" / "q2.tex", ["System", "Ref", "Boundary", "Published", GPU_LABEL[ANCHOR_GPU], "Our best (GPU)", "Ratio"],
              rows, "llllrrr", "Q2: published J/token next to our closest cell (same model where possible, closest "
              "precision and batch). Ratio = our best / published. Differences are listed in "
              f"\\texttt{{published\\_comparison.csv}}, not corrected. {ver_note}",
              "tab:q2", wide=True)

    if not q2.empty:
        plot_q2(q2, PAPER / "figures" / "q2_comparison.png")
        dq = q2[q2.our_gpu.notna()]
        for pid, g in dq.groupby("id"):
            k = macro_name("QTwo", pid)
            M[k + "Pub"] = fmt(g.published_j_per_token.iloc[0], 3)
            M[k + "OursMin"] = fmt(g.our_j_per_token.min(), 3)
            M[k + "OursMax"] = fmt(g.our_j_per_token.max(), 3)
            M[k + "RatioMin"] = fmt(g.ratio_ours_over_published.min(), 3)
            M[k + "RatioMax"] = fmt(g.ratio_ours_over_published.max(), 3)
        rated = dq[dq.boundary.astype(str).str.contains("rated") & (dq.ref.astype(str) == "[9]")]  # HPEC GPU rows
        if len(rated):  # best-GPU ratio (ours / published) over the rated-TDP rows
            best = rated.groupby("id").ratio_ours_over_published.min()
            M["QTwoRatedRatioMin"] = fmt(best.min(), 3)
            M["QTwoRatedRatioMax"] = fmt(best.max(), 3)
            M["QTwoRatedN"] = str(len(best))
            M["QTwoRatedAllAbove"] = "all" if (best > 1).all() else "not all"
        lr = dq.groupby("id").log10_ratio.apply(lambda x: x.abs().min())
        M["QTwoMaxOrders"] = fmt(lr.max(), 2)
        M["QTwoNRows"] = str(dq.id.nunique())

    # ---------------------------------------------------------------- figures
    for f in (an / "figures").glob("*.png"):
        shutil.copy(f, PAPER / "figures" / f.name)
    from . import paper_ext

    paper_ext.generate(an, PAPER, M, macro_name, fmt, esc, table, MODEL_LABEL)
    # An extension section, and every sentence elsewhere that cites it, is guarded by \Ready<Name>,
    # defined only when all the section's macros exist (optional \ifdefined...\fi blocks excepted).
    # HOLD keeps a section hidden even then: its experiment is incomplete or its text has not been
    # checked against the data (E13 was held from CP15 until its redesign was complete, CP17).
    # Power (results_power.tex) was written on the A100 snapshot; hold it until its text has been checked against the
    # Insomnia traces (A6000, L40S, L40), then remove it from HOLD.
    HOLD = {"Power"}
    for name, sec, prefixes in [("Context", "results_e7", ("Ctx",)), ("OutLen", "results_e8", ("OutLen",)),
                                ("Open", "results_e9", ("Open",)), ("Tp", "results_e10", ("Tp",)),
                                ("Moe", "results_e11", ("Moe", "DenseBatch")),
                                ("ModelSize", "results_e12", ("ModelSize",)),
                                ("Framework", "results_e13", ("Engine",)),
                                ("Power", "results_power", ("Pow",))]:
        p = PAPER / "sections" / f"{sec}.tex"
        if not p.exists():
            continue
        body = re.sub(r"\\ifdefined\\[A-Za-z]+.*?\\fi(?![A-Za-z])", "", p.read_text(), flags=re.S)
        need = {u for u in re.findall(r"\\([A-Za-z]+)", body) if u.startswith(prefixes)}
        if need and need <= set(M) and name not in HOLD:
            M["Ready" + name] = "1"
    (PAPER / "generated.tex").write_text(
        "% Generated by python -m jpt.paper from results/analysis; do not edit.\n"
        + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(f"wrote {PAPER / 'generated.tex'} ({len(M)} macros) and {len(list((PAPER / 'tables').glob('*.tex')))} tables")


if __name__ == "__main__":
    main()
