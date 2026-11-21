"""Paper numbers and tables for the extensions (results/analysis/ext/*.csv); called by jpt.paper.

Every block runs only when its CSV has data, so the paper builds while experiments are running.
"""
from __future__ import annotations

import json
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import GPU_LABEL
from .config import ROOT


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()


def generate(an: Path, paper: Path, M: dict, macro_name, fmt, esc, table, model_label: dict):
    ext = an / "ext"
    tdp, slo = _read(ext / "tdp_audit.csv"), _read(ext / "slo.csv")
    q2m = _read(ext / "q2_matched.csv")

    # ---------------------------------------------------------------- TDP audit (E3)
    if not tdp.empty:
        d = tdp[(tdp.exp == "grid") & (tdp.phase == "decode")]
        rows = []
        for gpu, g in sorted(d.groupby("gpu"), key=lambda x: (x[0] != "a6000", x[0])):
            lo, hi = g.power_over_tdp.min(), g.power_over_tdp.max()
            k = macro_name("Tdp", gpu)
            M[k + "FracMinPct"] = f"{100 * lo:.0f}"
            M[k + "FracMaxPct"] = f"{100 * hi:.0f}"
            M[k + "OverstateMax"] = fmt(1 / lo, 3)
            b1, b64 = g[g.batch == 1].power_over_tdp, g[g.batch == 64].power_over_tdp
            rows.append([esc(GPU_LABEL.get(gpu, gpu)), fmt(g.tdp_w.iloc[0], 3),
                         f"{100 * b1.min():.0f}--{100 * b1.max():.0f}", f"{100 * b64.min():.0f}--{100 * b64.max():.0f}",
                         f"{1 / lo:.2f}$\\times$"])
        table(paper / "tables" / "tdp.tex", ["GPU", "TDP (W)", "batch 1 (\\%)", "batch 64 (\\%)", "TDP / power, max"],
              rows, "lrrrr", "Mean board power during decode as a share of rated TDP (all precisions, both models). "
              "A J/token figure computed as TDP / throughput overstates the measured value by TDP / power.", "tab:tdp")
        M["TdpOverstateMaxAll"] = fmt(max(1 / g.power_over_tdp.min() for _, g in d.groupby("gpu")), 3)
    if not q2m.empty and "published_rescaled_to_measured_power" in q2m:
        r = q2m.dropna(subset=["published_rescaled_to_measured_power"])
        for row in r.itertuples():
            k = macro_name("QTwoRescaled", row.published_id)
            M[k] = fmt(row.published_rescaled_to_measured_power, 3)
            M[k + "Factor"] = fmt(row.published_rescaled_to_measured_power / row.published_j_per_token, 3)

    # ---------------------------------------------------------------- latency targets (E3 closed loop)
    if not slo.empty:
        c = slo[slo["mode"] == "closed"]
        unc = c.groupby(["gpu", "model", "precision"]).apply(lambda g: g.best_j.min() / g.vs_unconstrained.min()
                                                              if g.vs_unconstrained.notna().any() else float("nan"))
        rows = []
        for t in sorted(c.tpot_p90_target_ms.unique()):
            ct = c[c.tpot_p90_target_ms == t].set_index(["gpu", "model", "precision"])
            ratios, bf_cost, int_cost, none = [], [], [], 0
            for (gpu, model), _ in ct.groupby(level=[0, 1]):
                bf, i4 = ct.best_j.get((gpu, model, "bf16")), ct.best_j.get((gpu, model, "int4"))
                if pd.isna(bf):
                    none += 1
                if pd.notna(bf) and pd.notna(i4):
                    ratios.append(bf / i4)
                if pd.notna(bf):
                    bf_cost.append(ct.vs_unconstrained.get((gpu, model, "bf16")))
                if pd.notna(i4):
                    int_cost.append(ct.vs_unconstrained.get((gpu, model, "int4")))
            k = macro_name("Slo", t)
            s = pd.Series(ratios)
            if len(s):
                M[k + "PrecRatioMedian"], M[k + "PrecRatioMin"], M[k + "PrecRatioMax"] = (fmt(s.median(), 3), fmt(s.min(), 3),
                                                                                       fmt(s.max(), 3))
            if bf_cost:
                M[k + "BfCostMedian"], M[k + "BfCostMax"] = fmt(pd.Series(bf_cost).median(), 3), fmt(max(bf_cost), 3)
            if int_cost:
                M[k + "IntCostMax"] = fmt(max(int_cost), 3)
            M[k + "BfNone"] = str(none)
            M[k + "N"] = str(len(ct.groupby(level=[0, 1])))
        for (gpu, model), g in c.groupby(["gpu", "model"]):
            cells = []
            for t in (25, 50):
                for p in ("bf16", "int4"):
                    x = g[(g.tpot_p90_target_ms == t) & (g.precision == p)]
                    cells.append("--" if x.empty or pd.isna(x.best_j.iloc[0])
                                 else f"{fmt(x.best_j.iloc[0], 3)} ({x['at'].iloc[0].replace('batch ', 'b')})")
            rows.append([esc(GPU_LABEL.get(gpu, gpu)), model_label.get(model, model).split("-")[0], *cells,
                         fmt(unc.get((gpu, model, "bf16")), 3), fmt(unc.get((gpu, model, "int4")), 3)])
        table(paper / "tables" / "slo.tex",
              ["GPU", "Model", "BF16 @25", "INT4 @25", "BF16 @50", "INT4 @50", "BF16 any", "INT4 any"], rows,
              "llrrrrrr", "Lowest J/token whose p90 time per output token meets a 25\\,ms or 50\\,ms target, choosing the "
              "batch (closed loop, E3); in brackets the batch that achieves it; ``any'' = no target.", "tab:slo", wide=True)

    sweeps(ext, M, macro_name, fmt)
    scaleout(ext, M, macro_name, fmt)
    modelsize(ext, M, macro_name, fmt, table, paper)
    framework(ext, M, macro_name, fmt, table, paper)
    power(an, M, macro_name, fmt, table, paper)

    # ---------------------------------------------------------------- provenance of the extension runs
    prov = _read(ext / "provenance.csv")
    if not prov.empty and "analysed" in prov:
        ret = prov[~prov.analysed.astype(bool)]
        M["NEngineRetiredHf"] = str(int(ret[ret.precision_retired == "bf16"].n_runs.sum()))
        M["NEngineRetiredLlamacpp"] = str(int(ret[ret.precision_retired == "bf16-llamacpp"].n_runs.sum()))
        prov = prov[prov.analysed.astype(bool)]
    if not prov.empty:
        M["NExtRuns"] = f"{int(prov.n_runs.sum()):,}".replace(",", "{,}")
        nb = prov.binary_sha256.nunique()
        M["ExtBinariesPhrase"] = "one harness binary" if nb == 1 else f"{nb} harness binaries"
        M["ExtBinaries"] = ", ".join(rf"\texttt{{{b}}}" for b in sorted(prov.binary_sha256.dropna().unique()))
        dirty = prov[prov.git_dirty.fillna(False).astype(bool)]
        M["NExtDirtyRuns"] = str(int(dirty.n_runs.sum()))
        # `git status --porcelain` lines ("M src/jpt/extensions.py"), one per file
        files = sorted({ln.split()[-1] for x in dirty.dirty_files.dropna() for ln in str(x).splitlines() if ln.strip()})
        M["ExtDirtyFiles"] = ", ".join(rf"\texttt{{{esc(f)}}}" for f in files) or "none"

    # ---------------------------------------------------------------- figures
    (paper / "figures").mkdir(parents=True, exist_ok=True)
    for f in (ext / "figures").glob("*.png"):
        shutil.copy(f, paper / "figures" / f.name)


def _tok(n) -> str:
    """Token count as written in the text: 512, 1K, 64K."""
    n = int(n)
    return f"{n // 1024}K" if n >= 1024 else str(n)


def _ratio(t: pd.DataFrame, keys: list[str], col: str, num, den, value: str) -> pd.Series:
    """t[value] at col == num divided by t[value] at col == den, per `keys` (both present)."""
    a = t[t[col] == num].set_index(keys)[value]
    b = t[t[col] == den].set_index(keys)[value]
    return (a / b).dropna()


def _range(M: dict, k: str, s: pd.Series, fmt, digits=3):
    if len(s):
        M[k + "Min"], M[k + "Max"], M[k + "Median"] = fmt(s.min(), digits), fmt(s.max(), digits), fmt(s.median(), digits)
        M[k + "N"] = str(len(s))


def _load(x: float) -> str:
    """Offered load as a fraction when it is one (0.0625 -> 1/16, 0.75 -> 3/4), else decimal (0.9)."""
    f = Fraction(float(x)).limit_denominator(64)
    return f"{f.numerator}/{f.denominator}" if f.denominator in (2, 4, 8, 16, 32, 64) and abs(f - x) < 1e-9 else f"{x:g}"


def sweeps(ext: Path, M: dict, macro_name, fmt):
    """E7 context length, E8 output length, E9 open loop (only cells with all repetitions in)."""
    ctx, out, opn = _read(ext / "e7_context.csv"), _read(ext / "e8_output.csv"), _read(ext / "e9_openloop.csv")
    full = lambda t: t[t.n_reps >= 3] if not t.empty else t  # noqa: E731
    ctx, out, opn = full(ctx), full(out), full(opn)
    if not ctx.empty:
        g = ["gpu", "model", "precision"]
        b1 = ctx[ctx.batch == 1]
        # growth of J/output-token from 1K prompts to the longest prompt the model allows, batch 1
        longest = b1.groupby("model").input_len.max()
        for (gpu, model, prec), t in b1.groupby(g):
            L = longest[model]
            r = _ratio(t, g, "input_len", L, 1024, "j_per_output_token")
            if len(r):
                M[macro_name("Ctx", model.split("-")[0], prec, gpu, "GrowthBOne")] = fmt(r.iloc[0], 3)
            r = _ratio(t, g, "input_len", L, 1024, "prefill_j_per_prompt_token")
            if len(r):
                M[macro_name("Ctx", model.split("-")[0], prec, gpu, "PrefillGrowth")] = fmt(r.iloc[0], 3)
        for model, L in longest.items():
            M[macro_name("Ctx", model.split("-")[0], "MaxPrompt")] = _tok(L)
            for prec in ("bf16", "int4"):
                _range(M, macro_name("Ctx", model.split("-")[0], prec, "GrowthBOne"),
                       _ratio(b1[(b1.model == model) & (b1.precision == prec)], g, "input_len", L, 1024, "j_per_output_token"), fmt)
            # precision gain (BF16 / INT4) at 1K and at the longest prompt, batch 1
            for Lx, tag in ((1024, "OneK"), (L, "MaxK")):
                x = b1[(b1.model == model) & (b1.input_len == Lx)].pivot_table(index="gpu", columns="precision",
                                                                               values="j_per_output_token")
                if {"bf16", "int4"} <= set(x.columns):
                    _range(M, macro_name("Ctx", model.split("-")[0], "PrecGain", tag), (x.bf16 / x.int4).dropna(), fmt)
        # batch 64 with short prompts vs 1K; batch 16 with 8K prompts vs 1K (Granite)
        _range(M, "CtxShortPromptBSixFour", _ratio(ctx[ctx.batch == 64], g, "input_len", 128, 1024, "j_per_output_token"), fmt)
        _range(M, "CtxEightKBOneSix", _ratio(ctx[ctx.batch == 16], g, "input_len", 8192, 1024, "j_per_output_token"), fmt)
        # how much batching helps at 1K vs at 8K prompts (J at batch 1 / J at batch 16)
        for Lx, tag in ((1024, "OneK"), (8192, "EightK")):
            x = ctx[ctx.input_len == Lx].pivot_table(index=g, columns="batch", values="j_per_output_token")
            if {1, 16} <= set(x.columns):
                _range(M, macro_name("CtxBatchGain", tag), (x[1] / x[16]).dropna(), fmt)
        # longest prompt that still fits at each batch
        for (prec, b), t in ctx.groupby(["precision", "batch"]):
            if b > 1:
                M[macro_name("Ctx", prec, "MaxPromptB", b)] = _tok(t.input_len.max())
        # prefill J per prompt token: cheapest length and the cost at 64K relative to it (Granite BF16, batch 1)
        pf = b1[(b1.model == "granite-3.3-8b") & (b1.precision == "bf16")].dropna(subset=["prefill_j_per_prompt_token"])
        for gpu, t in pf.groupby("gpu"):
            lo = t.loc[t.prefill_j_per_prompt_token.idxmin()]
            hi = t[t.input_len == t.input_len.max()].prefill_j_per_prompt_token
            M[macro_name("CtxPrefillMinLen", gpu)] = _tok(lo.input_len)
            if len(hi):
                M[macro_name("CtxPrefillMaxOverMin", gpu)] = fmt(hi.iloc[0] / lo.prefill_j_per_prompt_token, 3)
        # WaferLLM-matched cell: Llama-3-8B BF16, batch 1, 4K prompt
        w = b1[(b1.model == "llama-3-8b") & (b1.precision == "bf16") & (b1.input_len == 4096)]
        pub = pd.read_csv(ROOT / "literature" / "published_figures.csv").set_index("id").j_per_token
        for r in w.itertuples():
            M[macro_name("WaferMatched", r.gpu, "J")] = fmt(r.j_per_output_token, 3)
            M[macro_name("WaferMatched", r.gpu, "DecodeOnlyJ")] = fmt(r.decode_only_j_per_output_token, 3)
            one_k = b1[(b1.model == "llama-3-8b") & (b1.precision == "bf16") & (b1.input_len == 1024) & (b1.gpu == r.gpu)]
            if len(one_k):
                M[macro_name("WaferMatched", r.gpu, "VsOneK")] = fmt(r.decode_only_j_per_output_token
                                                                      / one_k.decode_only_j_per_output_token.iloc[0], 3)
            if pd.notna(pub.get("wafer11_wse2_decode")):
                M[macro_name("WaferMatched", r.gpu, "OverWse")] = fmt(r.decode_only_j_per_output_token
                                                                       / pub["wafer11_wse2_decode"], 3)
    if not out.empty:
        g = ["gpu", "model", "precision"]
        b1 = out[out.batch == 1]
        dev = b1.groupby(g).j_per_output_token.apply(lambda s: (s / s.median() - 1).abs().max())
        if len(dev):
            M["OutLenBOneMaxDevPct"] = fmt(100 * dev.max(), 2)
        _range(M, "OutLenShortBSixFour", _ratio(out[out.batch == 64], g, "output_len", 128, 1024, "j_per_output_token"), fmt)
        _range(M, "OutLenLongBOneSix", _ratio(out[out.batch == 16], g, "output_len", 4096, 1024, "j_per_output_token"), fmt)
        _range(M, "OutLenShortBOneSix", _ratio(out[out.batch == 16], g, "output_len", 128, 1024, "j_per_output_token"), fmt)
    if not opn.empty:
        g = ["gpu", "model", "precision"]
        dev = 100 * (opn.open_over_closed - 1)
        # signed whole percent with a math minus; a value that rounds to zero prints as 0, not -0
        signed = lambda x, d: "0" if round(x) == 0 else f"{round(x):+d}".replace("-", "$-$")  # noqa: E731
        _range(M, "OpenVsClosedPct", dev.dropna(), signed)
        lo_load, hi_load = opn.load.min(), opn.load.max()
        M["OpenLowLoad"], M["OpenHighLoad"] = _load(lo_load), _load(hi_load)
        _range(M, "OpenVsClosedLowPct", dev[opn.load == lo_load].dropna(), signed)
        _range(M, "OpenVsClosedHighPct", dev[opn.load == hi_load].dropna(), signed)
        _range(M, "OpenLowLoadPenalty", _ratio(opn, g, "load", lo_load, hi_load, "j_per_output_token"), fmt)
        _range(M, "OpenLowLoadConc", opn[opn.load == lo_load].effective_concurrency, lambda x, d: fmt(x, 2))
        for gpu, t in opn[opn.load == lo_load].groupby("gpu"):
            M[macro_name("OpenLowLoadPower", gpu, "Min")] = fmt(t.mean_power_w.min(), 3)
            M[macro_name("OpenLowLoadPower", gpu, "Max")] = fmt(t.mean_power_w.max(), 3)
            M[macro_name("OpenLowLoadConc", gpu, "Max")] = fmt(t.effective_concurrency.max(), 2)
        # TTFT stays flat below the highest load and jumps at it (queueing behind the 64-sequence cap)
        below = opn[opn.load < hi_load]
        if len(below):
            M["OpenTtftNinetyBelowHighMaxS"] = fmt(below.ttft_p90_s.max(), 2)
            M["OpenBelowHighLoad"] = _load(below.load.max())
            _range(M, "OpenTtftRise", _ratio(opn, g, "load", hi_load, below.load.max(), "ttft_p90_s"), fmt, 2)
        _range(M, "OpenTtftNinetyHighS", opn[opn.load == hi_load].ttft_p90_s, lambda x, d: fmt(x, 2))
        if "waiting_mean" in opn:
            # vLLM's queue (requests waiting for one of the 64 sequence slots), mean over the window
            M["OpenWaitBelowHighMax"] = fmt(below.waiting_mean.max(), 2) if len(below) else "--"
            _range(M, "OpenWaitHigh", opn[opn.load == hi_load].waiting_mean, lambda x, d: fmt(x, 2))
        # open-loop latency target: lowest J/token over loads with p90 TPOT <= 25 ms, BF16 vs INT4
        meets = opn[opn.tpot_p90_ms <= 25]
        ok = meets.groupby(g).j_per_output_token.min().unstack("precision")
        if {"bf16", "int4"} <= set(ok.columns):
            _range(M, "OpenSloTwoFivePrecRatio", (ok.bf16 / ok.int4).dropna(), fmt)
        pairs = opn.groupby(["gpu", "model"]).precision.agg(set)
        both = pairs[pairs.apply(lambda s: {"bf16", "int4"} <= s)].index
        if len(both):
            met = set(map(tuple, meets[["gpu", "model", "precision"]].drop_duplicates().values))
            M["OpenSloTwoFiveN"] = str(len(both))
            M["OpenSloTwoFiveBfNone"] = str(sum((gp, m, "bf16") not in met for gp, m in both))
            hi_int = meets[meets.precision == "int4"].groupby(["gpu", "model"]).load.max()
            _range(M, "OpenSloTwoFiveIntMaxLoad", hi_int, lambda x, d: _load(x))


def moe_params_read(cfg: dict, batch: int) -> tuple[float, float]:
    """Expected share of experts a decode step touches and parameters it reads (billions) if each of
    `batch` tokens picks k of E experts per layer uniformly at random (a model, not a measurement)."""
    E, k, L, h = cfg["num_experts"], cfg["num_experts_per_tok"], cfg["num_hidden_layers"], cfg["hidden_size"]
    qd, kvd = cfg["num_attention_heads"] * cfg["head_dim"], cfg["num_key_value_heads"] * cfg["head_dim"]
    experts = L * E * 3 * h * cfg["moe_intermediate_size"]
    other = L * (h * qd + 2 * h * kvd + qd * h + h * E) + cfg["vocab_size"] * h * (1 if cfg.get("tie_word_embeddings") else 2)
    share = 1 - (1 - k / E) ** batch
    return share, (other + share * experts) / 1e9


def scaleout(ext: Path, M: dict, macro_name, fmt):
    """E10 tensor parallelism and E11 MoE (cells with all repetitions only)."""
    s = _read(ext / "summary.csv")
    tp, moe = _read(ext / "e10_tp.csv"), _read(ext / "e11_moe.csv")
    reps = s[s.phase == "decode"].groupby(["exp", "gpu", "model", "precision", "batch"]).n_reps.max() if not s.empty else None
    if not tp.empty and reps is not None:
        tp = tp[[reps.get(("e10", r.gpu, r.model, r.precision, r.batch), 0) >= 3 for r in tp.itertuples()]]
        tp = tp.dropna(subset=["tp2_over_tp1"])
        dense = tp[tp.model != "qwen3-30b-a3b"]
        for b in (1, 64):
            _range(M, macro_name("TpOverOne", "B", b), dense[dense.batch == b].tp2_over_tp1, fmt)
        _range(M, "TpOverOneAll", dense.tp2_over_tp1, fmt)
    cfg_path = ROOT / "models" / "qwen3-30b-a3b" / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        for b in (1, 4, 16, 28, 64):
            share, params = moe_params_read(cfg, b)
            M[macro_name("MoeExpertPct", "B", b)] = f"{100 * share:.0f}"
            M[macro_name("MoeParamsRead", "B", b)] = f"{params:.1f}"
    if not moe.empty and reps is not None:
        exp_of = lambda g: "e10" if "x" in g else "e11"  # noqa: E731
        moe = moe[[reps.get((exp_of(r.gpu), r.gpu, "qwen3-30b-a3b", r.precision, r.batch), 0) >= 3 for r in moe.itertuples()]]
        one = moe[~moe.gpu.str.contains("x")].dropna(subset=["moe_over_dense"])
        for b in (1, 4, 16, 28, 64):
            _range(M, macro_name("MoeOverDense", "B", b), one[one.batch == b].moe_over_dense, fmt)
        # smallest batch at which the MoE costs more per token than the dense model (same GPU, precision)
        cross = one[one.moe_over_dense > 1].groupby(["gpu", "precision"]).batch.min()
        if len(cross):
            _range(M, "MoeCrossBatch", cross.astype(float), lambda x, d: f"{x:.0f}")
            M["MoeCrossN"], M["MoeCellsN"] = str(len(cross)), str(one.groupby(["gpu", "precision"]).ngroups)
            bs = [str(int(b)) for b in sorted(cross.unique())]
            when = bs[0] if len(bs) == 1 else ", ".join(bs[:-1]) + " or~" + bs[-1]
            ncell = one.groupby(["gpu", "precision"]).ngroups
            M["MoeCrossPhrase"] = (f"from batch~{when} on" + ("" if len(bs) == 1 else " (depending on GPU and precision)")
                                   + ("" if len(cross) == ncell else f" in {len(cross)} of {ncell} GPU--precision cells"))
        bg = one.pivot_table(index=["gpu", "precision"], columns="batch", values="j_moe")
        dg = one.pivot_table(index=["gpu", "precision"], columns="batch", values="j_dense_llama")
        # batch 64 does not always fit the MoE KV cache (FP8: capacity point instead), so the
        # like-for-like batch gain is 1 -> 28; the MoE's own gain goes to its largest batch
        if {1, 28} <= set(bg.columns) and {1, 28} <= set(dg.columns):
            _range(M, "MoeBatchGainTwentyEight", (bg[1] / bg[28]).dropna(), fmt)
            _range(M, "DenseBatchGainTwentyEight", (dg[1] / dg[28]).dropna(), fmt)
        if 1 in bg.columns:
            top = bg.apply(lambda r: r.dropna().index.max(), axis=1)
            _range(M, "MoeBatchGainMax", pd.Series([bg.at[i, 1] / bg.at[i, b] for i, b in top.items()]).dropna(), fmt)
            _range(M, "MoeMaxBatch", top.astype(float), lambda x, d: f"{x:.0f}")


def modelsize(ext: Path, M: dict, macro_name, fmt, table, paper: Path):
    """E12 model size (Qwen2.5 0.5B/1.5B/3B + the 8B grid models), per GPU. The MoE is shown, never fitted."""
    ms = _read(ext / "e12_modelsize.csv")
    if ms.empty:
        return
    import numpy as np
    label = {"qwen2.5-0.5b": "Qwen2.5-0.5B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "qwen2.5-3b": "Qwen2.5-3B",
             "llama-3-8b": "Llama-3-8B", "granite-3.3-8b": "Granite-3.3-8B", "qwen3-30b-a3b": "Qwen3-30B-A3B (MoE)"}
    gpu_label = {"a6000": "RTX A6000", "l40s": "L40S", "l40": "L40"}
    ms["dense"] = ms["dense"].astype(str).str.lower().isin(["true", "1"])
    gpus = [g for g in ("a6000", "l40s", "l40") if g in set(ms.gpu)] + sorted(set(ms.gpu) - {"a6000", "l40s", "l40"})
    dense = ms[ms.dense]
    M["ModelSizeMinParams"] = fmt(dense.params_active_b.min(), 2)
    M["ModelSizeMaxParams"] = fmt(dense.params_active_b.max(), 3)
    M["ModelSizeGpus"] = " and ".join(gpu_label.get(g, g) for g in gpus)

    def cell(d, model, prec, batch, col="j_per_output_token"):
        v = d[(d.model == model) & (d.precision == prec) & (d.batch == batch)][col]
        return float(v.iloc[0]) if len(v) else np.nan

    rows = []
    for g in gpus:
        G = macro_name("ModelSize", g)
        dg = ms[ms.gpu == g]
        dd = dg[dg.dense]
        models = sorted(dg.model.unique(), key=lambda m: (not dg[dg.model == m].dense.iloc[0],
                                                           dg[dg.model == m].params_active_b.iloc[0]))
        bgains = []
        for m in models:
            T = G + macro_name(m)
            for b in (1, 64):
                v = cell(dg, m, "int4", b, "int4_gain") if m in set(dd.model) else np.nan
                if pd.notna(v):
                    M[T + f"IntGainB{'One' if b == 1 else 'SixFour'}"] = fmt(v, 3)
            bg = cell(dd, m, "bf16", 64, "batch_gain")
            if pd.notna(bg):
                M[T + "BatchGain"] = fmt(bg, 3)
                bgains.append(bg)
            j = {(p, b): cell(dg, m, p, b) for p in ("bf16", "int4") for b in (1, 64)}
            act, tot = dg[dg.model == m].params_active_b.iloc[0], dg[dg.model == m].params_total_b.iloc[0]
            par = f"{act:.2f}B" if abs(act - tot) < 1e-6 else f"{act:.1f}B / {tot:.1f}B"
            g1, g64 = cell(dg, m, "int4", 1, "int4_gain"), cell(dg, m, "int4", 64, "int4_gain")
            rows.append([gpu_label.get(g, g), label.get(m, m), par] + [fmt(j[k], 3) for k in
                        [("bf16", 1), ("bf16", 64), ("int4", 1), ("int4", 64)]]
                        + [f"{fmt(x, 3)}$\\times$" if pd.notna(x) else "--" for x in (g1, g64, bg)])
        if bgains:
            M[G + "BatchGainMin"], M[G + "BatchGainMax"] = fmt(min(bgains), 3), fmt(max(bgains), 3)
        # the two 8B models as one range (one value when they agree to the printed digits)
        big = dd[dd.params_active_b >= 8.0]
        for b in (1, 64):
            v = big[(big.precision == "int4") & (big.batch == b)].int4_gain.dropna()
            if len(v) == 2:
                lo, hi = fmt(v.min(), 3), fmt(v.max(), 3)
                M[G + f"EightBIntGainB{'One' if b == 1 else 'SixFour'}"] = lo if lo == hi else f"{lo}--{hi}"
        # MoE (INT4) vs the dense model of about the same active size (Qwen2.5-3B, 3.09B vs 3.3B active)
        for b in (1, 64):
            moe_j, d3_j = cell(dg, "qwen3-30b-a3b", "int4", b), cell(dd, "qwen2.5-3b", "int4", b)
            if pd.notna(moe_j) and pd.notna(d3_j):
                M[G + f"MoeOverThreeBIntB{'One' if b == 1 else 'SixFour'}"] = fmt(moe_j / d3_j, 3)
        # power law J ~ P^alpha over the dense models (BF16), per GPU and batch
        for b in (1, 64):
            db = dd[(dd.batch == b) & (dd.precision == "bf16")].dropna(subset=["params_active_b", "j_per_output_token"])
            if db.model.nunique() >= 4:
                alpha = np.polyfit(np.log(db.params_active_b), np.log(db.j_per_output_token), 1)[0]
                M[G + f"ScalingExpB{'One' if b == 1 else 'SixFour'}"] = fmt(alpha, 2)

    excl = _read(ext / "exclusions.csv")
    e = excl[excl.exp == "e12"] if not excl.empty and "exp" in excl else pd.DataFrame()
    M["ModelSizeNExcluded"] = str(len(e))
    if len(e):
        M["ModelSizeMaxTraceGap"] = fmt(100 * e.trace_vs_counter.abs().max(), 2)
        cells = sorted({(label.get(r.model, r.model), r.precision.upper(), r.phase, int(r.batch), gpu_label.get(r.gpu, r.gpu))
                        for r in e.itertuples()})
        M["ModelSizeExcludedCells"] = "; ".join(f"{m} {p} {ph}, batch {b}, {g}" for m, p, ph, b, g in cells)

    table(paper / "tables" / "modelsize.tex",
          ["GPU", "Model", "Params", "BF16 b1", "BF16 b64", "INT4 b1", "INT4 b64", "INT4 gain b1", "INT4 gain b64",
           "BF16 b1/b64"],
          rows, "llrrrrrrrr",
          "Energy per output token (\\Jt{}, decode, mean of the valid repetitions) by model size. Qwen2.5 from E12, "
          "the 8B models from the main grid, the MoE (active / total parameters; INT4 only, its BF16 needs two GPUs) "
          "from E11. INT4 gain = BF16 \\Jt{} / INT4 \\Jt{}; last column = batch-1 / batch-64 \\Jt{} in BF16.",
          "tab:modelsize", wide=True)


ENGINE_TEX = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp"}
ENGINE_MACRO = {"vllm": "Vllm", "sglang": "Sglang", "llamacpp": "Llamacpp"}


def framework(ext: Path, M: dict, macro_name, fmt, table, paper: Path):
    """E13 serving engines (vLLM, SGLang, llama.cpp; BF16, same weights). Macros only from complete cells:
    an engine's (gpu, model) contributes when its decode batch-1 and batch-64 cells and the matching vLLM cells
    exist with 3 valid repetitions each."""
    from .extensions import MODEL_LABEL
    fmt0 = fmt

    def fmt(x, digits=3):   # three significant figures with trailing zeros (15.0, 0.0200) in this section
        if digits == 3 and isinstance(x, (float, np.floating)) and np.isfinite(x) and (10 <= abs(x) < 100 or 0 < abs(x) < 0.1):
            return f"{x:#.3g}"
        return fmt0(x, digits)

    def rng(name, v):        # \<name>Min, \<name>Max over the finite values
        v = [x for x in v if np.isfinite(x)]
        if v:
            M[f"{name}Min"], M[f"{name}Max"] = fmt(min(v), 3), fmt(max(v), 3)

    en = _read(ext / "e13_engines.csv")
    if en.empty:
        return
    dec = en[en.phase == "decode"]
    pre = en[en.phase == "prefill"]
    cell = lambda d, g, m, e, b: d[(d.gpu == g) & (d.model == m) & (d.engine == e) & (d.batch == b)]
    keep = []   # (gpu, model, engine) with b1 and b64 for the engine and for vLLM
    for (g, m, e), _ in dec.groupby(["gpu", "model", "engine"]):
        if e in ENGINE_TEX and all(len(c := cell(dec, g, m, x, b)) and c.n_reps.iloc[0] >= 3
                                   for x in {e, "vllm"} for b in (1, 64)):
            keep.append((g, m, e))
    if not keep:
        return
    rows = []
    for g, m, e in sorted(keep, key=lambda t: (list(GPU_LABEL).index(t[0]) if t[0] in GPU_LABEL else 9, t[1],
                                               list(ENGINE_TEX).index(t[2]))):
        G, Mm, E = macro_name("Engine", g), macro_name("", m), ENGINE_MACRO[e]
        b1, b64 = cell(dec, g, m, e, 1).iloc[0], cell(dec, g, m, e, 64).iloc[0]
        M[f"{G}{Mm}{E}BatchGain"] = fmt(b64.batch_gain, 3)
        M[f"{G}{Mm}{E}PowerBOne"], M[f"{G}{Mm}{E}PowerBSixFour"] = fmt(b1.mean_power_w, 3), fmt(b64.mean_power_w, 3)
        M[f"{G}{Mm}{E}TokPerSBSixFour"] = fmt(b64.output_tok_per_s, 3)
        if e != "vllm":
            M[f"{G}{Mm}{E}OverVllmBOne"] = fmt(b1.over_vllm, 3)
            M[f"{G}{Mm}{E}OverVllmBSixFour"] = fmt(b64.over_vllm, 3)
        p64 = cell(pre, g, m, e, 64)
        rows.append([GPU_LABEL.get(g, g), MODEL_LABEL.get(m, m), ENGINE_TEX[e], fmt(b1.j, 3), fmt(b64.j, 3),
                     f"{fmt(b64.batch_gain, 3)}$\\times$",
                     "--" if e == "vllm" else f"{fmt(b1.over_vllm, 3)}$\\times$",
                     "--" if e == "vllm" else f"{fmt(b64.over_vllm, 3)}$\\times$",
                     fmt(1e3 * p64.j.iloc[0], 3) if len(p64) else "--",
                     "--" if e == "vllm" or not len(p64) else f"{fmt(p64.over_vllm.iloc[0], 3)}$\\times$"])
    k = pd.DataFrame(keep, columns=["gpu", "model", "engine"])
    sel = dec.merge(k, on=["gpu", "model", "engine"])
    for e in ENGINE_TEX:
        s_e = sel[sel.engine == e]
        if s_e.empty:
            continue
        bg = s_e[s_e.batch == 64].batch_gain
        M[f"Engine{ENGINE_MACRO[e]}BatchGainMin"], M[f"Engine{ENGINE_MACRO[e]}BatchGainMax"] = fmt(bg.min(), 3), fmt(bg.max(), 3)
        if e != "vllm":
            for b, B in [(1, "BOne"), (64, "BSixFour")]:
                r = s_e[s_e.batch == b].over_vllm
                M[f"Engine{ENGINE_MACRO[e]}OverVllm{B}Min"], M[f"Engine{ENGINE_MACRO[e]}OverVllm{B}Max"] = fmt(r.min(), 3), fmt(r.max(), 3)
            r = s_e.over_vllm
            M[f"Engine{ENGINE_MACRO[e]}OverVllmMin"], M[f"Engine{ENGINE_MACRO[e]}OverVllmMax"] = fmt(r.min(), 3), fmt(r.max(), 3)
            pr = pre.merge(k, on=["gpu", "model", "engine"])
            pr = pr[(pr.engine == e) & pr.over_vllm.notna()]
            for sub, tag in [(pr, ""), (pr[pr.batch == 1], "BOne"), (pr[pr.batch >= 4], "FromFour")]:
                if not sub.empty:
                    M[f"EnginePrefill{ENGINE_MACRO[e]}OverVllm{tag}Min"] = fmt(sub.over_vllm.min(), 3)
                    M[f"EnginePrefill{ENGINE_MACRO[e]}OverVllm{tag}Max"] = fmt(sub.over_vllm.max(), 3)
    M["EngineGpus"] = " and ".join(GPU_LABEL.get(g, g) for g in GPU_LABEL if g in set(k.gpu))
    # llama.cpp, decode: the two Qwen2.5 models ("Small") and Llama-3-8B ("Eightb") separately, against vLLM.
    lc, vl = sel[sel.engine == "llamacpp"], sel[sel.engine == "vllm"]
    small = lambda d: d[d.model.str.startswith("qwen2.5")]
    eightb = lambda d: d[d.model == "llama-3-8b"]
    if not lc.empty:
        for tag, f in [("Small", small), ("Eightb", eightb)]:
            l1, l64, v64 = f(lc[lc.batch == 1]), f(lc[lc.batch == 64]), f(vl[vl.batch == 64])
            rng(f"EngineLlamacpp{tag}BatchGain", l64.batch_gain)
            rng(f"EngineLlamacpp{tag}OverVllmBOne", l1.over_vllm)
            rng(f"EngineLlamacpp{tag}OverVllmBSixFour", l64.over_vllm)
            rng(f"EngineLlamacpp{tag}PowerBSixFour", l64.mean_power_w)
            rng(f"EngineLlamacpp{tag}TokPerSBSixFour", l64.output_tok_per_s)
            if "idle_power_w" in l64:
                rng(f"EngineLlamacpp{tag}IdlePowerBSixFour", l64.idle_power_w)
            rng(f"EngineVllm{tag}BatchGain", v64.batch_gain)
            rng(f"EngineVllm{tag}PowerBSixFour", v64.mean_power_w)
            rng(f"EngineVllm{tag}TokPerSBSixFour", v64.output_tok_per_s)
        # Llama-3-8B at decode batch 16 and 28: J ratio, throughput ratio, llama.cpp power, median TPOT of both engines
        mid = eightb(lc[lc.batch.isin([16, 28])]).merge(
            eightb(vl[vl.batch.isin([16, 28])])[["gpu", "model", "batch", "output_tok_per_s", "tpot_p50_s", "mean_power_w"]],
            on=["gpu", "model", "batch"], suffixes=("", "_v"))
        rng("EngineLlamacppEightbMidPowerRatio", mid.mean_power_w / mid.mean_power_w_v)
        rng("EngineLlamacppEightbMidOverVllm", mid.over_vllm)
        rng("EngineLlamacppEightbMidTokRatio", mid.output_tok_per_s / mid.output_tok_per_s_v)
        rng("EngineLlamacppEightbMidPower", mid.mean_power_w)
        rng("EngineLlamacppEightbMidTpotMs", 1e3 * mid.tpot_p50_s)
        rng("EngineVllmEightbMidTpotMs", 1e3 * mid.tpot_p50_s_v)
        rng("EngineEightbBatchGain", eightb(sel[sel.batch == 64]).batch_gain)   # all three engines
        # prefill: llama.cpp's board power / vLLM's in the same cell (all batches)
        kl = k[k.engine == "llamacpp"][["gpu", "model"]]
        pp = pre[pre.engine == "llamacpp"].merge(kl, on=["gpu", "model"]).merge(
            pre[pre.engine == "vllm"][["gpu", "model", "batch", "mean_power_w"]], on=["gpu", "model", "batch"], suffixes=("", "_v"))
        rng("EnginePrefillLlamacppPowerRatio", pp.mean_power_w / pp.mean_power_w_v)
    table(paper / "tables" / "engines.tex",
          ["GPU", "Model", "Engine", "b1 \\Jt{}", "b64 \\Jt{}", "b1/b64", "/vLLM b1", "/vLLM b64",
           "prefill b64 mJ/tok", "prefill /vLLM"],
          rows, "lllrrrrrrr",
          "Serving engines (E13), BF16, same weights and workload. Decode \\Jt{} at batch 1 and 64 (mean of the valid "
          "repetitions), batch gain (b1/b64), and the ratio to vLLM in the same cell; last two columns: prefill-only "
          "energy per prompt token at batch 64 and its ratio to vLLM. vLLM cells: E12 (Qwen2.5) and the main grid (Llama-3-8B).",
          "tab:engines", wide=True)
    # SGLang below batch 64 (its default decode CUDA graphs reach batch 32 on these cards), and the ablation
    # with graphs to 64 (engine "sglang-cg64", decode batch 64 only).
    sg = sel[(sel.engine == "sglang") & (sel.batch <= 28)].over_vllm
    if not sg.empty:
        M["EngineSglangUpToTwentyEightOverVllmMin"] = fmt(sg.min(), 3)
        M["EngineSglangUpToTwentyEightOverVllmMax"] = fmt(sg.max(), 3)
    cg = dec[(dec.engine == "sglang-cg64") & (dec.batch == 64) & (dec.n_reps >= 3)]
    rat, gain = [], []
    for r in cg.itertuples():
        G, Mm = macro_name("Engine", r.gpu), macro_name("", r.model)
        d0 = cell(dec, r.gpu, r.model, "sglang", 64)
        v0 = cell(dec, r.gpu, r.model, "vllm", 64)
        if not len(d0) or not len(v0):
            continue
        d0, v0 = d0.iloc[0], v0.iloc[0]
        M[f"{G}{Mm}SglangGraphsOverVllm"] = fmt(r.over_vllm, 3)
        M[f"{G}{Mm}SglangGraphsGain"] = fmt(d0.j / r.j, 3)          # default / graphs-to-64
        for tag, row in [("Sglang", d0), ("SglangGraphs", r), ("Vllm", v0)]:
            M[f"{G}{Mm}{tag}PowerBSixFour"] = fmt(row.mean_power_w, 3)
            M[f"{G}{Mm}{tag}TokPerSBSixFour"] = fmt(row.output_tok_per_s, 3)
        rat.append(r.over_vllm)
        gain.append(d0.j / r.j)
    if rat:
        M["EngineSglangGraphsOverVllmMin"], M["EngineSglangGraphsOverVllmMax"] = fmt(min(rat), 3), fmt(max(rat), 3)
        M["EngineSglangGraphsGainMin"], M["EngineSglangGraphsGainMax"] = fmt(min(gain), 3), fmt(max(gain), 3)
        M["EngineSglangGraphsGpus"] = " and ".join(GPU_LABEL.get(g, g) for g in GPU_LABEL if g in set(cg.gpu))
    # llama.cpp with sampling on the GPU (engine "llamacpp-gpusampling", decode batches 1, 16, 64): per cell and batch,
    # the gain over CPU sampling (default / GPU-sampling J), the ratio to vLLM, power and tok/s; batch gain 1 -> 64.
    gs = dec[(dec.engine == "llamacpp-gpusampling") & (dec.n_reps >= 3)]
    acc = {}
    for r in gs.itertuples():
        G, Mm, B = macro_name("Engine", r.gpu), macro_name("", r.model), {1: "BOne", 16: "BOneSix", 64: "BSixFour"}.get(r.batch)
        d0 = cell(dec, r.gpu, r.model, "llamacpp", r.batch)
        if B is None or not len(d0) or d0.n_reps.iloc[0] < 3:
            continue
        d0 = d0.iloc[0]
        M[f"{G}{Mm}LlamacppGpuSamplingGain{B}"] = fmt(d0.j / r.j, 3)
        M[f"{G}{Mm}LlamacppGpuSamplingOverVllm{B}"] = fmt(r.over_vllm, 3)
        M[f"{G}{Mm}LlamacppGpuSamplingPower{B}"] = fmt(r.mean_power_w, 3)
        M[f"{G}{Mm}LlamacppGpuSamplingTokPerS{B}"] = fmt(r.output_tok_per_s, 3)
        acc.setdefault(("Gain", B), []).append(d0.j / r.j)
        acc.setdefault(("OverVllm", B), []).append(r.over_vllm)
        sz = "Small" if r.model.startswith("qwen2.5") else "Eightb" if r.model == "llama-3-8b" else None
        if sz:   # the two Qwen2.5 models and Llama-3-8B separately
            acc.setdefault((f"{sz}Gain", B), []).append(d0.j / r.j)
            acc.setdefault((f"{sz}OverVllm", B), []).append(r.over_vllm)
        if r.batch == 64 and np.isfinite(r.batch_gain):
            M[f"{G}{Mm}LlamacppGpuSamplingBatchGain"] = fmt(r.batch_gain, 3)
            acc.setdefault(("BatchGain", ""), []).append(r.batch_gain)
    for (what, B), v in acc.items():
        M[f"EngineLlamacppGpuSampling{what}{B}Min"], M[f"EngineLlamacppGpuSampling{what}{B}Max"] = fmt(min(v), 3), fmt(max(v), 3)
    if acc:
        M["EngineLlamacppGpuSamplingCells"] = str(len(acc.get(("Gain", "BSixFour"), [])))


# ---------------------------------------------------------------- power dynamics (results/analysis/power)

def _pct(x) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.0f}"


def power(an: Path, M: dict, macro_name, fmt, table, paper: Path):
    """Idle <-> load steps, ramp times and 1 s swings from the traces (jpt.power_dynamics); \\Pow* macros,
    tables/power.tex and the two figures. Insomnia GPUs only (the A100 branch is not in the analysis yet)."""
    pw = an / "power"
    st, sw, pc = _read(pw / "power_steps.csv"), _read(pw / "power_swing.csv"), _read(pw / "power_cells.csv")
    sensor = _read(an / "sensor.csv")
    if st.empty or sw.empty or pc.empty:
        return
    gpus = sorted(st.gpu, key=lambda g: (g != "a6000", g))
    M["PowNGpus"] = str(len(gpus))
    runs = _read(pw / "power_runs.csv")
    M["PowNRuns"] = f"{len(runs):,}".replace(",", "{,}")
    M["PowStepOnMinPct"], M["PowStepOnMaxPct"] = _pct(st.step_on_frac_min.min()), _pct(st.step_on_frac_max.max())
    M["PowRiseMax"] = fmt(st.rise_s_max.max(), 2)
    M["PowFallMax"] = fmt(st.fall_s_max.max(), 2)
    M["PowSettleMedianMin"], M["PowSettleMedianMax"] = fmt(st.settle_s_median.min(), 2), fmt(st.settle_s_median.max(), 2)
    M["PowPostPreMin"], M["PowPostPreMax"] = fmt(st.post_over_pre_min.min(), 3), fmt(st.post_over_pre_max.max(), 3)
    if not sensor.empty and "step_rise_90_ms" in sensor:
        r = sensor[sensor.gpu.isin(gpus)].step_rise_90_ms.dropna() / 1000
        if len(r):
            M["PowSensorRiseMin"], M["PowSensorRiseMax"] = fmt(r.min(), 2), fmt(r.max(), 2)

    cl = sw[sw.source == "closed"]
    for phase, batch, k in [("decode", 1, "DecodeBOne"), ("decode", 64, "DecodeBSixFour"),
                            ("prefill", 1, "PrefillBOne"), ("prefill", 64, "PrefillBSixFour")]:
        x = cl[(cl.phase == phase) & (cl.x == batch)].dp_1s_frac_median
        if len(x):
            M[f"Pow{k}SwingMinPct"], M[f"Pow{k}SwingMaxPct"] = _pct(x.min()), _pct(x.max())
    dec = cl[cl.phase == "decode"]
    if not dec.empty:
        peak = dec.loc[dec.groupby("gpu").dp_1s_frac_median.idxmax()]
        M["PowDecodePeakSwingMinPct"], M["PowDecodePeakSwingMaxPct"] = (_pct(peak.dp_1s_frac_median.min()),
                                                                       _pct(peak.dp_1s_frac_median.max()))
        b = sorted(int(v) for v in peak.x.unique())
        M["PowDecodePeakBatches"] = ", ".join(map(str, b[:-1])) + (" or " if len(b) > 1 else "") + str(b[-1])
    op = sw[sw.source == "open"]
    if not op.empty:
        lo, hi = op.x.min(), op.x.max()
        M["PowOpenLowLoad"], M["PowOpenHighLoad"] = _load(lo), _load(hi)
        for x, k in [(lo, "Low"), (hi, "High")]:
            v = op[op.x == x].dp_1s_frac_median
            M[f"PowOpen{k}SwingMinPct"], M[f"PowOpen{k}SwingMaxPct"] = _pct(v.min()), _pct(v.max())
    # fleet scale: 10,000 boards stepping together from idle into batch-64 decode (median over models/precisions)
    d64 = pc[(pc.exp == "grid") & (pc.phase == "decode") & (pc.batch == 64) & pc.precision.isin(["bf16", "fp8", "int4"])]
    if not d64.empty:
        mw = d64.groupby("gpu").step_on_w.median() * 1e4 / 1e6
        M["PowFleetMWMin"], M["PowFleetMWMax"] = fmt(mw.min(), 2), fmt(mw.max(), 2)

    # power variability vs time between output tokens (closed-loop decode cells)
    tt = _read(pw / "power_tpot.csv")
    if not tt.empty:
        c = tt[tt.source == "closed"]
        f1 = lambda v: f"{v:.1f}"  # noqa: E731  (1 s CV in %, one decimal)
        for b, k in [(1, "BOne"), (64, "BSixFour")]:
            x = c[c.batch == b]
            if len(x):
                M[f"PowTpotCv{k}MinPct"], M[f"PowTpotCv{k}MaxPct"] = f1(x.cv_1s_pct.min()), f1(x.cv_1s_pct.max())
                M[f"PowTpotMs{k}Min"], M[f"PowTpotMs{k}Max"] = fmt(x.tpot_p50_ms.min(), 2), fmt(x.tpot_p50_ms.max(), 2)
        # per GPU, the batch whose median 1 s CV (over models and precisions) is highest
        med = c.groupby(["gpu", "batch"]).cv_1s_pct.median().reset_index()
        pk = med.loc[med.groupby("gpu").cv_1s_pct.idxmax()]
        at = c.merge(pk[["gpu", "batch"]], on=["gpu", "batch"])
        if len(at):
            b = sorted(int(v) for v in pk.batch.unique())
            M["PowTpotPeakBatches"] = ", ".join(map(str, b[:-1])) + (" or " if len(b) > 1 else "") + str(b[-1])
            M["PowTpotCvPeakMinPct"], M["PowTpotCvPeakMaxPct"] = f1(at.cv_1s_pct.min()), f1(at.cv_1s_pct.max())
            M["PowTpotMsPeakMin"], M["PowTpotMsPeakMax"] = fmt(at.tpot_p50_ms.min(), 2), fmt(at.tpot_p50_ms.max(), 2)

    rows = []
    for gpu in gpus:
        g = st[st.gpu == gpu].iloc[0]
        c = cl[cl.gpu == gpu].set_index(["phase", "x"]).dp_1s_frac_median
        o = op[(op.gpu == gpu) & (op.x == op.x.max())].dp_1s_frac_median if not op.empty else pd.Series(dtype=float)
        rows.append([GPU_LABEL.get(gpu, gpu), fmt(g.tdp_w, 3), f"{g.idle_w_min:.0f}--{g.idle_w_max:.0f}",
                     f"{_pct(g.step_on_frac_min)}--{_pct(g.step_on_frac_max)}", fmt(g.rise_s_max, 2), fmt(g.fall_s_max, 2),
                     fmt(g.settle_s_median, 2), _pct(c.get(("decode", 1))), _pct(c.get(("decode", 64))),
                     _pct(c.get(("prefill", 1))), _pct(o.iloc[0]) if len(o) else "--"])
    table(paper / "tables" / "power.tex",
          ["GPU", "TDP (W)", "idle (W)", "step (\\%)", "rise (s)", "drop (s)", "settle (s)", "dec.\\ b1", "dec.\\ b64",
           "pre.\\ b1", "open"], rows, "lrrrrrrrrrr",
          "Power steps and swings from the 100\\,ms traces (main grid, both models, all precisions; open = E9 at the "
          "highest offered load). Step = mean window power $-$ idle, as \\% of TDP. Rise = warmup start to 80\\% of the "
          "step, drop = window end to 80\\% of the drop (maxima over runs); settle = window end until within 2\\% of TDP "
          "of the idle floor (median). Swing columns: largest change between consecutive 1\\,s means within the window, "
          "\\% of TDP (median over models and precisions). Times are upper bounds: the power reading itself needs about "
          "1\\,s to reach 90\\% of a step (Table~\\ref{tab:sensor}).", "tab:power", wide=True)
    (paper / "figures").mkdir(parents=True, exist_ok=True)
    for f in (pw / "figures").glob("*.png"):
        shutil.copy(f, paper / "figures" / f.name)
