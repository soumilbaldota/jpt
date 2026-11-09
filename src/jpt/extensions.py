"""Extensions E7-E11, latency targets and the TDP audit (called by `python -m jpt.analyze`).

Outputs (results/analysis/ext/):
  summary.csv        mean / std over repetitions of every extension cell (valid runs only)
  e7_context.csv     E7: decode J/output-token and prefill J/prompt-token vs prompt length
  e7_anchor.csv      E7/E8 1K/1K cells / the same E3 cells (only max_model_len differs)
  e8_output.csv      E8: J/output-token vs output length
  e9_openloop.csv    E9: open-loop J/token, latency and realised concurrency per offered load,
                     with the closed-loop (E3) J/token at the same concurrency for comparison
  slo.csv            lowest J/token that meets a p90 time-per-output-token target (E3, E9)
  e10_tp.csv         E10: tensor parallel (2 GPUs) / one GPU, same model, precision, batch
  e11_moe.csv        E11: MoE (Qwen3-30B-A3B) vs dense (Llama-3-8B), same GPU, precision, batch
  tdp_audit.csv      measured board power / rated TDP (what TDP-based J/token figures assume)
  q2_matched.csv     published figures next to workload-matched cells of the extensions
  figures/*.png, report_ext.md
Validity is the main grid's rule (trace vs counter <= 5%, every request exact, full window);
open-loop runs additionally need every request that arrived in the window to finish.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import (ANCHOR_GPU, GPU_LABEL, GRID, INK, INK2, METRICS, PREC_COLORS, PREC_MARKERS, _md, _style)
from .config import ROOT, load_config

KEYS = ["exp", "gpu", "model", "precision", "phase", "batch", "input_len", "output_len", "load"]
EXTRA = ["ttft_p50_s", "ttft_p90_s", "ttft_p99_s", "tpot_p50_s", "tpot_p90_s", "tpot_p99_s", "e2e_p90_s",
         "offered_rps", "arrived_rps", "j_per_output_token_idle_sub", "vllm_waiting_mean", "vllm_running_mean",
         "input_tokens", "drain_s"]
SLO_TPOT_MS = [25, 50, 100]
MODEL_LABEL = {
    "granite-3.3-8b": "Granite-3.3-8B",
    "llama-3-8b": "Llama-3-8B",
    "qwen3-30b-a3b": "Qwen3-30B-A3B (MoE)",
    "qwen2.5-0.5b": "Qwen2.5-0.5B",
    "qwen2.5-1.5b": "Qwen2.5-1.5B",
    "qwen2.5-3b": "Qwen2.5-3B",
}
MODEL_PARAMS_B = {
    "qwen2.5-0.5b": 0.49,
    "qwen2.5-1.5b": 1.54,
    "qwen2.5-3b": 3.09,
    "llama-3-8b": 8.03,
    "granite-3.3-8b": 8.17,
    "qwen3-30b-a3b": 3.30,
}
MODEL_FULL_PARAMS_B = {
    "qwen2.5-0.5b": 0.49,
    "qwen2.5-1.5b": 1.54,
    "qwen2.5-3b": 3.09,
    "llama-3-8b": 8.03,
    "granite-3.3-8b": 8.17,
    "qwen3-30b-a3b": 30.5,
}
BATCH_MARKERS = {1: "o", 16: "s", 64: "^"}


# ------------------------------------------------------------------ tables

def summarize_ext(runs: pd.DataFrame) -> pd.DataFrame:
    d = runs[(runs.exp != "grid") & runs.valid].copy()
    if d.empty:
        return pd.DataFrame(columns=KEYS)
    for k in KEYS:
        if k not in d:
            d[k] = np.nan
    cols = [c for c in dict.fromkeys(METRICS + EXTRA) if c in d]
    g = d.groupby(KEYS, dropna=False)[cols]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_reps"))
    return s.reset_index()


def grid_cells(runs: pd.DataFrame) -> pd.DataFrame:
    """E3 closed-loop decode cells (mean over reps) incl. p90 latency, for SLO and comparisons."""
    d = runs[(runs.exp == "grid") & runs.valid & (runs.phase == "decode")]
    cols = [c for c in ["j_per_output_token", "j_per_output_token_idle_sub", "tpot_p90_s", "ttft_p90_s",
                        "mean_power_w", "output_tok_per_s"] if c in d]
    return d.groupby(["gpu", "model", "precision", "batch"])[cols].mean().reset_index()


def context_table(s: pd.DataFrame) -> pd.DataFrame:
    e = s[s.exp == "e7"]
    if e.empty:
        return pd.DataFrame()
    k = ["gpu", "model", "precision", "batch", "input_len"]
    dec = e[e.phase == "decode"].set_index(k)
    pre = e[e.phase == "prefill"].set_index(k)
    out = pd.DataFrame({
        "j_per_output_token": dec["j_per_output_token_mean"],
        "j_per_output_token_std": dec["j_per_output_token_std"],
        "tpot_p50_ms": 1e3 * dec["tpot_p50_s_mean"],
        "ttft_p50_s": dec["ttft_p50_s_mean"],
        "mean_power_w": dec["mean_power_w_mean"],
        "output_tok_per_s": dec["output_tok_per_s_mean"],
        "n_reps": dec["n_reps"],
    })
    if not pre.empty:
        j = out.join(pre[["j_per_input_token_mean", "j_per_request_mean", "mean_power_w_mean"]], how="left")
        out["prefill_j_per_prompt_token"] = j["j_per_input_token_mean"]
        out["prefill_power_w"] = j["mean_power_w_mean"]
        # share of a request's energy spent in its prefill (prefill-only run at the same batch)
        e_req = dec["j_per_request_mean"]
        out["prefill_share"] = j["j_per_request_mean"] / e_req
        out["decode_only_j_per_output_token"] = (e_req - j["j_per_request_mean"]) / dec["output_len"]
    out = out.reset_index()
    ref = out[out.input_len == 1024].set_index(["gpu", "model", "precision", "batch"])["j_per_output_token"]
    out["vs_1k_prompt"] = [r.j_per_output_token / ref.get((r.gpu, r.model, r.precision, r.batch), np.nan)
                           for r in out.itertuples()]
    return out.sort_values(["gpu", "model", "precision", "batch", "input_len"])


def output_table(s: pd.DataFrame) -> pd.DataFrame:
    e = s[(s.exp == "e8") & (s.phase == "decode")]
    if e.empty:
        return pd.DataFrame()
    out = e[["gpu", "model", "precision", "batch", "output_len", "j_per_output_token_mean", "j_per_output_token_std",
             "tpot_p50_s_mean", "mean_power_w_mean", "n_reps"]].rename(columns={
        "j_per_output_token_mean": "j_per_output_token", "j_per_output_token_std": "j_per_output_token_std",
        "tpot_p50_s_mean": "tpot_p50_s", "mean_power_w_mean": "mean_power_w"})
    ref = out[out.output_len == 1024].set_index(["gpu", "model", "precision", "batch"])["j_per_output_token"]
    out["vs_1k_output"] = [r.j_per_output_token / ref.get((r.gpu, r.model, r.precision, r.batch), np.nan)
                           for r in out.itertuples()]
    return out.sort_values(["gpu", "model", "precision", "batch", "output_len"])


def anchor_check(s: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """1K prompt / 1K output cells of E7 and E8 vs E3: same workload, longer max_model_len."""
    if s.empty or grid.empty:
        return pd.DataFrame()
    e = s[s.exp.isin(["e7", "e8"]) & (s.phase == "decode") & (s.input_len == 1024) & (s.output_len == 1024)]
    g = grid.set_index(["gpu", "model", "precision", "batch"])["j_per_output_token"]
    rows = []
    for r in e.itertuples():
        ref = g.get((r.gpu, r.model, r.precision, r.batch))
        if ref is not None and not pd.isna(ref):
            rows.append({"exp": r.exp, "gpu": r.gpu, "model": r.model, "precision": r.precision, "batch": r.batch,
                         "j_ext": r.j_per_output_token_mean, "j_grid": ref, "ext_over_grid": r.j_per_output_token_mean / ref})
    return pd.DataFrame(rows)


def interp_loglog(x: float, xs, ys) -> float:
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 2 or not np.isfinite(x) or x <= 0:
        return np.nan
    o = np.argsort(xs)
    return float(np.exp(np.interp(np.log(x), np.log(xs[o]), np.log(ys[o]))))


def openloop_table(s: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    e = s[(s.exp == "e9") & (s.phase == "open")]
    if e.empty:
        return pd.DataFrame()
    rows = []
    for r in e.itertuples():
        g = grid[(grid.gpu == r.gpu) & (grid.model == r.model) & (grid.precision == r.precision)]
        conc = r.effective_concurrency_mean
        closed = interp_loglog(conc, g.batch, g.j_per_output_token) if conc >= 1 else np.nan
        rows.append({"gpu": r.gpu, "model": r.model, "precision": r.precision, "load": r.load,
                     "offered_rps": r.offered_rps_mean, "arrived_rps": r.arrived_rps_mean,
                     "effective_concurrency": conc, "j_per_output_token": r.j_per_output_token_mean,
                     "j_per_output_token_std": r.j_per_output_token_std,
                     "j_per_output_token_idle_sub": r.j_per_output_token_idle_sub_mean,
                     "mean_power_w": r.mean_power_w_mean, "idle_power_w": r.idle_power_w_mean,
                     "ttft_p50_s": r.ttft_p50_s_mean, "ttft_p90_s": r.ttft_p90_s_mean,
                     "tpot_p50_ms": 1e3 * r.tpot_p50_s_mean, "tpot_p90_ms": 1e3 * r.tpot_p90_s_mean,
                     "waiting_mean": getattr(r, "vllm_waiting_mean_mean", np.nan),
                     "closed_loop_j_at_same_concurrency": closed,
                     "open_over_closed": r.j_per_output_token_mean / closed if closed == closed else np.nan,
                     "n_reps": r.n_reps})
    return pd.DataFrame(rows).sort_values(["gpu", "model", "precision", "load"])


def slo_table(grid: pd.DataFrame, open_t: pd.DataFrame) -> pd.DataFrame:
    """Lowest J/token whose p90 TPOT meets each target: closed loop (we pick the batch) and
    open loop (the load picks it). `vs_unconstrained` = that J / the lowest J at any latency."""
    rows = []
    for (gpu, model, prec), g in grid.groupby(["gpu", "model", "precision"]):
        if prec not in ("bf16", "fp8", "int4"):
            continue
        best_any = g.j_per_output_token.min()
        for t in SLO_TPOT_MS:
            ok = g[g.tpot_p90_s * 1e3 <= t]
            b = ok.loc[ok.j_per_output_token.idxmin()] if not ok.empty else None
            rows.append({"mode": "closed", "gpu": gpu, "model": model, "precision": prec, "tpot_p90_target_ms": t,
                         "best_j": b.j_per_output_token if b is not None else np.nan,
                         "at": f"batch {int(b.batch)}" if b is not None else "none meets it",
                         "vs_unconstrained": (b.j_per_output_token / best_any) if b is not None else np.nan})
    if not open_t.empty:
        for (gpu, model, prec), g in open_t.groupby(["gpu", "model", "precision"]):
            best_any = g.j_per_output_token.min()
            for t in SLO_TPOT_MS:
                ok = g[g.tpot_p90_ms <= t]
                b = ok.loc[ok.j_per_output_token.idxmin()] if not ok.empty else None
                rows.append({"mode": "open", "gpu": gpu, "model": model, "precision": prec, "tpot_p90_target_ms": t,
                             "best_j": b.j_per_output_token if b is not None else np.nan,
                             "at": f"load {b.load:g}" if b is not None else "none meets it",
                             "vs_unconstrained": (b.j_per_output_token / best_any) if b is not None else np.nan})
    return pd.DataFrame(rows)


def tp_table(s: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    e = s[(s.exp == "e10") & (s.phase == "decode")]
    if e.empty:
        return pd.DataFrame()
    g = grid.set_index(["gpu", "model", "precision", "batch"])
    rows = []
    for r in e.itertuples():
        base = r.gpu.split("x")[0]
        one = g["j_per_output_token"].get((base, r.model, r.precision, r.batch), np.nan)
        rows.append({"gpu": r.gpu, "model": r.model, "precision": r.precision, "batch": r.batch,
                     "j_tp2": r.j_per_output_token_mean, "j_tp1": one, "tp2_over_tp1": r.j_per_output_token_mean / one,
                     "tpot_p50_ms_tp2": 1e3 * r.tpot_p50_s_mean, "power_w_tp2": r.mean_power_w_mean})
    return pd.DataFrame(rows).sort_values(["model", "batch"])


def moe_table(s: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    e = s[(s.exp.isin(["e11", "e10"])) & (s.model == "qwen3-30b-a3b") & (s.phase == "decode")]
    if e.empty:
        return pd.DataFrame()
    g = grid.set_index(["gpu", "model", "precision", "batch"])["j_per_output_token"]
    rows = []
    for r in e.itertuples():
        dense = g.get((r.gpu.split("x")[0], "llama-3-8b", r.precision, r.batch), np.nan)
        rows.append({"gpu": r.gpu, "precision": r.precision, "batch": r.batch, "j_moe": r.j_per_output_token_mean,
                     "j_dense_llama": dense, "moe_over_dense": r.j_per_output_token_mean / dense,
                     "tpot_p50_ms": 1e3 * r.tpot_p50_s_mean, "mean_power_w": r.mean_power_w_mean})
    out = pd.DataFrame(rows)
    b1 = out[out.batch == 1].set_index(["gpu", "precision"])["j_moe"]
    out["moe_batch1_over_this"] = [b1.get((r.gpu, r.precision), np.nan) / r.j_moe for r in out.itertuples()]
    return out.sort_values(["gpu", "precision", "batch"])


def modelsize_table(s: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """E12: Model size and quantization scaling sweep across 0.5B, 1.5B, 3B, 8B, and 30B MoE."""
    e12 = s[(s.exp == "e12") & (s.phase == "decode")]
    if e12.empty:
        return pd.DataFrame()

    rows = []
    # Everything is per GPU: the E12 GPUs only, so every size point of a GPU comes from that GPU.
    gpus = set(e12.gpu.unique())
    # 1. From e12 (Qwen2.5 0.5B, 1.5B, 3B)
    for r in e12.itertuples():
        rows.append({
            "gpu": r.gpu, "model": r.model, "precision": r.precision, "batch": r.batch,
            "params_active_b": MODEL_PARAMS_B.get(r.model, np.nan),
            "params_total_b": MODEL_FULL_PARAMS_B.get(r.model, np.nan),
            "j_per_output_token": r.j_per_output_token_mean,
            "j_per_output_token_std": r.j_per_output_token_std,
            "tpot_p90_ms": 1e3 * getattr(r, "tpot_p90_s_mean", np.nan),
            "mean_power_w": getattr(r, "mean_power_w_mean", np.nan),
            "output_tok_per_s": getattr(r, "output_tok_per_s_mean", np.nan),
            "n_reps": r.n_reps, "source": "e12", "dense": True,
        })
    # 2. From the main grid (8B dense: Granite and Llama; mean over its 3 valid reps), same GPUs
    if not grid.empty and gpus:
        g_match = grid[grid.gpu.isin(gpus) & grid.precision.isin(["bf16", "int4"]) & grid.batch.isin([1, 4, 16, 28, 64])]
        for r in g_match.itertuples():
            rows.append({
                "gpu": r.gpu, "model": r.model, "precision": r.precision, "batch": r.batch,
                "params_active_b": MODEL_PARAMS_B.get(r.model, np.nan),
                "params_total_b": MODEL_FULL_PARAMS_B.get(r.model, np.nan),
                "j_per_output_token": r.j_per_output_token,
                "j_per_output_token_std": np.nan,
                "tpot_p90_ms": 1e3 * getattr(r, "tpot_p90_s", np.nan),
                "mean_power_w": getattr(r, "mean_power_w", np.nan),
                "output_tok_per_s": getattr(r, "output_tok_per_s", np.nan),
                "n_reps": 3, "source": "grid", "dense": True,
            })
    # 3. From e11 (MoE Qwen3-30B-A3B, INT4 only: its BF16 needs TP=2, E10). Shown, never fitted with the dense models.
    e11 = s[(s.exp == "e11") & (s.phase == "decode") & s.precision.isin(["bf16", "int4"]) & s.gpu.isin(gpus)]
    for r in e11.itertuples():
        rows.append({
            "gpu": r.gpu, "model": r.model, "precision": r.precision, "batch": r.batch,
            "params_active_b": MODEL_PARAMS_B.get(r.model, 3.30),
            "params_total_b": MODEL_FULL_PARAMS_B.get(r.model, 30.5),
            "j_per_output_token": r.j_per_output_token_mean,
            "j_per_output_token_std": r.j_per_output_token_std,
            "tpot_p90_ms": 1e3 * getattr(r, "tpot_p90_s_mean", np.nan),
            "mean_power_w": getattr(r, "mean_power_w_mean", np.nan),
            "output_tok_per_s": getattr(r, "output_tok_per_s_mean", np.nan),
            "n_reps": r.n_reps, "source": "e11", "dense": False,
        })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).drop_duplicates(subset=["gpu", "model", "precision", "batch"])
    # Quantization gain: BF16 / INT4 at same (gpu, model, batch)
    b_piv = out.pivot_table(index=["gpu", "model", "batch"], columns="precision", values="j_per_output_token")
    if {"bf16", "int4"} <= set(b_piv.columns):
        gain = (b_piv.bf16 / b_piv.int4).to_dict()
        out["int4_gain"] = [gain.get((r.gpu, r.model, r.batch), np.nan) for r in out.itertuples()]
    else:
        out["int4_gain"] = np.nan
    # Batch gain: batch 1 J / batch b J
    b1 = out[out.batch == 1].set_index(["gpu", "model", "precision"])["j_per_output_token"]
    out["batch_gain"] = [b1.get((r.gpu, r.model, r.precision), np.nan) / r.j_per_output_token for r in out.itertuples()]
    return out.sort_values(["params_active_b", "gpu", "precision", "batch"])


# E13 precision key -> engine. "sglang-cg64" is the ablation (configs/e13_sglang_graphs.yaml): SGLang with
# decode CUDA graphs captured up to batch 64 (its default on 48 GB cards stops at 32); decode batch 64 only.
# llama.cpp is "bf16-llamacpp-fullbatch" (logical batch = KV size). The retired "bf16-llamacpp" runs (default
# logical batch, which starves requests in prefill batch 64; configs/e13_engines.yaml) are not used.
# "llamacpp-gpusampling" is the llama.cpp ablation (configs/e13_llamacpp_sampling.yaml): sampling on the GPU instead
# of the CPU; decode batches 1, 16, 64.
ENGINE_OF = {"bf16-sglang": "sglang", "bf16-llamacpp-fullbatch": "llamacpp", "bf16-sglang-cg64": "sglang-cg64",
             "bf16-llamacpp-gpusampling": "llamacpp-gpusampling"}
ENGINE_LABEL = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp",
                "sglang-cg64": "SGLang, decode graphs to 64", "llamacpp-gpusampling": "llama.cpp, GPU sampling"}


def engines_table(runs: pd.DataFrame) -> pd.DataFrame:
    """E13: the main-grid workload served by vLLM, SGLang and llama.cpp (BF16, same weights, same GPU type).

    SGLang and llama.cpp are E13 runs (engine in the precision key). The vLLM cells are the E12 runs (Qwen2.5)
    and the main grid (Llama-3-8B) on the E13 GPUs. The HF-backend E13 runs (precision "bf16") and the retired
    llama.cpp runs ("bf16-llamacpp") are not used.
    `j` is J per output token (decode) or J per prompt token (prefill); `over_vllm` is j / vLLM's j in the same
    (gpu, model, phase, batch) cell; `batch_gain` is the engine's batch-1 j / j.
    """
    d = runs[runs.valid] if "valid" in runs else runs
    e13 = d[(d.exp == "e13") & d.precision.isin(list(ENGINE_OF))]
    if e13.empty:
        return pd.DataFrame()
    v = d[d.exp.isin(["e12", "grid"]) & (d.precision == "bf16") & d.gpu.isin(set(e13.gpu)) & d.model.isin(set(e13.model))]
    both = pd.concat([e13.assign(engine=e13.precision.map(ENGINE_OF)), v.assign(engine="vllm")])
    cols = [c for c in ["j_per_output_token", "j_per_input_token", "output_tok_per_s", "mean_power_w",
                        "idle_power_w", "tpot_p50_s", "ttft_p50_s"] if c in both]
    k = ["gpu", "model", "engine", "phase", "batch"]
    g = both.groupby(k)
    out = (g[cols].mean().join(g["j_per_output_token"].std().rename("j_per_output_token_std"))
           .join(g.size().rename("n_reps")).join(g["exp"].first().rename("source")).reset_index())
    out["j"] = np.where(out.phase == "decode", out.j_per_output_token, out.j_per_input_token)
    ref = out[out.engine == "vllm"].set_index(["gpu", "model", "phase", "batch"])["j"]
    out["over_vllm"] = [r.j / ref.get((r.gpu, r.model, r.phase, r.batch), np.nan) for r in out.itertuples()]
    b1 = out[out.batch == 1].set_index(["gpu", "model", "engine", "phase"])["j"]
    out["batch_gain"] = [b1.get((r.gpu, r.model, r.engine, r.phase), np.nan) / r.j for r in out.itertuples()]
    order = {e: i for i, e in enumerate(ENGINE_LABEL)}
    out["_o"] = out.engine.map(order)
    return out.sort_values(["gpu", "model", "phase", "_o", "batch"]).drop(columns="_o")


def tdp_audit(runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rated TDP / measured mean board power in E3 (and E9) runs. A J/token figure computed as
    TDP / throughput (as several published GPU baselines are) overstates by this factor."""
    rows = []
    d = runs[runs.valid & ((runs.exp == "grid") & runs.precision.isin(["bf16", "fp8", "int4", "int4-kv16"])
                           | (runs.exp == "e9"))]
    for (exp, gpu, phase, prec, batch, load), g in d.groupby(["exp", "gpu", "phase", "precision", "batch", "load"],
                                                             dropna=False):
        tdp = cfg["gpus"].get(gpu, {}).get("tdp_w")
        if not tdp:
            continue
        p = g.mean_power_w.mean()
        rows.append({"exp": exp, "gpu": gpu, "phase": phase, "precision": prec, "batch": batch, "load": load,
                     "tdp_w": tdp, "mean_power_w": p, "power_over_tdp": p / tdp, "tdp_over_power": tdp / p,
                     "n_runs": len(g)})
    return pd.DataFrame(rows)


def q2_matched(ctx: pd.DataFrame, tdp: pd.DataFrame) -> pd.DataFrame:
    """Published figures next to the extension cells that match their workload more closely."""
    pub = pd.read_csv(ROOT / "literature" / "published_figures.csv")
    rows = []
    # WaferLLM [11]: Llama-3-8B, 16-bit, one request, decode, 4K context
    if not ctx.empty:
        c = ctx[(ctx.model == "llama-3-8b") & (ctx.precision == "bf16") & (ctx.batch == 1) & (ctx.input_len == 4096)]
        for p in pub[pub.id.str.startswith("wafer11")].itertuples():
            for r in c.itertuples():
                rows.append({"published_id": p.id, "system": p.system, "published_j_per_token": p.j_per_token,
                             "our_cell": f"{r.gpu} llama-3-8b bf16 b1, 4K prompt + 1K output (E7)",
                             "our_j_per_output_token": r.j_per_output_token,
                             "our_decode_only_j_per_token": getattr(r, "decode_only_j_per_output_token", np.nan),
                             "ratio_ours_over_published": r.j_per_output_token / p.j_per_token,
                             "remaining_differences": "boundary (their power is rated/derived, ours measured board); "
                                                      "GPU (A100 / WSE-2 vs ours)"})
    # NorthPole [9] GPU rows: J/token = rated TDP / throughput. Our measured power at the same
    # batch (L40S, INT4 weights + 16-bit KV) shows how far TDP is from what the board draws.
    if not tdp.empty:
        t = tdp[(tdp.exp == "grid") & (tdp.phase == "decode") & (tdp.precision == "int4-kv16")]
        for p in pub[pub.id.str.startswith("np9_") & ~pub.id.str.contains("card")].itertuples():
            gpu = {"l40s": "l40s", "l4": None, "a100": None, "h100": None}.get(p.id.split("_")[1])
            m = t[(t.gpu == gpu) & (t.batch == p.batch)] if gpu else pd.DataFrame()
            if m.empty:
                continue
            frac = m.power_over_tdp.mean()
            rows.append({"published_id": p.id, "system": p.system, "published_j_per_token": p.j_per_token,
                         "our_cell": f"{gpu} int4-kv16 b{int(p.batch)}: measured power / TDP = {frac:.2f}",
                         "our_j_per_output_token": np.nan, "our_decode_only_j_per_token": np.nan,
                         "ratio_ours_over_published": np.nan,
                         "published_rescaled_to_measured_power": p.j_per_token * frac,
                         "remaining_differences": "their throughput (3B model, vLLM 0.5.4); only the power is replaced"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    return plt, mt


def _log_axes(ax, mt, xs=None, base=2):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mt.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    if xs is not None:
        ax.set_xscale("log", base=base)
        ax.set_xticks(xs, [_k(x) for x in xs])
        ax.minorticks_off()


def _k(x: float) -> str:
    x = float(x)
    return f"{x / 1024:g}K" if x >= 1024 else f"{x:g}"


def _panels(plt, rows, cols, w=3.5, h=2.7):
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(w * len(cols), h * len(rows)), sharex=True, sharey=True,
                             squeeze=False, facecolor="#fcfcfb")
    return fig, axes


def _gpu_order(gpus):
    return sorted(gpus, key=lambda g: (g != ANCHOR_GPU, g))


def plot_lines_by_batch(t: pd.DataFrame, xcol: str, ycol: str, xlabel: str, ylabel: str, path: Path, title_note=""):
    """Small multiples (model x GPU); colour = precision, marker = batch, label at each line's end."""
    if t.empty or t[ycol].dropna().empty:
        return
    plt, mt = _mpl()
    models = [m for m in MODEL_LABEL if m in set(t.model)]
    gpus = _gpu_order(t.gpu.unique())
    fig, axes = _panels(plt, models, gpus)
    xs = sorted(t[xcol].unique())
    for i, m in enumerate(models):
        for j, g in enumerate(gpus):
            ax = axes[i][j]
            _style(ax)
            sub = t[(t.model == m) & (t.gpu == g)]
            for (prec, b), line in sub.groupby(["precision", "batch"]):
                line = line.sort_values(xcol).dropna(subset=[ycol])
                if line.empty:
                    continue
                ax.plot(line[xcol], line[ycol], color=PREC_COLORS.get(prec, INK2), lw=2,
                        ls="-" if prec == "bf16" else "--", marker=BATCH_MARKERS.get(int(b), "o"), ms=5,
                        mec="#fcfcfb", mew=1, label=f"{prec}" if b == min(t.batch) else None)
                if prec == "bf16" or prec == sorted(sub.precision.unique())[0]:
                    last = line.iloc[-1]
                    ax.annotate(f"b={int(b)}", (last[xcol], last[ycol]), xytext=(4, 4), textcoords="offset points",
                                fontsize=7, color=INK2)
            _log_axes(ax, mt, xs)
            ax.set_title(f"{MODEL_LABEL.get(m, m)} · {GPU_LABEL.get(g, g)}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=INK2)
            if i == len(models) - 1:
                ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    from matplotlib.lines import Line2D

    for b, mk in BATCH_MARKERS.items():
        if b in set(t.batch):
            handles.append(Line2D([], [], color=INK2, marker=mk, ls="none", ms=5))
            labels.append(f"batch {b}")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_openloop(t: pd.DataFrame, path: Path):
    """Open loop: J/token (top) and p90 TTFT (bottom) vs offered load; one column per GPU."""
    if t.empty:
        return
    plt, mt = _mpl()
    gpus = _gpu_order(t.gpu.unique())
    fig, axes = plt.subplots(2, len(gpus), figsize=(3.6 * len(gpus), 5.0), sharex=True, squeeze=False,
                             facecolor="#fcfcfb")
    loads = sorted(t.load.unique())
    styles = dict(zip([m for m in MODEL_LABEL if m in set(t.model)], ["-", "--", ":"]))
    for j, g in enumerate(gpus):
        for i, (col, lab) in enumerate([("j_per_output_token", "J per output token"), ("ttft_p90_s", "p90 time to first token (s)")]):
            ax = axes[i][j]
            _style(ax)
            for (prec, m), line in t[t.gpu == g].groupby(["precision", "model"]):
                line = line.sort_values("load")
                ax.plot(line.load, line[col], color=PREC_COLORS.get(prec, INK2), ls=styles.get(m, "-"), lw=2,
                        marker=PREC_MARKERS.get(prec, "o"), ms=5, mec="#fcfcfb", mew=1,
                        label=f"{prec} · {MODEL_LABEL.get(m, m)}")
            _log_axes(ax, mt, loads)
            # 0.75 and 0.9 sit close on a log axis: drop every other label one line lower
            ax.set_xticks(loads, [("\n" if k % 2 else "") + f"{x:g}" for k, x in enumerate(loads)])
            if j == 0:
                ax.set_ylabel(lab, fontsize=8, color=INK2)
            if i == 0:
                ax.set_title(GPU_LABEL.get(g, g), fontsize=9, color=INK)
            else:
                ax.set_xlabel("offered load (fraction of batch-64 capacity)", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=min(4, len(lab)), frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_slo(grid: pd.DataFrame, path: Path):
    """Lowest J/token whose p90 TPOT stays under a target, vs the target (closed loop, E3)."""
    g = grid[grid.precision.isin(["bf16", "fp8", "int4"])]
    if g.empty or "tpot_p90_s" not in g:
        return
    plt, mt = _mpl()
    gpus = _gpu_order(g.gpu.unique())
    fig, axes = plt.subplots(1, len(gpus), figsize=(3.5 * len(gpus), 2.9), sharey=True, squeeze=False,
                             facecolor="#fcfcfb")
    targets = np.geomspace(15, 120, 60)
    styles = dict(zip([m for m in MODEL_LABEL if m in set(g.model)], ["-", "--"]))
    for j, gpu in enumerate(gpus):
        ax = axes[0][j]
        _style(ax)
        for (prec, m), sub in g[g.gpu == gpu].groupby(["precision", "model"]):
            best = [sub[sub.tpot_p90_s * 1e3 <= x].j_per_output_token.min() for x in targets]
            ax.step(targets, best, where="post", color=PREC_COLORS.get(prec, INK2), ls=styles.get(m, "-"), lw=2,
                    label=f"{prec} · {MODEL_LABEL.get(m, m)}")
        _log_axes(ax, mt)
        ax.set_xscale("log")
        ax.set_xticks([15, 25, 50, 100], ["15", "25", "50", "100"])
        ax.xaxis.set_minor_locator(mt.NullLocator())
        ax.set_xlabel("p90 time-per-output-token target (ms)", fontsize=8, color=INK2)
        ax.set_title(GPU_LABEL.get(gpu, gpu), fontsize=9, color=INK)
    axes[0][0].set_ylabel("lowest J per output token\nmeeting the target", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vs_batch_pairs(t: pd.DataFrame, path: Path, series: list[tuple], title: str):
    """J/token vs batch for a few (label, colour key, linestyle, query[, marker]) series in one panel per GPU."""
    if t.empty:
        return
    plt, mt = _mpl()
    gpus = _gpu_order({g.split("x")[0] for g in t.gpu})
    fig, axes = plt.subplots(1, len(gpus), figsize=(max(4.2, 3.6 * len(gpus)), 2.9), sharey=True, squeeze=False,
                             facecolor="#fcfcfb")
    for j, gpu in enumerate(gpus):
        ax = axes[0][j]
        _style(ax)
        for label, prec, ls, q, *mk in series:
            sub = t[(t.gpu.str.split("x").str[0] == gpu)].query(q).sort_values("batch")
            if sub.empty:
                continue
            ax.plot(sub.batch, sub.j, color=PREC_COLORS.get(prec, INK2), ls=ls, lw=2,
                    marker=mk[0] if mk else PREC_MARKERS.get(prec, "o"), ms=5, mec="#fcfcfb", mew=1, label=label)
        _log_axes(ax, mt, [1, 4, 16, 28, 64])
        ax.set_xlabel("concurrent requests (batch)", fontsize=8, color=INK2)
        ax.set_title(f"{title} · {GPU_LABEL.get(gpu, gpu)}", fontsize=9, color=INK)
    axes[0][0].set_ylabel("J per output token", fontsize=8, color=INK2)
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    ncol = min(2 if len(gpus) == 1 else 3, len(lab))   # one panel: two legend columns fit its width
    rows = -(-len(lab) // ncol)
    fig.legend(h, lab, loc="upper center", ncol=ncol, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.075 * rows - 0.03))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_modelsize(ms: pd.DataFrame, path: Path):
    """One row per GPU. Left: J/token vs active parameters (dense models; MoE as open markers).
    Right: INT4 gain (BF16 J / INT4 J) of the dense models. Lines run through the mean of the two 8B
    models (Llama-3-8B, Granite-3.3-8B); every model is still marked."""
    if ms.empty:
        return
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    def joined(d, col):
        d = d.assign(size=np.where(d.params_active_b >= 8.0, "8B", d.model))
        return d.groupby("size").agg(x=("params_active_b", "mean"), y=(col, "mean")).sort_values("x")

    def xaxis(ax):
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 3, 8])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Active parameters (B)")

    gpus = [g for g in GPU_LABEL if g in set(ms.gpu)] + sorted(set(ms.gpu) - set(GPU_LABEL))  # anchor (A6000) first
    fig, axes = plt.subplots(len(gpus), 2, figsize=(10, 3.6 * len(gpus)), tight_layout=True, squeeze=False)
    for (ax1, ax2), gpu in zip(axes, gpus):
        _style(ax1)
        _style(ax2)
        g = ms[ms.gpu == gpu]
        dense, moe = g[g.dense], g[~g.dense]
        for prec, ls in [("bf16", "-"), ("int4", "--")]:
            for b in [1, 64]:
                c, marker = PREC_COLORS.get(prec, "#333333"), BATCH_MARKERS.get(b, "o")
                d = dense[(dense.precision == prec) & (dense.batch == b)]
                if not d.empty:
                    j = joined(d, "j_per_output_token")
                    ax1.plot(j.x, j.y, ls, color=c, alpha=0.9)
                    ax1.plot(d.params_active_b, d.j_per_output_token, marker, color=c, markersize=6,
                             label=f"{prec.upper()} b{b}")
        for prec in ["bf16", "int4"]:
            for b in [1, 64]:
                m = moe[(moe.precision == prec) & (moe.batch == b)]
                if not m.empty:
                    ax1.plot(m.params_active_b, m.j_per_output_token, BATCH_MARKERS.get(b, "o"),
                             color=PREC_COLORS.get(prec, "#333333"), mfc="none", markersize=8,
                             label=f"MoE {prec.upper()} b{b}")
        ax1.set_yscale("log")
        xaxis(ax1)
        ax1.set_ylabel("J per output token")
        ax1.set_title(GPU_LABEL.get(gpu, gpu), fontsize=10)
        ax1.legend(frameon=False, fontsize=7, ncol=2)
        ax1.grid(True, which="both", linestyle=":", alpha=0.4)
        for b in [1, 16, 64]:
            d = dense[dense.batch == b].dropna(subset=["int4_gain"]).drop_duplicates(["model"])
            if not d.empty:
                j = joined(d, "int4_gain")
                line, = ax2.plot(j.x, j.y, "-")
                ax2.plot(d.params_active_b, d.int4_gain, BATCH_MARKERS.get(b, "o"), color=line.get_color(),
                         markersize=6, label=f"Batch {b}")
        xaxis(ax2)
        ax2.set_ylabel("INT4 gain (BF16 J / INT4 J)")
        ax2.set_title(GPU_LABEL.get(gpu, gpu), fontsize=10)
        ax2.axhline(1.0, color="gray", linestyle=":", alpha=0.6)
        ax2.legend(frameon=False, fontsize=8)
        ax2.grid(True, which="both", linestyle=":", alpha=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_engines(en: pd.DataFrame, path: Path):
    """E13: decode J/token vs batch, one panel per (GPU, model) (rows = GPUs, columns = models; drawn as a
    page-wide figure), one line per serving engine."""
    d = en[en.phase == "decode"] if not en.empty else en
    if d.empty:
        return
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    gpus = [g for g in GPU_LABEL if g in set(d.gpu)]
    models = [m for m in MODEL_PARAMS_B if m in set(d.model)]
    colors = {"vllm": "#2a6fdb", "sglang": "#e07b00", "llamacpp": "#1b9e77", "sglang-cg64": "#e07b00",
              "llamacpp-gpusampling": "#1b9e77"}
    marks = {"vllm": "o", "sglang": "s", "llamacpp": "^", "sglang-cg64": "D", "llamacpp-gpusampling": "v"}
    fig, axes = plt.subplots(len(gpus), len(models), figsize=(3.5 * len(models) + 0.4, 2.7 * len(gpus)),
                             squeeze=False, sharex=True, constrained_layout=True)
    for i, gk in enumerate(gpus):
        for j, m in enumerate(models):
            ax = axes[i][j]
            _style(ax)
            for e in ENGINE_LABEL:
                c = d[(d.model == m) & (d.gpu == gk) & (d.engine == e)].sort_values("batch")
                if c.empty:
                    continue
                if e == "sglang-cg64":   # ablation: one cell (batch 64), open marker, no line
                    ax.plot(c.batch, c.j, marker=marks[e], color=colors[e], ls="none", ms=6, mfc="none", mew=1.4,
                            label=ENGINE_LABEL[e])
                elif e == "llamacpp-gpusampling":   # ablation: batches 1, 16, 64, open markers, dashed
                    ax.plot(c.batch, c.j, marker=marks[e], color=colors[e], ls="--", lw=1.2, ms=5.5, mfc="none",
                            mew=1.3, label=ENGINE_LABEL[e])
                else:
                    ax.plot(c.batch, c.j, marker=marks[e], color=colors[e], lw=1.6, ms=4.5, label=ENGINE_LABEL[e])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(FixedLocator([1, 4, 16, 28, 64]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))   # 0.02, 0.05, 0.1, 0.2, ...
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"{MODEL_LABEL.get(m, m)} · {GPU_LABEL.get(gk, gk)}", fontsize=9)
            if j == 0:
                ax.set_ylabel("J per output token")
            if i == len(gpus) - 1:
                ax.set_xlabel("concurrent requests (batch)")
            ax.grid(True, which="both", linestyle=":", alpha=0.4)
    seen = {}   # legend from every panel (the ablation marker is not in all of them), in engine order
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    l = [ENGINE_LABEL[e] for e in ENGINE_LABEL if ENGINE_LABEL[e] in seen]
    fig.legend([seen[x] for x in l], l, loc="outside upper center", ncol=len(l), frameon=False, fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ entry point

def run(all_runs: pd.DataFrame, results: Path, out: Path, metric: str = "j_per_output_token"):
    ext = out / "ext"
    (ext / "figures").mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/experiment.yaml")
    all_runs = all_runs.copy()
    for k in KEYS:
        if k not in all_runs:
            all_runs[k] = np.nan
    s = summarize_ext(all_runs)
    s.to_csv(ext / "summary.csv", index=False)
    grid = grid_cells(all_runs)
    ctx = context_table(s)
    outl = output_table(s)
    anc = anchor_check(s, grid)
    opn = openloop_table(s, grid)
    slo = slo_table(grid, opn)
    tp = tp_table(s, grid)
    moe = moe_table(s, grid)
    ms = modelsize_table(s, grid)
    en = engines_table(all_runs)
    tdp = tdp_audit(all_runs, cfg)
    q2 = q2_matched(ctx, tdp)
    # which harness build measured each extension run (several commits can share one binary)
    ext_runs = all_runs[all_runs.exp != "grid"]
    # E13 runs of retired configurations (HF backend "bf16", llama.cpp default batch "bf16-llamacpp") are kept and
    # counted here with analysed=False; the paper reports them separately.
    retired = (ext_runs.exp == "e13") & ~ext_runs.precision.isin(list(ENGINE_OF))
    prov = (ext_runs.assign(git_commit=ext_runs.git_commit.str[:7], binary_sha256=ext_runs.binary_sha256.str[:12],
                            analysed=~retired, precision_retired=ext_runs.precision.where(retired))
            .groupby(["exp", "analysed", "precision_retired", "git_commit", "binary_sha256", "git_dirty", "dirty_files"],
                     dropna=False).size()
            .rename("n_runs").reset_index()) if {"binary_sha256", "dirty_files"} <= set(all_runs) else pd.DataFrame()
    # every invalid extension run, with the reason (rule 3: exclusions are reported, never dropped silently)
    bad = ext_runs[~ext_runs.valid]
    excl = bad[[c for c in ["run_id", "exp", "gpu", "model", "precision", "phase", "batch", "input_len", "output_len",
                            "rep", "trace_vs_counter", "agreement_ok", "all_requests_ok", "short_run"] if c in bad]]
    for name, df in [("e7_context", ctx), ("e8_output", outl), ("e7_anchor", anc), ("e9_openloop", opn), ("slo", slo),
                     ("e10_tp", tp), ("e11_moe", moe), ("e12_modelsize", ms), ("e13_engines", en),
                     ("tdp_audit", tdp), ("q2_matched", q2), ("provenance", prov), ("exclusions", excl)]:
        df.to_csv(ext / f"{name}.csv", index=False)

    f = ext / "figures"
    plot_lines_by_batch(ctx, "input_len", "j_per_output_token", "prompt tokens (1,024 output tokens)",
                        "J per output token", f / "e7_context_decode.png")
    if "prefill_j_per_prompt_token" in ctx:
        plot_lines_by_batch(ctx, "input_len", "prefill_j_per_prompt_token", "prompt tokens (prefill only)",
                            "J per prompt token", f / "e7_context_prefill.png")
    plot_lines_by_batch(outl, "output_len", "j_per_output_token", "output tokens (1,024-token prompt)",
                        "J per output token", f / "e8_output.png")
    plot_openloop(opn, f / "e9_openloop.png")
    plot_slo(grid, f / "slo_frontier.png")
    if not tp.empty:
        tpl = pd.concat([tp.assign(j=tp.j_tp2, tp=2), tp.assign(j=tp.j_tp1, tp=1)])
        plot_vs_batch_pairs(tpl, f / "e10_tp.png", [
            (f"{MODEL_LABEL[m]} · {k} GPU{'s' if k > 1 else ''}", "bf16", "-" if k == 1 else "--",
             f"model == '{m}' and tp == {k}", mk) for m, mk in [("llama-3-8b", "o"), ("granite-3.3-8b", "s")]
            for k in (1, 2)], "BF16")
    if not moe.empty:
        # dense line from the main grid at all its batches (the MoE may stop below 64: KV capacity)
        cells = {(g.split("x")[0], p) for g, p in zip(moe.gpu, moe.precision)}
        dense = grid[(grid.model == "llama-3-8b") & np.array([(g, p) in cells for g, p in zip(grid.gpu, grid.precision)])]
        ml = pd.concat([moe.assign(j=moe.j_moe, kind="moe"), dense.assign(j=dense.j_per_output_token, kind="dense")])
        plot_vs_batch_pairs(ml, f / "e11_moe.png", [
            (f"{p} · {'Qwen3-30B-A3B' if k == 'moe' else 'Llama-3-8B'}", p, "--" if k == "moe" else "-",
             f"precision == '{p}' and kind == '{k}'") for p in ["bf16", "fp8", "int4"] for k in ("dense", "moe")], "MoE vs dense")
    if not ms.empty:
        plot_modelsize(ms, f / "e12_modelsize.png")
    if not en.empty:
        plot_engines(en, f / "e13_engines.png")

    report = ["# Extensions E7-E13 — analysis report\n",
              f"Extension runs: {int((all_runs.exp != 'grid').sum())} "
              f"({int(((all_runs.exp != 'grid') & all_runs.valid).sum())} valid; invalid runs are listed below)\n",
              _md(all_runs[(all_runs.exp != "grid") & ~all_runs.valid][
                  [c for c in ["run_id", "trace_vs_counter", "all_requests_ok", "short_run"] if c in all_runs]]),
              "## E7 — context length (J per output token; prefill J per prompt token)\n", _md(ctx),
              "## E7/E8 anchor: 1K/1K cells vs E3 (only max_model_len differs)\n", _md(anc),
              "## E8 — output length\n", _md(outl),
              "## E9 — open-loop arrivals\n", _md(opn),
              "## Latency targets (p90 TPOT)\n", _md(slo),
              "## E10 — tensor parallelism (2 GPUs)\n", _md(tp),
              "## E11 — MoE vs dense\n", _md(moe),
              "## E12 — model size and quantization scaling sweep\n", _md(ms),
              "## E13 — serving engines (vLLM, SGLang, llama.cpp)\n", _md(en),
              "## TDP audit (rated TDP vs measured board power)\n",
              _md(tdp[(tdp.exp == "grid") & (tdp.phase == "decode")] if not tdp.empty else tdp),
              "## Q2: workload-matched cells\n", _md(q2),
              "## Figures\n", *[f"![{p.stem}](figures/{p.name})\n" for p in sorted((ext / "figures").glob("*.png"))]]
    (ext / "report_ext.md").write_text("\n".join(report))
    print(f"wrote {ext}/report_ext.md ({int((all_runs.exp != 'grid').sum())} extension runs)")
