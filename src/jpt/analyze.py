"""Aggregate raw runs and answer Q1.

    python -m jpt.analyze                      # reads results/raw, writes results/analysis
    python -m jpt.analyze --results results/smoke

Outputs (results/analysis/):
  runs.csv                one row per measured run (flattened)
  summary.csv             mean / std / CV over repetitions per (gpu, model, precision, phase, batch)
  decode_split.csv        decode-only J/token = (E_decode - n_req * E_prefill_per_req) / output tokens (+ SE)
  factor_ratios.csv       Q1: worst/best J/token across one factor, others held fixed (+ SEM & 95% CI)
  shapley.csv             Q1: baseline (A6000, BF16, b=1) -> target, log-space Shapley split (+ bootstrap 95% CI)
  shapley_sensitivity.csv Q1: Shapley share sensitivity across all valid baseline corners
  gpu_vs_anchor.csv       Q1: J/token on each GPU / J/token on the A6000, same model, precision, batch
  ablation_kv.csv         E5: INT4 + 8-bit KV vs INT4 + 16-bit KV
  boards.csv              per-job board fingerprints (idle W, J per fixed matmul) and CV within a GPU type
  sensor.csv              E0 sensor characterisation per GPU type
  main_effects.csv        log-linear main-effects fit (multiplicative factor per level) + R^2
  anova_interactions.csv  log-linear 2-way interaction ANOVA (SS, df, eta^2, partial eta^2, F)
  edp.csv                 Energy-Delay Product (J/token * TPOT) per decode cell
  accuracy.csv            lm-eval scores per (model, precision, task)
  checks.csv              measurement health: trace/counter & Zeus agreement, concurrency, preemptions
  figures/*.png, report.md

Validity rule (stated in the paper): a run enters the tables only if the 100 ms trace and
the NVML counter agree within the tolerance (5%), Zeus and the NVML counter agree within
tolerance (when Zeus is the primary source), every request returned exactly the requested
tokens, the measured window lasted >= min_duration, vLLM recorded zero preemptions and zero
prefix-cache hits, and closed-loop decode runs achieved >= 90% of nominal concurrency.
Excluded runs are listed in checks.csv and counted in the report; they are never edited.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RESULTS

KEYS = ["gpu", "model", "precision", "phase", "batch"]
FACTORS = ["gpu", "precision", "batch"]
GRID_PRECISIONS = ["bf16", "fp8", "int4"]
GRID_BATCHES = [1, 4, 16, 28, 64]
ANCHOR_GPU = "a6000"
FLASHINFER_AOT_INSTALLED = pd.Timestamp("2026-10-14T01:33:41-04:00")  # flashinfer-jit-cache install time
GPU_LABEL = {"a6000": "RTX A6000", "l40s": "L40S", "l40": "L40", "h100": "H100 PCIe", "rtxpro6000": "RTX PRO 6000", "l4": "L4"}
METRICS = ["j_per_output_token", "j_per_output_token_idle_sub", "j_per_request", "j_per_input_token",
           "output_tok_per_s", "mean_power_w", "idle_power_w", "ttft_mean_s", "tpot_mean_s", "edp_j_s",
           "peak_mem_used_gb", "effective_concurrency", "duration_s", "trace_vs_counter", "max_temp_c",
           "mean_sm_clock_mhz", "energy_j", "energy_idle_sub_j", "n_requests", "output_tokens"]

# Exact two-tailed 95% Student-t critical values for df = 1..30 (normal limit 1.959964 above 30).
_T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539,
    26: 2.055529, 27: 2.051831, 28: 2.048407, 29: 2.045230, 30: 2.042272,
}


def _t_crit_95(df: float) -> float:
    """Two-tailed 95% Student-t critical value (linearly interpolated for fractional Welch-Satterthwaite df)."""
    if not math.isfinite(df) or df <= 0:
        return float("nan")
    if df <= 1.0:
        return _T_CRIT_95[1]
    if df >= 30.0:
        return 1.959964
    lo = int(math.floor(df))
    hi = int(math.ceil(df))
    if lo == hi:
        return _T_CRIT_95[lo]
    return _T_CRIT_95[lo] + (_T_CRIT_95[hi] - _T_CRIT_95[lo]) * (df - lo)


def compute_validity(df: pd.DataFrame, tolerance: float = 0.05, min_conc_ratio: float = 0.90) -> pd.DataFrame:
    """Apply the measurement validity gate and record per-check diagnostic booleans.

    A run is valid iff:
      1. trace vs NVML counter agrees (`agreement_ok`),
      2. every request returned exact tokens (`all_requests_ok`),
      3. window lasted at least min_duration (`~short_run`),
      4. when Zeus is primary and `zeus_vs_counter` is reported, `zeus_vs_counter <= tolerance`,
      5. `vllm_preemptions == 0` and `vllm_prefix_cache_hits == 0` (when reported),
      6. closed-loop decode runs (`phase == 'decode'` and `batch > 0`) maintain
         `effective_concurrency >= min_conc_ratio * batch` (when reported).
    """
    out = df.copy()
    agree = out["agreement_ok"].fillna(False).astype(bool) if "agreement_ok" in out else pd.Series(False, index=out.index)
    ok_req = out["all_requests_ok"].fillna(True).astype(bool) if "all_requests_ok" in out else pd.Series(True, index=out.index)
    not_short = ~out["short_run"].fillna(False).astype(bool) if "short_run" in out else pd.Series(True, index=out.index)

    zeus_ok = pd.Series(True, index=out.index)
    if "zeus_vs_counter" in out:
        zvc = pd.to_numeric(out["zeus_vs_counter"], errors="coerce")
        is_zeus = (out["energy_source"] == "zeus") if "energy_source" in out else pd.Series(True, index=out.index)
        zeus_ok = ~(is_zeus & zvc.notna() & (zvc > tolerance))

    no_preempt = pd.Series(True, index=out.index)
    if "vllm_preemptions" in out:
        vp = pd.to_numeric(out["vllm_preemptions"], errors="coerce")
        no_preempt = ~(vp.notna() & (vp > 0))

    no_prefix = pd.Series(True, index=out.index)
    if "vllm_prefix_cache_hits" in out:
        vh = pd.to_numeric(out["vllm_prefix_cache_hits"], errors="coerce")
        no_prefix = ~(vh.notna() & (vh > 0))

    conc_ok = pd.Series(True, index=out.index)
    if "effective_concurrency" in out and "batch" in out and "phase" in out:
        ec = pd.to_numeric(out["effective_concurrency"], errors="coerce")
        b = pd.to_numeric(out["batch"], errors="coerce")
        is_closed_decode = (out["phase"] == "decode") & b.notna() & (b > 0)
        conc_ok = ~(is_closed_decode & ec.notna() & (ec < min_conc_ratio * b))

    out["zeus_ok"] = zeus_ok
    out["no_preemptions"] = no_preempt
    out["no_prefix_hits"] = no_prefix
    out["concurrency_ok"] = conc_ok
    out["valid"] = agree & ok_req & not_short & zeus_ok & no_preempt & no_prefix & conc_ok
    return out


# ------------------------------------------------------------------ loading

def experiment_of(name: str) -> str:
    """Experiment of a run id / group name (same rule as harness/src/config.rs experiment_of)."""
    t = name.split("__", 1)[0] if "__" in name else ""
    return t if len(t) > 1 and t[0] == "e" and t[1:].isdigit() else "grid"


def load_runs(results: Path) -> pd.DataFrame:
    """Every run (all experiments; `exp` = "grid" for the main grid, E5 and E6).
    Uses an incremental disk cache to avoid GPFS lock contention across thousands of JSON files.
    """
    cache_path = results / "analysis" / "all_runs_cache.pkl"
    raw_dir = results / "raw"
    cached_df = None
    known_files = set()
    if cache_path.exists():
        try:
            cached_df = pd.read_pickle(cache_path)
            if "_filename" in cached_df.columns:
                known_files = set(cached_df["_filename"].dropna())
        except Exception:
            cached_df = None

    new_rows = []
    try:
        entries = [e for e in os.scandir(raw_dir) if e.name.endswith(".json") and not e.name.startswith("capacity__")]
    except FileNotFoundError:
        entries = []

    for entry in entries:
        if entry.name in known_files:
            continue
        try:
            with open(entry.path) as fp:
                d = json.load(fp)
            row = {**d.get("spec", {}), **d.get("result", {}), **d.get("energy", {})}
            for k, v in d.get("vllm_metrics", {}).items():
                row[f"vllm_{k}"] = v
            srv = d.get("server", {})
            row["max_batch_fits"] = srv.get("max_batch_fits")
            prov = d.get("provenance", {})
            row["vllm_version"] = prov.get("versions", {}).get("vllm")
            row["gpu_name"] = prov.get("gpu_info", {}).get("name")
            row["gpu_uuid"] = prov.get("gpu_info", {}).get("uuid")
            row["host"] = prov.get("host", {}).get("hostname")
            row["git_commit"] = prov.get("harness", {}).get("git_commit")
            row["git_dirty"] = prov.get("harness", {}).get("git_dirty")
            row["binary_sha256"] = prov.get("harness", {}).get("binary_sha256")
            row["dirty_files"] = prov.get("harness", {}).get("dirty_files")
            row["started_at"] = d.get("started_at")
            row["_filename"] = entry.name
            new_rows.append(row)
        except Exception:
            continue

    if cached_df is not None and len(new_rows) == 0:
        df = cached_df.copy()
    elif cached_df is not None and len(new_rows) > 0:
        new_df = pd.DataFrame(new_rows)
        df = pd.concat([cached_df, new_df], ignore_index=True)
        try:
            df.to_pickle(cache_path)
        except Exception:
            pass
    elif len(new_rows) > 0:
        df = pd.DataFrame(new_rows)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_pickle(cache_path)
        except Exception:
            pass
    else:
        return pd.DataFrame()

    df["exp"] = df["exp"].fillna("grid") if "exp" in df else "grid"
    if "j_per_output_token" in df and "tpot_mean_s" in df:
        df["edp_j_s"] = pd.to_numeric(df["j_per_output_token"], errors="coerce") * pd.to_numeric(df["tpot_mean_s"], errors="coerce")
    df = compute_validity(df)
    # INT4 (FP8 KV) uses FlashInfer attention: before the AOT kernel cache was installed, the A6000
    # node JIT-compiled the same FlashInfer version with its own CUDA toolkit (see CLAUDE.md CP6).
    t = pd.to_datetime(df["started_at"], utc=True, errors="coerce")
    df["flashinfer_build"] = "n/a"
    is_fi = df.precision == "int4"
    df.loc[is_fi & (t < FLASHINFER_AOT_INSTALLED), "flashinfer_build"] = "node-jit"
    df.loc[is_fi & (t >= FLASHINFER_AOT_INSTALLED), "flashinfer_build"] = "aot"
    return df


def kernel_build_check(runs: pd.DataFrame, metric: str = "j_per_output_token") -> pd.DataFrame:
    """Cells measured with both FlashInfer builds: compare the build means (should be within noise)."""
    d = runs[runs.valid & runs.flashinfer_build.isin(["node-jit", "aot"])]
    rows = []
    for k, g in d.groupby(KEYS):
        if g.flashinfer_build.nunique() < 2:
            continue
        a = g[g.flashinfer_build == "node-jit"][metric]
        b = g[g.flashinfer_build == "aot"][metric]
        rows.append({**dict(zip(KEYS, k)), "n_jit": len(a), "n_aot": len(b), "mean_jit": a.mean(), "mean_aot": b.mean(),
                     "aot_over_jit": b.mean() / a.mean(), "cell_cv": g[metric].std() / g[metric].mean()})
    return pd.DataFrame(rows)


def load_capacity(results: Path, exp: str = "grid") -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted((results / "raw").glob("capacity__*.json"))
            if experiment_of(f.name[len("capacity__"):]) == exp]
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
    """Mean/std over repetitions of the VALID runs of each cell."""
    if "valid" in runs:
        runs = runs[runs.valid]
    cols = [c for c in METRICS if c in runs]
    g = runs.groupby(KEYS)[cols]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_reps"))
    s["j_per_output_token_cv"] = s["j_per_output_token_std"] / s["j_per_output_token_mean"]
    return s.reset_index()


def decode_split(summary: pd.DataFrame) -> pd.DataFrame:
    """Subtract measured prefill energy (same batch) from decode runs, propagating cell-mean SE."""
    dec = summary[summary.phase == "decode"].set_index(["gpu", "model", "precision", "batch"])
    pre = summary[summary.phase == "prefill"].set_index(["gpu", "model", "precision", "batch"])
    pre_cols = [c for c in ["j_per_request_mean", "j_per_request_std", "energy_j_mean", "n_requests_mean", "n_reps"]
                if c in pre.columns]
    j = dec.join(pre[pre_cols], rsuffix="_prefill", how="inner")
    if j.empty:
        return pd.DataFrame()
    e_dec = j["energy_j_mean"]
    n_req = j["n_requests_mean"]
    p_req = j["j_per_request_mean_prefill"]
    e_pre = n_req * p_req
    out_tok = j["output_tokens_mean"]
    share = e_pre / e_dec
    dec_only = (e_dec - e_pre) / out_tok

    # Propagate standard error of the mean across decode and prefill repetitions.
    if {"energy_j_std", "n_reps", "j_per_request_std_prefill", "n_reps_prefill"} <= set(j.columns):
        se_e_dec = j["energy_j_std"] / np.sqrt(j["n_reps"].clip(lower=1))
        se_p_req = j["j_per_request_std_prefill"] / np.sqrt(j["n_reps_prefill"].clip(lower=1))
        se_n_req = (j["n_requests_std"] / np.sqrt(j["n_reps"].clip(lower=1))) if "n_requests_std" in j else 0.0
        se_e_pre = np.sqrt((n_req * se_p_req) ** 2 + (p_req * se_n_req) ** 2)
        dec_only_se = np.sqrt(se_e_dec ** 2 + se_e_pre ** 2) / out_tok
        rel_pre = np.where(e_pre > 0, se_e_pre / e_pre, np.nan)
        rel_dec = np.where(e_dec > 0, se_e_dec / e_dec, np.nan)
        share_se = share * np.sqrt(rel_pre ** 2 + rel_dec ** 2)
    else:
        dec_only_se = pd.Series(np.nan, index=j.index)
        share_se = pd.Series(np.nan, index=j.index)

    out = pd.DataFrame({
        "j_per_output_token": j["j_per_output_token_mean"],
        "prefill_j_per_request": p_req,
        "prefill_share": share,
        "prefill_share_se": share_se,
        "decode_only_j_per_output_token": dec_only,
        "decode_only_j_per_output_token_se": dec_only_se,
    })
    return out.reset_index()


def _cell_rel_cv(row: pd.Series, metric: str) -> float:
    cv_col = f"{metric}_cv"
    if cv_col in row and pd.notna(row[cv_col]):
        return float(row[cv_col])
    std_col = f"{metric}_std"
    if std_col in row and pd.notna(row[std_col]) and pd.notna(row[metric]) and float(row[metric]) > 0:
        return float(row[std_col]) / float(row[metric])
    return float("nan")


def factor_ratios(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """For each factor: worst/best of `metric` across its levels, other factors fixed.

    Reports both single-run propagated relative uncertainty (`ratio_rel_uncertainty`, for backwards
    compatibility) and cell-mean relative standard error (`ratio_rel_se`) with a log-space
    Student-t 95% CI (`ratio_ci95_low`, `ratio_ci95_high`) using Welch-Satterthwaite df.
    """
    rows = []
    for f in FACTORS:
        others = ["model"] + [x for x in FACTORS if x != f]
        for key, grp in df.groupby(others):
            grp = grp.dropna(subset=[metric])
            if grp[f].nunique() < 2:
                continue
            best, worst = grp.loc[grp[metric].idxmin()], grp.loc[grp[metric].idxmax()]
            cv_b, cv_w = _cell_rel_cv(best, metric), _cell_rel_cv(worst, metric)
            unc = math.hypot(cv_b, cv_w)
            nb = float(best["n_reps"]) if "n_reps" in best and pd.notna(best["n_reps"]) else float("nan")
            nw = float(worst["n_reps"]) if "n_reps" in worst and pd.notna(worst["n_reps"]) else float("nan")
            sem_b = cv_b / math.sqrt(nb) if math.isfinite(cv_b) and math.isfinite(nb) and nb >= 1 else float("nan")
            sem_w = cv_w / math.sqrt(nw) if math.isfinite(cv_w) and math.isfinite(nw) and nw >= 1 else float("nan")
            rel_se = math.hypot(sem_b, sem_w) if math.isfinite(sem_b) and math.isfinite(sem_w) else float("nan")
            ratio = float(worst[metric]) / float(best[metric])
            ci_lo = ci_hi = float("nan")
            if math.isfinite(rel_se) and ratio > 0:
                v_b, v_w = sem_b ** 2, sem_w ** 2
                if nb > 1 and nw > 1 and (v_b + v_w) > 0:
                    denom = (v_b ** 2) / (nb - 1) + (v_w ** 2) / (nw - 1)
                    df_eff = ((v_b + v_w) ** 2) / denom if denom > 0 else float("nan")
                elif nb > 1 and nw > 1:
                    df_eff = (nb - 1) + (nw - 1)
                else:
                    df_eff = float("nan")
                tc = _t_crit_95(df_eff)
                if math.isfinite(tc):
                    ci_lo = ratio * math.exp(-tc * rel_se)
                    ci_hi = ratio * math.exp(tc * rel_se)
            rows.append({"factor": f, **dict(zip(others, key)), "levels": sorted(grp[f].unique().tolist()),
                         "best": best[f], "worst": worst[f], "best_value": float(best[metric]),
                         "worst_value": float(worst[metric]), "ratio_worst_over_best": ratio,
                         "ratio_rel_uncertainty": unc, "ratio_rel_se": rel_se,
                         "ratio_ci95_low": ci_lo, "ratio_ci95_high": ci_hi})
    return pd.DataFrame(rows)


def gpu_vs_anchor(df: pd.DataFrame, metric: str, anchor: str = ANCHOR_GPU) -> pd.DataFrame:
    """J/token on each GPU divided by J/token on the anchor GPU (same model, precision, batch)."""
    a = df[df.gpu == anchor].set_index(["model", "precision", "batch"])[metric]
    rows = []
    for _, r in df[df.gpu != anchor].iterrows():
        k = (r.model, r.precision, r.batch)
        if k in a.index and pd.notna(a[k]) and pd.notna(r[metric]):
            rows.append({"gpu": r.gpu, "model": r.model, "precision": r.precision, "batch": r.batch,
                         "j_gpu": r[metric], f"j_{anchor}": a[k], "ratio_gpu_over_anchor": r[metric] / a[k]})
    return pd.DataFrame(rows)


def ablation_kv(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """E5: INT4 weights with an 8-bit KV cache vs the same weights with a 16-bit KV cache."""
    d = summary[summary.phase == "decode"].set_index(["gpu", "model", "batch", "precision"])[f"{metric}_mean"]
    rows = []
    for (gpu, model, batch, prec), v in d.items():
        if prec != "int4-kv16":
            continue
        k8 = d.get((gpu, model, batch, "int4"))
        b16 = d.get((gpu, model, batch, "bf16"))
        rows.append({"gpu": gpu, "model": model, "batch": batch, "j_int4_kv16": v, "j_int4_kv8": k8, "j_bf16": b16,
                     "kv8_over_kv16": k8 / v if k8 else float("nan"),
                     "weights_effect_bf16_over_int4kv16": b16 / v if b16 else float("nan")})
    return pd.DataFrame(rows)


def load_boards(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "boards").glob("*.json")):
        d = json.loads(f.read_text())
        gpu = f.name.split("__")[0]
        rows.append({"gpu": gpu, "uuid": d.get("gpu", {}).get("uuid"), "file": f.name, "idle_w": d.get("idle_w"),
                     "busy_w": d.get("busy_w"), "mj_per_matmul": 1e3 * d.get("j_per_matmul", float("nan")),
                     "mj_per_matmul_idle_sub": 1e3 * d.get("j_per_matmul_idle_sub", float("nan")),
                     "matmul_ms": d.get("matmul_ms"), "busy_sm_clock_mhz": d.get("busy_mean_sm_clock_mhz"),
                     "trace_vs_counter": d.get("busy", {}).get("trace_vs_counter")})
    return pd.DataFrame(rows)


def load_sensor(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "sensor").glob("*/summary.json")):
        d = json.loads(f.read_text())
        up = d.get("update_period_s", {})
        sq = d.get("square_wave", [])
        worst_sq = max((r.get("trace_vs_counter") or 0 for r in sq), default=float("nan"))
        rows.append({"gpu": f.parent.name, "name": d.get("gpu", {}).get("name"),
                     "idle_w": d.get("idle", {}).get("mean_power_w"), "steady_w": d.get("steady", {}).get("mean_power_w"),
                     "steady_trace_vs_counter": d.get("steady", {}).get("trace_vs_counter"),
                     "steady_instant_vs_counter": d.get("steady", {}).get("trace_instant_vs_counter"),
                     "update_power_usage_ms": _ms(up.get("power_usage")), "update_power_instant_ms": _ms(up.get("power_instant")),
                     "update_energy_counter_ms": _ms(up.get("energy_counter")),
                     "step_rise_90_ms": _ms(d.get("step", {}).get("rise_90_s")), "step_fall_10_ms": _ms(d.get("step", {}).get("fall_10_s")),
                     "square_worst_trace_vs_counter": worst_sq})
    return pd.DataFrame(rows)


def _ms(x):
    try:
        return 1e3 * float(x)
    except (TypeError, ValueError):
        return float("nan")


def _shapley_log_values(v: dict[tuple[int, ...], float], n: int = 3) -> list[float]:
    phi = []
    for i in range(n):
        tot = 0.0
        for k in range(n):
            for S in itertools.combinations([j for j in range(n) if j != i], k):
                Si = tuple(sorted(S + (i,)))
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                tot += w * (v[Si] - v[S])
        phi.append(tot)
    return phi


def shapley(df: pd.DataFrame, metric: str, baseline=(ANCHOR_GPU, "bf16", 1),
            n_boot: int = 0, seed: int = 0, runs: pd.DataFrame | None = None,
            run_metric: str | None = None) -> pd.DataFrame:
    """Split log(J_target / J_baseline) among gpu, precision, batch (exact 3-player Shapley).

    When `n_boot > 0`, computes 95% confidence intervals and standard errors for factor shares,
    factor multipliers, and total ratio by:
      - nonparametric bootstrap over individual repetitions in each of the 8 corners if `runs`
        (raw valid per-repetition rows) is passed, else
      - log-normal Monte Carlo sampling of cell means using each cell's relative SE (`cv / sqrt(n_reps)`).
    """
    rows = []
    n = len(FACTORS)
    rng = np.random.default_rng(seed) if n_boot > 0 else None
    raw_col = run_metric or metric

    # Pre-index per-repetition observations if raw runs were provided.
    rep_map: dict[tuple, np.ndarray] = {}
    if runs is not None and not runs.empty and raw_col in runs:
        rd = runs[runs.valid] if "valid" in runs else runs
        if "phase" in rd:
            rd = rd[rd.phase == "decode"]
        for k, g in rd.groupby(["model", "gpu", "precision", "batch"]):
            arr = pd.to_numeric(g[raw_col], errors="coerce").dropna().to_numpy(dtype=float)
            arr = arr[arr > 0]
            if len(arr):
                rep_map[k] = arr

    subsets = [S for k in range(n + 1) for S in itertools.combinations(range(n), k)]

    for model, grp in df.groupby("model"):
        val = {(r.gpu, r.precision, r.batch): float(r[metric]) for _, r in grp.iterrows() if pd.notna(r[metric])}
        sem_map = {}
        for _, r in grp.iterrows():
            if pd.isna(r[metric]):
                continue
            cv = _cell_rel_cv(r, metric)
            nr = float(r["n_reps"]) if "n_reps" in r and pd.notna(r["n_reps"]) else float("nan")
            sem_map[(r.gpu, r.precision, r.batch)] = cv / math.sqrt(nr) if math.isfinite(cv) and math.isfinite(nr) and nr >= 1 else float("nan")
        if baseline not in val:
            continue
        for target in val:
            if any(t == b for t, b in zip(target, baseline)):
                continue

            def cfg(S):
                return tuple(target[i] if i in S else baseline[i] for i in range(n))

            corners = {S: cfg(S) for S in subsets}
            if not all(c in val for c in corners.values()):
                continue
            v = {S: math.log(val[c]) for S, c in corners.items()}
            phi = _shapley_log_values(v, n)
            tot_phi = sum(phi)
            row = {"model": model, "baseline": baseline, "target": target,
                   "j_baseline": val[baseline], "j_target": val[target],
                   "total_ratio": val[baseline] / val[target],
                   **{f"{FACTORS[i]}_factor": math.exp(-phi[i]) for i in range(n)},
                   **{f"{FACTORS[i]}_share_of_log": phi[i] / tot_phi if tot_phi else float("nan")
                      for i in range(n)}}

            if n_boot > 0 and rng is not None:
                # Sample log(J) for each of the 8 corners: shape (n_boot,)
                corner_logs: dict[tuple[int, ...], np.ndarray] = {}
                can_boot = True
                for S, c in corners.items():
                    rk = (model, *c)
                    if rk in rep_map and len(rep_map[rk]) >= 2:
                        arr = rep_map[rk]
                        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
                        corner_logs[S] = np.log(arr[idx].mean(axis=1))
                    elif math.isfinite(sem_map.get(c, float("nan"))):
                        corner_logs[S] = math.log(val[c]) + rng.normal(0.0, sem_map[c], size=n_boot)
                    else:
                        can_boot = False
                        break
                if can_boot:
                    b_phis = []
                    for i in range(n):
                        tot_i = np.zeros(n_boot, dtype=float)
                        for k in range(n):
                            for S in itertools.combinations([j for j in range(n) if j != i], k):
                                Si = tuple(sorted(S + (i,)))
                                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                                tot_i += w * (corner_logs[Si] - corner_logs[S])
                        b_phis.append(tot_i)
                    b_tot = b_phis[0] + b_phis[1] + b_phis[2]
                    b_ratio = np.exp(-b_tot)
                    row["total_ratio_ci95_low"] = float(np.percentile(b_ratio, 2.5))
                    row["total_ratio_ci95_high"] = float(np.percentile(b_ratio, 97.5))
                    for i, fname in enumerate(FACTORS):
                        b_fac = np.exp(-b_phis[i])
                        b_sh = np.where(b_tot != 0, b_phis[i] / b_tot, np.nan)
                        row[f"{fname}_factor_ci95_low"] = float(np.percentile(b_fac, 2.5))
                        row[f"{fname}_factor_ci95_high"] = float(np.percentile(b_fac, 97.5))
                        row[f"{fname}_share_se"] = float(np.nanstd(b_sh, ddof=1))
                        row[f"{fname}_share_ci95_low"] = float(np.nanpercentile(b_sh, 2.5))
                        row[f"{fname}_share_ci95_high"] = float(np.nanpercentile(b_sh, 97.5))
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values("total_ratio", ascending=False) if not out.empty else out


def shapley_baseline_sensitivity(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Check how Shapley factor shares vary across every possible baseline corner in the grid.

    For each (model, baseline) corner, evaluates exact Shapley splits to all targets differing on
    all 3 factors (and with total_ratio > 1, i.e., energy-reducing transitions) and summarizes the
    median and range of each factor's share.
    """
    rows = []
    for model, grp in df.groupby("model"):
        corners = sorted({(r.gpu, r.precision, r.batch) for _, r in grp.dropna(subset=[metric]).iterrows()})
        for base in corners:
            sh = shapley(grp, metric, baseline=base)
            if sh.empty:
                continue
            red = sh[sh.total_ratio > 1.0]
            if red.empty:
                continue
            rec = {"model": model, "baseline": f"{base[0]}:{base[1]}:b{base[2]}", "n_targets": len(red),
                   "max_total_ratio": float(red.total_ratio.max())}
            for f in FACTORS:
                s = red[f"{f}_share_of_log"]
                rec[f"{f}_share_median"] = float(s.median())
                rec[f"{f}_share_min"] = float(s.min())
                rec[f"{f}_share_max"] = float(s.max())
            rows.append(rec)
    out = pd.DataFrame(rows)
    return out.sort_values(["model", "max_total_ratio"], ascending=[True, False]) if not out.empty else out


def _ordered_categoricals(d: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Convert factorial columns to deterministically ordered Categoricals so reference levels
    are unambiguous (numeric order for batch, anchor-first for GPU, bf16->fp8->int4 for precision)."""
    out = d.copy()
    refs: dict[str, str] = {}
    prec_rank = {"bf16": 0, "fp8": 1, "int4": 2, "int4-kv16": 3, "bf16-mem24": 4}
    orders = {
        "model": sorted(out["model"].astype(str).unique()),
        "gpu": sorted(out["gpu"].astype(str).unique(), key=lambda g: (g != ANCHOR_GPU, g)),
        "precision": sorted(out["precision"].astype(str).unique(), key=lambda p: (prec_rank.get(p, 99), p)),
        "batch": [str(b) for b in sorted(pd.to_numeric(out["batch"], errors="coerce").dropna().unique(), key=float)]
        if pd.to_numeric(out["batch"], errors="coerce").notna().all()
        else sorted(out["batch"].astype(str).unique()),
    }
    for c, cats in orders.items():
        if c == "batch" and pd.to_numeric(out[c], errors="coerce").notna().all():
            # Normalize e.g. 1.0 -> "1" when integral
            vals = pd.to_numeric(out[c]).map(lambda v: str(int(v)) if float(v).is_integer() else str(v))
            cats = [str(int(float(v))) if float(v).is_integer() else str(v) for v in cats]
            out[c] = pd.Categorical(vals, categories=cats, ordered=True)
        else:
            out[c] = pd.Categorical(out[c].astype(str), categories=cats, ordered=True)
        refs[c] = cats[0]
    return out, refs


def main_effects(df: pd.DataFrame, metric: str, batches: list[int] | None = None) -> tuple[pd.DataFrame, float]:
    d = df.dropna(subset=[metric])
    if batches:
        d = d[d.batch.isin(batches)]
    cols = ["model", "gpu", "precision", "batch"]
    d = d[[*cols, metric]].copy()
    if len(d) < 4:
        return pd.DataFrame(), float("nan")
    d, refs = _ordered_categoricals(d)
    X = pd.get_dummies(d[cols], drop_first=True, dtype=float)
    X.insert(0, "intercept", 1.0)
    y = np.log(d[metric].to_numpy(dtype=float))
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    pred = X.to_numpy() @ beta
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum() if len(y) > 1 else float("nan")
    rows = [{"term": t, "multiplier_vs_reference": math.exp(b)} for t, b in zip(X.columns, beta)]
    out = pd.DataFrame(rows)
    out.attrs["reference_levels"] = refs
    return out, r2


def anova_interactions(df: pd.DataFrame, metric: str, batches: list[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Hierarchical log-linear ANOVA with main effects and 2-way lever interactions.

    Fits log(metric) ~ model + gpu + precision + batch + gpu:precision + precision:batch + gpu:batch
    and reports Type-III (drop-one) sum of squares, degrees of freedom, eta^2 (share of total log
    variance), partial eta^2, and F-statistic for every term.
    """
    d = df.dropna(subset=[metric])
    if batches:
        d = d[d.batch.isin(batches)]
    cols = ["model", "gpu", "precision", "batch"]
    d = d[[*cols, metric]].copy()
    if len(d) < 6:
        return pd.DataFrame(), {}
    d, refs = _ordered_categoricals(d)
    y = np.log(d[metric].to_numpy(dtype=float))
    ss_total = float(((y - y.mean()) ** 2).sum())
    if ss_total <= 0:
        return pd.DataFrame(), {}

    # Build explicit design blocks (drop-first dummy matrix per factor and Kronecker products for 2-way terms).
    blocks: dict[str, np.ndarray] = {}
    for c in cols:
        if len(d[c].cat.categories) > 1:
            blocks[c] = pd.get_dummies(d[c], drop_first=True, dtype=float).to_numpy()
    inter_pairs = [("gpu", "precision"), ("precision", "batch"), ("gpu", "batch")]
    for a, b in inter_pairs:
        if a in blocks and b in blocks:
            A, B = blocks[a], blocks[b]
            blocks[f"{a}:{b}"] = np.hstack([A[:, [i]] * B for i in range(A.shape[1])])

    def _rss(names: list[str]) -> tuple[float, int]:
        mats = [np.ones((len(y), 1), dtype=float)] + [blocks[nm] for nm in names if nm in blocks]
        X = np.hstack(mats)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(((y - X @ beta) ** 2).sum())
        rank = int(np.linalg.matrix_rank(X))
        return rss, rank

    main_names = [c for c in cols if c in blocks]
    inter_names = [f"{a}:{b}" for a, b in inter_pairs if f"{a}:{b}" in blocks]
    all_names = main_names + inter_names

    rss_main, rank_main = _rss(main_names)
    rss_full, rank_full = _rss(all_names)
    df_resid = len(y) - rank_full
    ms_resid = rss_full / df_resid if df_resid > 0 else float("nan")

    rows = []
    # Main effects: drop from main-effects model (and also from full model for completeness; Type-II/III).
    # For main effects in a balanced factorial design with interactions, Type-II SS (drop main effect from
    # main-effects model without its higher-order interactions) is exact and interpretable; for 2-way
    # interactions, drop from full model (identical to Type-II and Type-III).
    for nm in main_names:
        rss_without, rank_without = _rss([m for m in main_names if m != nm])
        ss = max(0.0, rss_without - rss_main)
        df_term = max(1, rank_main - rank_without)
        eta_sq = ss / ss_total
        partial_eta_sq = ss / (ss + rss_full) if (ss + rss_full) > 0 else float("nan")
        f_stat = (ss / df_term) / ms_resid if math.isfinite(ms_resid) and ms_resid > 0 else float("nan")
        rows.append({"term": nm, "kind": "main", "df": df_term, "ss": ss, "eta_sq": eta_sq,
                     "partial_eta_sq": partial_eta_sq, "f_stat": f_stat})
    for nm in inter_names:
        rss_without, rank_without = _rss([m for m in all_names if m != nm])
        ss = max(0.0, rss_without - rss_full)
        df_term = max(1, rank_full - rank_without)
        eta_sq = ss / ss_total
        partial_eta_sq = ss / (ss + rss_full) if (ss + rss_full) > 0 else float("nan")
        f_stat = (ss / df_term) / ms_resid if math.isfinite(ms_resid) and ms_resid > 0 else float("nan")
        rows.append({"term": nm, "kind": "interaction", "df": df_term, "ss": ss, "eta_sq": eta_sq,
                     "partial_eta_sq": partial_eta_sq, "f_stat": f_stat})
    rows.append({"term": "residual", "kind": "residual", "df": df_resid, "ss": rss_full,
                 "eta_sq": rss_full / ss_total, "partial_eta_sq": float("nan"), "f_stat": float("nan")})

    stats = {
        "n_obs": len(y),
        "ss_total": ss_total,
        "r2_main": 1.0 - rss_main / ss_total,
        "r2_interactions": 1.0 - rss_full / ss_total,
        "delta_r2_interactions": (rss_main - rss_full) / ss_total,
        "df_resid": df_resid,
        "reference_levels": refs,
    }
    return pd.DataFrame(rows), stats


def edp_summary(summary: pd.DataFrame, metric: str = "j_per_output_token") -> pd.DataFrame:
    """Energy-Delay Product (EDP = J/token * TPOT, in J*s/token) per decode cell.

    Identifies both the EDP-optimal and minimum-energy (precision, batch) per (gpu, model)
    and propagates cell-mean SE when `*_std` and `n_reps` are present.
    """
    j_col = f"{metric}_mean"
    t_col = "tpot_mean_s_mean"
    d = summary[summary.phase == "decode"].copy() if "phase" in summary else summary.copy()
    if d.empty or j_col not in d or t_col not in d:
        return pd.DataFrame()
    d = d.dropna(subset=[j_col, t_col]).copy()
    if d.empty:
        return pd.DataFrame()
    d["edp_j_s"] = d[j_col] * d[t_col]
    j_std_col, t_std_col = f"{metric}_std", "tpot_mean_s_std"
    if {j_std_col, t_std_col, "n_reps"} <= set(d.columns):
        n_sq = np.sqrt(d["n_reps"].clip(lower=1))
        rel_j = (d[j_std_col] / n_sq) / d[j_col]
        rel_t = (d[t_std_col] / n_sq) / d[t_col]
        d["edp_j_s_se"] = d["edp_j_s"] * np.sqrt(rel_j ** 2 + rel_t ** 2)
    else:
        d["edp_j_s_se"] = np.nan

    parts = []
    for _, grp in d.groupby(["gpu", "model"], sort=False):
        g = grp.copy()
        min_edp = g["edp_j_s"].min()
        min_j = g[j_col].min()
        g["edp_over_best"] = g["edp_j_s"] / min_edp
        g["is_edp_best"] = g["edp_j_s"] == min_edp
        g["is_energy_best"] = g[j_col] == min_j
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    keep = [c for c in ["gpu", "model", "precision", "batch", "n_reps", j_col, t_col,
                        "edp_j_s", "edp_j_s_se", "edp_over_best", "is_edp_best", "is_energy_best"] if c in out]
    return out[keep].sort_values(["gpu", "model", "edp_j_s"]).reset_index(drop=True)


# ------------------------------------------------------------------ plots

# Reference palette slots 1-3 (validated all-pairs, light); markers are the secondary encoding.
PREC_COLORS = {"bf16": "#2a78d6", "fp8": "#eb6834", "int4": "#1baf7a", "int4-kv16": "#6250d6", "bf16-mem24": "#e87ba4"}
PREC_MARKERS = {"bf16": "o", "fp8": "s", "int4": "^", "int4-kv16": "v", "bf16-mem24": "D"}
# GPU identity (categorical slots 7, 8, 4, 6 of the reference palette, validated in this order; markers as 2nd encoding)
GPU_COLORS = {"a6000": "#6250d6", "l40s": "#e34948", "l40": "#eda100", "rtxpro6000": "#008300"}
GPU_MARKERS = {"a6000": "o", "l40s": "s", "l40": "D", "rtxpro6000": "^"}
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


def plot_vs_batch(summary: pd.DataFrame, metric: str, ylabel: str, path: Path, logy=True, annotate_regimes: bool = False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    d = summary[(summary.phase == "decode") & summary.precision.isin(GRID_PRECISIONS) & summary.batch.isin(GRID_BATCHES)]
    if d.empty:
        return
    models = sorted(d.model.unique())
    gpus = sorted(d.gpu.unique(), key=lambda g: (g != ANCHOR_GPU, g))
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
                            lw=2, marker=PREC_MARKERS.get(prec, "o"), ms=5, capsize=2, label=prec)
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
            if annotate_regimes and logy:
                # Visual regime shading: memory-bandwidth-bound power-law decay vs.
                # flattening as arithmetic intensity approaches the compute ridge point.
                ax.axvspan(0.85, 16, color="#e8f0f8", alpha=0.35, zorder=0)
                ax.axvspan(16, 85, color="#fdeddc", alpha=0.45, zorder=0)
                ax.axvline(16, color="#8a8a85", ls="--", lw=0.9, alpha=0.65, zorder=1)
                bf16_b1 = d[(d.model == m) & (d.gpu == g) & (d.precision == "bf16") & (d.batch == 1)]
                if not bf16_b1.empty:
                    y0 = float(bf16_b1[f"{metric}_mean"].iloc[0]) * 1.25
                    rx = [1, 4, 16, 28, 64]
                    ry = [y0 / x for x in rx]
                    ax.plot(rx, ry, color="#7a7a75", ls=":", lw=1.0, alpha=0.75, zorder=2)
                    if i == 0 and j == 0:
                        ax.text(2.2, y0 / 2.2 * 1.12, r"$\propto 1/B$", fontsize=7, color="#555550",
                                rotation=-32, ha="left", va="bottom")
                if i == 0:
                    ax.text(1.08, 0.14, "Memory-bound\n(steep decay)", fontsize=6.6, color="#2b4c7e",
                            ha="left", va="bottom", linespacing=1.15)
                    ax.text(78, 7.2, "Approaching ridge /\ncompute-bound", fontsize=6.6, color="#8c4a16",
                            ha="right", va="top", linespacing=1.15)
            ax.set_xscale("log", base=2)
            ax.set_xlim(0.85, 85)
            xs = sorted(d.batch.unique())
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.minorticks_off()
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{m} · {GPU_LABEL.get(g, g)}", fontsize=9, color=INK)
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
    """J/token vs TPOT, one panel per GPU; colour = precision, marker/line style = model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    d = summary[(summary.phase == "decode") & summary.precision.isin(GRID_PRECISIONS) & summary.batch.isin(GRID_BATCHES)]
    if d.empty or "tpot_mean_s_mean" not in d:
        return
    gpus = sorted(d.gpu.unique(), key=lambda g: (g != ANCHOR_GPU, g))
    fig, axes = plt.subplots(1, len(gpus), figsize=(3.4 * len(gpus), 2.9), sharey=True, squeeze=False,
                             facecolor="#fcfcfb")
    styles = {m: (mk, ls) for m, mk, ls in zip(sorted(d.model.unique()), ["o", "s"], ["-", "--"])}
    for j, g in enumerate(gpus):
        ax = axes[0][j]
        _style(ax)
        for (prec, model), sub in d[d.gpu == g].groupby(["precision", "model"]):
            sub = sub.sort_values("batch")
            mk, ls = styles[model]
            ax.plot(sub.tpot_mean_s_mean * 1e3, sub.j_per_output_token_mean, color=PREC_COLORS.get(prec, INK2),
                    lw=1.8, ls=ls, marker=mk, ms=4, label=f"{prec} · {model}")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mt.LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_xlabel("time per output token (ms)", fontsize=8, color=INK2)
        ax.set_title(GPU_LABEL.get(g, g), fontsize=9, color=INK)
    axes[0][0].set_ylabel("J per output token", fontsize=8, color=INK2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_agreement(runs: pd.DataFrame, path: Path, tol: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "trace_vs_counter" not in runs or runs.trace_vs_counter.dropna().empty:
        return
    fig, ax = plt.subplots(figsize=(4.5, 2.8), facecolor="#fcfcfb")
    _style(ax)
    bins = np.linspace(0, max(tol * 100, runs.trace_vs_counter.max() * 100), 51)
    for g in sorted(runs.gpu.dropna().unique(), key=lambda x: (x != ANCHOR_GPU, x)):
        sub = runs[runs.gpu == g]
        ax.hist(sub.trace_vs_counter * 100, bins=bins, histtype="step", color=GPU_COLORS.get(g, INK2), lw=1.6,
                label=f"{GPU_LABEL.get(g, g)} ({len(sub)} runs)")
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


def plot_factor_summary(fr: pd.DataFrame, path: Path):
    """Median and range of the worst/best J/token ratio per factor (log x), one row per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if fr.empty:
        return
    order = ["batch", "precision", "gpu"]
    models = sorted(fr.model.unique())
    fig, ax = plt.subplots(figsize=(5.2, 0.9 + 0.55 * len(order) * len(models)), facecolor="#fcfcfb")
    _style(ax)
    y, ticks = 0, []
    for f in order:
        for m in models:
            v = fr[(fr.factor == f) & (fr.model == m)].ratio_worst_over_best
            if v.empty:
                continue
            ax.plot([v.min(), v.max()], [y, y], color=INK2, lw=2, solid_capstyle="round")
            ax.plot(v.median(), y, "o", color="#2a78d6", ms=8, mec="#fcfcfb", mew=2)
            ax.annotate(f"{v.median():.1f}x", (v.max(), y), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=INK, va="center")
            ticks.append((y, f"{f} · {m}"))
            y += 1
        y += 0.5
    ax.set_xscale("log")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.invert_yaxis()
    ax.set_xlabel("J/token, worst ÷ best setting (others fixed); dot = median, bar = range", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--metric", default="j_per_output_token",
                    help="J/token variant for Q1 (j_per_output_token | j_per_output_token_idle_sub)")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="bootstrap resamples for Shapley 95%% CIs (0 to disable)")
    ap.add_argument("--from-csv", action="store_true",
                    help="recompute Q1 tables (uncertainty, Shapley CIs, ANOVA, EDP) from committed runs.csv / summary.csv")
    a = ap.parse_args(argv)
    res = Path(a.results)
    out = res / "analysis"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    if a.from_csv:
        runs_p, summ_p = out / "runs.csv", out / "summary.csv"
        if not runs_p.exists() and not summ_p.exists():
            print(f"no runs.csv or summary.csv in {out}")
            return
        runs = pd.read_csv(runs_p) if runs_p.exists() else pd.DataFrame()
        if not runs.empty:
            if "j_per_output_token" in runs and "tpot_mean_s" in runs:
                runs["edp_j_s"] = pd.to_numeric(runs["j_per_output_token"], errors="coerce") * pd.to_numeric(runs["tpot_mean_s"], errors="coerce")
            runs = compute_validity(runs, tolerance=a.tolerance)
            summ = summarize(runs)
        else:
            summ = pd.read_csv(summ_p)
        split = decode_split(summ)
        split.to_csv(out / "decode_split.csv", index=False)
        dec_all = summ[summ.phase == "decode"].rename(columns={f"{a.metric}_mean": "J", f"{a.metric}_std": "J_std", f"{a.metric}_cv": "J_cv"})
        dec = dec_all[dec_all.precision.isin(GRID_PRECISIONS) & dec_all.batch.isin(GRID_BATCHES)]
        fr = factor_ratios(dec, "J")
        fr.to_csv(out / "factor_ratios.csv", index=False)
        sh = shapley(dec, "J", n_boot=a.n_boot, runs=runs if not runs.empty else None, run_metric=a.metric)
        sh.to_csv(out / "shapley.csv", index=False)
        sh_sens = shapley_baseline_sensitivity(dec, "J")
        sh_sens.to_csv(out / "shapley_sensitivity.csv", index=False)
        me, r2 = main_effects(dec, "J", GRID_BATCHES)
        me.to_csv(out / "main_effects.csv", index=False)
        anova_df, anova_stats = anova_interactions(dec, "J", GRID_BATCHES)
        anova_df.to_csv(out / "anova_interactions.csv", index=False)
        edp = edp_summary(summ, a.metric)
        edp.to_csv(out / "edp.csv", index=False)
        print(f"reanalyzed from CSV in {out}: R2_main={r2:.4f}, R2_inter={anova_stats.get('r2_interactions', float('nan')):.4f}, "
              f"factor_ratios={len(fr)}, shapley={len(sh)}, edp={len(edp)}")
        return

    all_runs = load_runs(res)
    if all_runs.empty:
        print(f"no runs in {res}/raw")
        return
    # Q1 (this module) uses the main grid; extensions E7-E11 are analysed by jpt.extensions
    from . import extensions

    runs = all_runs[all_runs.exp == "grid"]
    runs = runs.drop(columns=[c for c in runs if runs[c].isna().all() and all_runs[c].notna().any()])
    if runs.empty:
        print(f"no main-grid runs in {res}/raw")
        extensions.run(all_runs, res, out, a.metric)
        return
    runs.to_csv(out / "runs.csv", index=False)
    summ = summarize(runs)
    summ.to_csv(out / "summary.csv", index=False)
    split = decode_split(summ)
    split.to_csv(out / "decode_split.csv", index=False)
    cap = load_capacity(res)
    cap.to_csv(out / "capacity.csv", index=False)

    # Q1 uses the main grid only: 3 precisions x 5 batches (capacity points and ablations separate)
    dec_all = summ[summ.phase == "decode"].rename(columns={f"{a.metric}_mean": "J", f"{a.metric}_std": "J_std", f"{a.metric}_cv": "J_cv"})
    dec = dec_all[dec_all.precision.isin(GRID_PRECISIONS) & dec_all.batch.isin(GRID_BATCHES)]
    fr = factor_ratios(dec, "J")
    fr.to_csv(out / "factor_ratios.csv", index=False)
    sh = shapley(dec, "J", n_boot=a.n_boot, runs=runs, run_metric=a.metric)
    sh.to_csv(out / "shapley.csv", index=False)
    sh_sens = shapley_baseline_sensitivity(dec, "J")
    sh_sens.to_csv(out / "shapley_sensitivity.csv", index=False)
    me, r2 = main_effects(dec, "J", GRID_BATCHES)
    me.to_csv(out / "main_effects.csv", index=False)
    anova_df, anova_stats = anova_interactions(dec, "J", GRID_BATCHES)
    anova_df.to_csv(out / "anova_interactions.csv", index=False)
    edp = edp_summary(summ, a.metric)
    edp.to_csv(out / "edp.csv", index=False)
    gva = gpu_vs_anchor(dec, "J")
    gva.to_csv(out / "gpu_vs_anchor.csv", index=False)
    abl = ablation_kv(summ, a.metric)
    abl.to_csv(out / "ablation_kv.csv", index=False)
    boards = load_boards(res)
    boards.to_csv(out / "boards.csv", index=False)
    sensor = load_sensor(res)
    sensor.to_csv(out / "sensor.csv", index=False)
    acc = load_accuracy(res)
    acc.to_csv(out / "accuracy.csv", index=False)
    kbc = kernel_build_check(runs, a.metric)
    kbc.to_csv(out / "kernel_build_check.csv", index=False)

    check_cols = [c for c in ["run_id", "gpu_uuid", "host", "valid", "duration_s", "trace_vs_counter",
                              "trace_instant_vs_counter", "zeus_vs_counter", "zeus_ok", "agreement_ok",
                              "all_requests_ok", "effective_concurrency", "concurrency_ok", "batch",
                              "vllm_running_mean", "vllm_waiting_max", "vllm_preemptions", "no_preemptions",
                              "vllm_prefix_cache_hits", "no_prefix_hits", "short_run", "max_temp_c"] if c in runs]
    checks = runs[check_cols]
    checks.to_csv(out / "checks.csv", index=False)

    plot_vs_batch(summ, a.metric, "J per output token", out / "figures" / "j_per_token_vs_batch.png", annotate_regimes=True)
    plot_vs_batch(summ, "mean_power_w", "mean GPU power (W)", out / "figures" / "power_vs_batch.png", logy=False)
    plot_vs_batch(summ, "output_tok_per_s", "output tokens / s", out / "figures" / "throughput_vs_batch.png")
    plot_tradeoff(summ, out / "figures" / "energy_latency_tradeoff.png")
    plot_agreement(runs, out / "figures" / "trace_vs_counter.png", a.tolerance)
    plot_factor_summary(fr, out / "figures" / "factor_summary.png")

    fsum = (fr.groupby(["factor", "model"])["ratio_worst_over_best"]
            .agg(["count", "median", "min", "max"]).reset_index()) if not fr.empty else pd.DataFrame()
    gsum = (gva.groupby(["gpu", "precision"])["ratio_gpu_over_anchor"].agg(["count", "median", "min", "max"])
            .reset_index()) if not gva.empty else pd.DataFrame()
    excluded = runs[~runs.valid] if "valid" in runs else runs.iloc[0:0]
    dec_runs = runs[(runs.phase == "decode") & runs.valid] if "valid" in runs else runs
    low_conc = dec_runs[dec_runs.effective_concurrency < 0.9 * dec_runs.batch] if not dec_runs.empty else dec_runs
    tbl = dec_all[["gpu", "model", "precision", "batch", "n_reps", "J", f"{a.metric}_std", "J_cv",
                   "output_tok_per_s_mean", "mean_power_w_mean", "tpot_mean_s_mean"]]
    report = [
        "# Joules per token — analysis report\n",
        f"Runs: {len(runs)} ({int(runs.valid.sum()) if 'valid' in runs else len(runs)} valid) | metric: `{a.metric}` | "
        f"GPUs: {sorted(runs.gpu.unique().tolist())} | vLLM: {sorted(runs.vllm_version.dropna().unique().tolist())} | "
        f"harness commits: {sorted(runs.git_commit.dropna().str[:7].unique().tolist()) if 'git_commit' in runs else []}\n",
        f"Validity: trace vs counter within {a.tolerance:.0%}, all requests exact, window >= min duration. "
        f"Excluded runs: {len(excluded)}. Decode runs with effective concurrency < 0.9 x batch: {len(low_conc)}.\n",
        _md(excluded[[c for c in ["run_id", "trace_vs_counter", "all_requests_ok", "short_run"] if c in excluded]]) if len(excluded) else "",
        "## Q1 — factor ratios (worst / best J/token, other factors fixed)\n", _md(fsum),
        "Full table with per-cell propagated uncertainty: `factor_ratios.csv`.\n",
        f"## Q1 — GPU vs {GPU_LABEL[ANCHOR_GPU]} (same model, precision, batch)\n", _md(gsum),
        f"## Q1 — Shapley split, baseline {GPU_LABEL[ANCHOR_GPU]} · BF16 · batch 1 → target\n",
        "`*_factor` = multiplicative J/token reduction attributed to that factor; their product equals "
        "`total_ratio`. Only targets whose 8 corner configurations were all measured appear.\n",
        _md(sh.head(16)[[c for c in sh.columns if c != "baseline"]] if not sh.empty else sh),
        f"## Q1 — main-effects log-linear fit (R² = {r2:.3f})\n", _md(me),
        f"## Q1 — 2-way interaction ANOVA (R² main = {anova_stats.get('r2_main', float('nan')):.4f} → "
        f"with interactions = {anova_stats.get('r2_interactions', float('nan')):.4f})\n", _md(anova_df),
        "## Q1 — Shapley baseline sensitivity (across all valid baseline corners)\n", _md(sh_sens.head(12)),
        "## Q1 — Energy-Delay Product (EDP = J/token × TPOT, best per GPU × model)\n",
        _md(edp[edp.is_edp_best | edp.is_energy_best] if not edp.empty else edp),
        "## E5 — INT4 with 8-bit vs 16-bit KV cache\n", _md(abl),
        "## FlashInfer build check (A6000 INT4: node-JIT vs AOT kernels, same version)\n", _md(kbc),
        "## Batch limits from KV-cache capacity\n", _md(cap),
        "## Decode-phase table\n", _md(tbl),
        "## Prefill / decode split\n", _md(split),
        "## Sensor characterisation (E0)\n", _md(sensor),
        "## Board fingerprints (per job)\n", _md(boards.drop(columns=["file"]) if not boards.empty else boards),
        "## Accuracy\n", _md(acc.pivot_table(index=["model", "precision", "gpu"], columns=["task", "metric"],
                                              values="value").reset_index() if not acc.empty else acc),
        "## Figures\n",
        *[f"![{p.stem}](figures/{p.name})\n" for p in sorted((out / "figures").glob("*.png"))],
    ]
    (out / "report.md").write_text("\n".join(report))
    print(f"wrote {out}/report.md ({len(runs)} runs, {len(excluded)} excluded)")
    extensions.run(all_runs, res, out, a.metric)
    from . import power_dynamics  # steps/ramps/swings from the traces -> results/analysis/power

    power_dynamics.run(res, out / "power", runs=all_runs)
    from . import appendix  # app_*.png from the tables written above (+ results/sensor, results/boards)

    appendix.run(res, out)


if __name__ == "__main__":
    main()
