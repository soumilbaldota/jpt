"""Q2: normalise published figures to J/token and place them next to our closest run.

    python -m jpt.published normalize [--csv literature/published_figures.csv]
    python -m jpt.published compare   [--all]   # default: only status == verified
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RESULTS, ROOT

CSV = ROOT / "literature" / "published_figures.csv"

UNIT_TO_J = {"j/token": 1.0, "mj/token": 1e-3, "uj/token": 1e-6, "µj/token": 1e-6,
             "kj/token": 1e3, "wh/token": 3600.0}


def _num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def normalize_row(r: dict) -> tuple[float | None, str]:
    unit = str(r.get("reported_unit") or "").strip().lower().replace(" ", "")
    val = _num(r.get("reported_value"))
    if val is not None and unit in UNIT_TO_J:
        return val * UNIT_TO_J[unit], f"{unit} -> J/token"
    if val is not None and unit in ("tokens/j", "token/j", "tok/j"):
        return 1.0 / val, "1 / (tokens/J)"
    if val is not None and unit in ("wh/query", "wh/prompt", "j/query", "j/prompt"):
        tpq = _num(r.get("tokens_per_query"))
        if tpq:
            j = val * (3600.0 if unit.startswith("wh") else 1.0)
            return j / tpq, f"{unit} / {tpq:g} tokens per query (assumed tokens count stated in row)"
        return None, f"{unit}: needs tokens_per_query"
    p, tps = _num(r.get("reported_power_w")), _num(r.get("reported_tok_per_s"))
    if p and tps:
        return p / tps, "power_w / tok_per_s"
    return None, "not convertible (record as context only)"


def cmd_normalize(path: Path):
    df = pd.read_csv(path, dtype=str)
    for i, r in df.iterrows():
        j, note = normalize_row(r.to_dict())
        df.at[i, "j_per_token"] = "" if j is None else f"{j:.6g}"
        df.at[i, "normalization_note"] = note
    df.to_csv(path, index=False)
    print(df[["id", "system", "reported_value", "reported_unit", "j_per_token", "normalization_note"]].to_string())


PREC_BITS = {"bf16": (16, 16), "fp8": (8, 16), "int4": (4, 8), "int4-kv16": (4, 16)}
MODEL_PARAMS_B = {
    "qwen2.5-0.5b": 0.49,
    "qwen2.5-1.5b": 1.54,
    "qwen2.5-3b": 3.09,
    "llama-3-8b": 8.03,
    "granite-3.3-8b": 8.17,
    "qwen3-30b-a3b": 3.30,
}


def closest_cell(pub: dict, ours: pd.DataFrame) -> tuple[pd.Series | None, list[str]]:
    """Closest of our decode cells on ONE GPU: exact model match first, otherwise closest
    parameter-size class (e.g., 3B published -> Qwen2.5-3B from E12 when available), then
    closest weight bits (KV bits break ties between INT4 variants), then nearest batch on a
    log scale."""
    if ours.empty:
        return None, ["no measured runs"]
    d = ours[ours.precision.isin(PREC_BITS)].copy()
    if d.empty:
        return None, ["no comparable precision"]
    d["wbits"] = d.precision.map(lambda p: PREC_BITS[p][0])
    d["kvbits"] = d.precision.map(lambda p: PREC_BITS[p][1])
    if "params_b" not in d:
        d["params_b"] = d.model.map(MODEL_PARAMS_B)
    wb, kv, b = _num(pub.get("weight_bits")), _num(pub.get("kv_bits")), _num(pub.get("batch"))
    pub_params = _num(pub.get("params_b"))
    pmodel = str(pub.get("model") or "").lower()
    # Avoid matching e.g. "granite-8b" substring inside a 3B row that merely notes "Granite-8B-Code-Base structure".
    d["same_model"] = d.model.map(lambda m: m in pmodel and (
        pub_params is None or pd.isna(MODEL_PARAMS_B.get(m)) or abs(math.log2(MODEL_PARAMS_B[m] / pub_params)) < 0.35
    ))
    if pub_params and d["params_b"].notna().any():
        size_pen = d["params_b"].map(
            lambda p: abs(math.log2(p / pub_params)) * 50.0 if pd.notna(p) and p > 0 else 100.0
        )
        d["score"] = np.where(d["same_model"], 0.0, 20.0 + size_pen)
    else:
        d["score"] = (~d.same_model) * 100.0
    if wb:
        d["score"] += (np.log2(d.wbits) - math.log2(wb)).abs() * 10
    if kv:
        d["score"] += (np.log2(d.kvbits) - math.log2(kv)).abs()
    if b:
        d["score"] += (np.log2(d.batch) - math.log2(b)).abs()
    best = d.sort_values(["score", "batch"]).iloc[0]
    diffs = []
    if not best.same_model:
        diffs.append(f"model: {pub.get('model')} vs {best.model}")
    if wb and wb != best.wbits:
        diffs.append(f"weights: {wb:g}-bit vs {best.wbits}-bit")
    if kv and kv != best.kvbits:
        diffs.append(f"KV: {kv:g}-bit vs {best.kvbits}-bit")
    if best.precision == "fp8":
        diffs.append("our FP8 is W8A8 on Ada/Hopper/Blackwell, weight-only on the A6000")
    if b and b != best.batch:
        diffs.append(f"batch: {b:g} vs {best.batch}")
    if not b:
        diffs.append("batch: not reported")
    for k in ["input_len", "output_len"]:
        v = _num(pub.get(k))
        if v and v != 1024:
            diffs.append(f"{k}: {v:g} vs 1024")
    if not _num(pub.get("input_len")):
        diffs.append("sequence lengths: not reported as 1k/1k" if str(pub.get("phase")) != "decode" else "context: 4K (published) vs 1k+1k")
    bnd = str(pub.get("boundary") or "unknown")
    diffs.append(f"boundary: {bnd} vs GPU board measured by NVML")
    return best, diffs


def _load_candidate_cells(a: Path, include_ext_models: bool = True) -> pd.DataFrame:
    """Load main-grid decode cells and (optionally) E12 dense model-size cells (e.g. 3B)."""
    ours = pd.read_csv(a / "summary.csv") if (a / "summary.csv").exists() else pd.DataFrame()
    split = pd.read_csv(a / "decode_split.csv") if (a / "decode_split.csv").exists() else pd.DataFrame()
    if not ours.empty:
        ours = ours[ours.phase == "decode"].copy()
        ours["params_b"] = ours.model.map(MODEL_PARAMS_B)
        if not split.empty:  # decode-only J/token, for published figures that are decode-only (TPOT-based)
            ours = ours.merge(split[["gpu", "model", "precision", "batch", "decode_only_j_per_output_token"]],
                              on=["gpu", "model", "precision", "batch"], how="left")
    e12_path = a / "ext" / "e12_modelsize.csv"
    if include_ext_models and e12_path.exists():
        e12 = pd.read_csv(e12_path)
        if not e12.empty:
            e12 = e12[e12.get("source", "e12") == "e12"].copy() if "source" in e12 else e12.copy()
            if "dense" in e12:
                e12 = e12[e12.dense.astype(bool)]
            if not e12.empty:
                e12_cells = pd.DataFrame({
                    "gpu": e12["gpu"],
                    "model": e12["model"],
                    "precision": e12["precision"],
                    "phase": "decode",
                    "batch": e12["batch"],
                    "j_per_output_token_mean": e12["j_per_output_token"],
                    "params_b": e12["params_active_b"] if "params_active_b" in e12 else e12["model"].map(MODEL_PARAMS_B),
                    "decode_only_j_per_output_token": np.nan,
                })
                ours = pd.concat([ours, e12_cells], ignore_index=True) if not ours.empty else e12_cells
    return ours


def cmd_compare(path: Path, results: Path, include_unverified: bool, include_ext_models: bool = True):
    pub = pd.read_csv(path, dtype=str)
    if not include_unverified:
        pub = pub[pub.status.str.strip().str.lower() == "verified"]
    a = results / "analysis"
    ours = _load_candidate_cells(a, include_ext_models=include_ext_models)
    rows = []
    for _, r in pub.iterrows():
        r = r.to_dict()
        j = _num(r.get("j_per_token"))
        pub_p = _num(r.get("params_b"))
        base = {"id": r["id"], "system": r["system"], "ref": r["ref"], "published_model": r.get("model"),
                "published_params_b": pub_p, "phase": r.get("phase"), "boundary": r["boundary"],
                "batch": _num(r.get("batch")), "published_j_per_token": j, "status": r.get("status")}
        if j is None or ours.empty:
            rows.append({**base, "our_gpu": None, "differences_not_corrected": "context only (not convertible to J/token)" if j is None else "no runs"})
            continue
        for gpu, sub in ours.groupby("gpu"):
            best, diffs = closest_cell(r, sub)
            if best is None:
                continue
            use_decode_only = str(r.get("phase")) == "decode" and pd.notna(best.get("decode_only_j_per_output_token"))
            our_j = best.decode_only_j_per_output_token if use_decode_only else best.j_per_output_token_mean
            our_p = _num(best.get("params_b"))
            rows.append({**base, "our_gpu": gpu, "our_cell": f"{best.model}/{best.precision}/b{int(best.batch)}",
                         "our_params_b": our_p,
                         "model_size_ratio": (our_p / pub_p) if (our_p and pub_p) else None,
                         "our_metric": "decode-only" if use_decode_only else "end-to-end",
                         "our_j_per_token": our_j, "ratio_ours_over_published": our_j / j,
                         "log10_ratio": math.log10(our_j / j), "differences_not_corrected": "; ".join(diffs)})
    out = pd.DataFrame(rows)
    a.mkdir(parents=True, exist_ok=True)
    out.to_csv(a / "published_comparison.csv", index=False)
    from .analyze import _md

    note = "" if include_unverified else " Only rows with status=verified."
    (a / "published_comparison.md").write_text(
        "# Q2 — published figures next to our closest run (per GPU type)\n\n"
        "Differences are listed, not corrected. Published figures entered from the papers; "
        f"rows with status=entered are not yet human-verified.{note}\n\n" + _md(out))
    print(out.to_string() if not out.empty else "no published rows")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["normalize", "compare"])
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--all", action="store_true", help="include rows not yet verified")
    ap.add_argument("--grid-only", action="store_true", help="match only against main-grid 8B cells (exclude E12 3B models)")
    a = ap.parse_args(argv)
    if a.cmd == "normalize":
        cmd_normalize(Path(a.csv))
    else:
        cmd_compare(Path(a.csv), Path(a.results), a.all, include_ext_models=not a.grid_only)


if __name__ == "__main__":
    main()
