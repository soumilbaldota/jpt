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


def closest_cell(pub: dict, ours: pd.DataFrame) -> tuple[pd.Series | None, list[str]]:
    """Closest of our decode cells on ONE GPU: same model if possible, then closest weight bits
    (KV bits break ties between INT4 variants), then nearest batch on a log scale."""
    if ours.empty:
        return None, ["no measured runs"]
    d = ours[ours.precision.isin(PREC_BITS)].copy()
    if d.empty:
        return None, ["no comparable precision"]
    d["wbits"] = d.precision.map(lambda p: PREC_BITS[p][0])
    d["kvbits"] = d.precision.map(lambda p: PREC_BITS[p][1])
    wb, kv, b = _num(pub.get("weight_bits")), _num(pub.get("kv_bits")), _num(pub.get("batch"))
    pmodel = str(pub.get("model") or "").lower()
    d["same_model"] = d.model.map(lambda m: m in pmodel)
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


def cmd_compare(path: Path, results: Path, include_unverified: bool):
    pub = pd.read_csv(path, dtype=str)
    if not include_unverified:
        pub = pub[pub.status.str.strip().str.lower() == "verified"]
    a = results / "analysis"
    ours = pd.read_csv(a / "summary.csv") if (a / "summary.csv").exists() else pd.DataFrame()
    split = pd.read_csv(a / "decode_split.csv") if (a / "decode_split.csv").exists() else pd.DataFrame()
    if not ours.empty:
        ours = ours[ours.phase == "decode"]
        if not split.empty:  # decode-only J/token, for published figures that are decode-only (TPOT-based)
            ours = ours.merge(split[["gpu", "model", "precision", "batch", "decode_only_j_per_output_token"]],
                              on=["gpu", "model", "precision", "batch"], how="left")
    rows = []
    for _, r in pub.iterrows():
        r = r.to_dict()
        j = _num(r.get("j_per_token"))
        base = {"id": r["id"], "system": r["system"], "ref": r["ref"], "published_model": r.get("model"),
                "phase": r.get("phase"), "boundary": r["boundary"], "batch": _num(r.get("batch")), "published_j_per_token": j,
                "status": r.get("status")}
        if j is None or ours.empty:
            rows.append({**base, "our_gpu": None, "differences_not_corrected": "context only (not convertible to J/token)" if j is None else "no runs"})
            continue
        for gpu, sub in ours.groupby("gpu"):
            best, diffs = closest_cell(r, sub)
            if best is None:
                continue
            use_decode_only = str(r.get("phase")) == "decode" and pd.notna(best.get("decode_only_j_per_output_token"))
            our_j = best.decode_only_j_per_output_token if use_decode_only else best.j_per_output_token_mean
            rows.append({**base, "our_gpu": gpu, "our_cell": f"{best.model}/{best.precision}/b{best.batch}",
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
    a = ap.parse_args(argv)
    if a.cmd == "normalize":
        cmd_normalize(Path(a.csv))
    else:
        cmd_compare(Path(a.csv), Path(a.results), a.all)


if __name__ == "__main__":
    main()
