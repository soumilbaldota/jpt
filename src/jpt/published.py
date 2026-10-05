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


def closest_run(pub: dict, ours: pd.DataFrame) -> tuple[pd.Series | None, list[str]]:
    """Closest decode summary row: same weight bits if possible, then nearest batch (log)."""
    if ours.empty:
        return None, ["no measured runs yet"]
    bits = {"bf16": 16, "fp8": 8, "int4": 4, "int4-kv16": 4}
    d = ours.copy()
    d["wbits"] = d.precision.map(bits)
    wb, b = _num(pub.get("weight_bits")), _num(pub.get("batch"))
    model = str(pub.get("model") or "").lower()
    d["score"] = 0.0
    if wb:
        d["score"] += (np.log2(d.wbits) - math.log2(wb)).abs() * 10
    if b:
        d["score"] += (np.log2(d.batch) - math.log2(b)).abs()
    d["score"] += d.model.map(lambda m: 0 if m.split("-")[0] in model else 5)
    best = d.sort_values(["score", "j_per_output_token_mean"]).iloc[0]

    diffs = []
    if not any(k in model for k in [best.model.split("-")[0]]):
        diffs.append(f"model: {pub.get('model')} vs {best.model}")
    if wb and wb != best.wbits:
        diffs.append(f"weights: {wb:g}-bit vs {best.wbits}-bit")
    kv = _num(pub.get("kv_bits"))
    our_kv = 8 if best.precision == "int4" else 16
    if kv and kv != our_kv:
        diffs.append(f"KV cache: {kv:g}-bit vs {our_kv}-bit")
    if b and b != best.batch:
        diffs.append(f"batch: {b:g} vs {best.batch}")
    if not b:
        diffs.append("batch: not reported")
    for k, ours_v in [("input_len", 1024), ("output_len", 1024)]:
        v = _num(pub.get(k))
        if v and v != ours_v:
            diffs.append(f"{k}: {v:g} vs {ours_v}")
    bnd = str(pub.get("boundary") or "unknown")
    if bnd != "card":
        diffs.append(f"boundary: {bnd} vs GPU board (NVML)")
    ph = str(pub.get("phase") or "")
    if ph and ph != "decode":
        diffs.append(f"phase: {ph} vs decode (incl. prefill)")
    return best, diffs


def cmd_compare(path: Path, results: Path, include_unverified: bool):
    pub = pd.read_csv(path, dtype=str)
    if not include_unverified:
        pub = pub[pub.status.str.strip().str.lower() == "verified"]
    summ_path = results / "analysis" / "summary.csv"
    ours = pd.read_csv(summ_path) if summ_path.exists() else pd.DataFrame()
    if not ours.empty:
        ours = ours[ours.phase == "decode"]
    rows = []
    for _, r in pub.iterrows():
        r = r.to_dict()
        best, diffs = closest_run(r, ours)
        j = _num(r.get("j_per_token"))
        row = {"id": r["id"], "system": r["system"], "ref": r["ref"], "model": r["model"],
               "boundary": r["boundary"], "published_j_per_token": j}
        if best is not None:
            row.update({"our_run": f"{best.gpu}/{best.model}/{best.precision}/b{best.batch}",
                        "our_j_per_token": best.j_per_output_token_mean,
                        "ratio_ours_over_published": best.j_per_output_token_mean / j if j else None,
                        "orders_of_magnitude": math.log10(best.j_per_output_token_mean / j) if j else None})
        row["differences_not_corrected"] = "; ".join(diffs)
        rows.append(row)
    out = pd.DataFrame(rows)
    (results / "analysis").mkdir(parents=True, exist_ok=True)
    out.to_csv(results / "analysis" / "published_comparison.csv", index=False)
    from .analyze import _md

    (results / "analysis" / "published_comparison.md").write_text(
        "# Q2 — published figures next to our closest run\n\nDifferences are listed, not corrected.\n\n" + _md(out))
    print(out.to_string() if not out.empty else "no (verified) published rows yet")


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
