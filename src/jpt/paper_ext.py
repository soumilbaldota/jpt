"""Paper numbers and tables for the extensions (results/analysis/ext/*.csv); called by jpt.paper.

Every block runs only when its CSV has data, so the paper builds while experiments are running.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .analyze import GPU_LABEL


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

    # ---------------------------------------------------------------- figures
    (paper / "figures").mkdir(parents=True, exist_ok=True)
    for f in (ext / "figures").glob("*.png"):
        shutil.copy(f, paper / "figures" / f.name)
