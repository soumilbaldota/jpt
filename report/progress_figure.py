"""Figure for the midpoint progress report (report/progress.tex).

Reads the analysis output results/analysis/summary.csv (never the raw runs) and draws
J/output-token vs batch for Llama-3-8B decode runs: colour = precision, line style = GPU.
Run: $JPT_PY report/progress_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

from jpt.analyze import INK2, PREC_COLORS, PREC_MARKERS, _style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "llama-3-8b"
GPUS = {"a6000": ("RTX A6000 (Ampere)", "--"), "l40s": ("L40S (Ada)", "-")}
PRECS = {"bf16": "BF16", "fp8": "FP8", "int4": "INT4"}


def main():
    s = pd.read_csv(ROOT / "results/analysis/summary.csv")
    s = s[(s.phase == "decode") & (s.model == MODEL) & s.gpu.isin(GPUS) & s.precision.isin(PRECS)]
    assert (s.n_reps >= 3).all(), "every plotted cell must have 3 valid repetitions"
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    _style(ax)
    for gpu, (glabel, ls) in GPUS.items():
        for prec, plabel in PRECS.items():
            d = s[(s.gpu == gpu) & (s.precision == prec)].sort_values("batch")
            assert len(d) == 5, (gpu, prec, len(d))
            ax.plot(d.batch, d.j_per_output_token_mean, ls=ls, lw=1.3, color=PREC_COLORS[prec],
                    marker=PREC_MARKERS[prec], ms=3.2, mfc="white" if gpu == "a6000" else PREC_COLORS[prec])
            if gpu == "l40s":
                last = d.iloc[-1]
                ax.annotate(plabel, (last.batch, last.j_per_output_token_mean), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=7, color=PREC_COLORS[prec])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 28, 64], ["1", "4", "16", "28", "64"])
    ax.set_xlim(0.8, 100)
    yt = [0.1, 0.2, 0.5, 1, 2, 5]
    ax.set_yticks(yt, [f"{v:g}" for v in yt])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("concurrent requests (batch)", fontsize=8, color=INK2)
    ax.set_ylabel("GPU energy per output token (J)", fontsize=8, color=INK2)
    for gpu, (glabel, ls) in GPUS.items():
        ax.plot([], [], ls=ls, color=INK2, lw=1.2, marker="o", ms=3.2,
                mfc="white" if gpu == "a6000" else INK2, label=glabel)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    out = ROOT / "report/fig_levers.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
