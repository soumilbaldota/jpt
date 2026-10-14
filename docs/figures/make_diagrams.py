"""Methodology diagrams (SVG -> PNG + PDF).

    uv run --no-project --with cairosvg python docs/figures/make_diagrams.py
"""
from pathlib import Path

OUT = Path(__file__).parent
INK, INK2, LINE = "#0b0b0b", "#52514e", "#8a8984"
CLIENT, SERVER, GPU, OUTF, HI = "#eaf2fc", "#fdeee7", "#e3f4ec", "#f3f3f1", "#2a78d6"
FONT = "Helvetica, Arial, sans-serif"


def svg(w, h, body):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}">
<defs>
 <marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
  <path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker>
 <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
  <line x1="0" y1="0" x2="0" y2="6" stroke="#d6d5cf" stroke-width="2"/></pattern>
</defs>
<rect width="{w}" height="{h}" fill="#ffffff"/>
{body}
</svg>'''


def box(x, y, w, h, title, lines=(), fill="#ffffff", stroke=LINE, dash=False, title_size=13.5, rx=6):
    d = ' stroke-dasharray="5 4"' if dash else ""
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.2"{d}/>\n'
    s += f'<text x="{x + 12}" y="{y + 20}" font-size="{title_size}" font-weight="bold" fill="{INK}">{title}</text>\n'
    for i, l in enumerate(lines):
        s += f'<text x="{x + 12}" y="{y + 39 + i * 16}" font-size="12" fill="{INK2}">{l}</text>\n'
    return s


def arrow(points, label=None, lx=None, ly=None, dash=False, both=False, anchor="start"):
    p = " ".join(f"{x},{y}" for x, y in points)
    d = ' stroke-dasharray="5 4"' if dash else ""
    st = ' marker-start="url(#a)"' if both else ""
    s = f'<polyline points="{p}" fill="none" stroke="{INK2}" stroke-width="1.4"{d}{st} marker-end="url(#a)"/>\n'
    if label:
        s += f'<text x="{lx}" y="{ly}" font-size="11.5" fill="{INK2}" text-anchor="{anchor}">{label}</text>\n'
    return s


def text(x, y, t, size=12, color=INK2, anchor="start", weight="normal"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>\n'


# --------------------------------------------------------------------------- Fig. 1: HLD
def hld():
    b = ""
    b += box(20, 16, 1080, 52, "Slurm worker (Rust: jpt worker), one per GPU job",
             ["detect GPU type · claim a (model, precision) group · start vLLM once · per repetition × batch (shuffled) × phase: one measured run"],
             fill=OUTF)
    # measurement process
    b += box(20, 100, 480, 300, "Measurement process (Rust; CPU only, no CUDA context)", fill=CLIENT, title_size=13)
    b += box(36, 134, 448, 84, "Closed-loop load generator",
             ["B workers, each sends requests back to back", "1,024-token prompts as token ids; ignore_eos, 1,024 out",
              "streamed responses give TTFT, TPOT, exact token counts"])
    b += box(36, 228, 448, 50, "Server-metrics scraper (every 1 s)",
             ["requests running / waiting, preemptions, KV-cache use"])
    b += box(36, 288, 448, 100, "Energy meter",
             ["Zeus window (Python sidecar): headline energy E", "raw NVML energy counter, read at window edges only",
              "100 ms trace of the power fields (cross-check)", "device mapped by UUID (NVML ignores CUDA_VISIBLE_DEVICES)"])
    # server
    b += box(620, 100, 480, 214, "vLLM server process", fill=SERVER, title_size=13)
    b += box(636, 134, 448, 50, "OpenAI-compatible API", ["/v1/completions (streaming)  ·  /metrics  ·  /health"])
    b += box(636, 194, 448, 50, "Scheduler", ["continuous batching, PagedAttention KV cache, prefix caching off"])
    b += box(636, 254, 448, 50, "Model executor", ["BF16 · FP8 (CUTLASS W8A8 / Marlin weight-only) · INT4 (Marlin)"])
    # gpu
    b += box(620, 334, 480, 66, "GPU board: RTX A6000 · L40S · L40 · RTX PRO 6000 · H100",
             ["on-board power sensor feeds the driver energy counter (mJ)"], fill=GPU, title_size=13)
    # arrows
    b += arrow([(255, 68), (255, 98)], "run spec", 263, 88)
    b += arrow([(860, 68), (860, 98)], "launch / stop, read startup log", 868, 88)
    b += arrow([(484, 160), (634, 160)], "requests / SSE stream", 559, 150, both=True, anchor="middle")
    b += arrow([(484, 253), (528, 253), (528, 176), (634, 176)], "GET /metrics", 535, 214)
    b += arrow([(860, 304), (860, 332)])
    b += arrow([(484, 367), (618, 367)], "NVML (read-only)", 551, 360, dash=True, anchor="middle")
    # outputs
    b += box(20, 440, 340, 104, "Per-run record (JSON + trace)",
             ["E (Zeus, counter, trace), idle power, tokens", "TTFT / TPOT, tokens/s, power, clocks, memory",
              "vLLM metrics, KV capacity, kernels chosen", "package versions, GPU details"], fill=OUTF)
    b += box(390, 440, 340, 104, "Analysis (Q1)",
             ["J/token: total, idle-subtracted, decode-only", "factor ratios with other factors held fixed",
              "Shapley split, log-linear main effects", "+ accuracy from lm-evaluation-harness"], fill=OUTF)
    b += box(760, 440, 340, 104, "Published-figure table (Q2)",
             ["entered with page / table location", "boundary noted (chip / card / server / facility)",
              "matched to our closest run", "differences listed, not corrected"], fill=OUTF)
    b += arrow([(190, 400), (190, 438)])
    b += arrow([(360, 492), (388, 492)])
    b += arrow([(730, 492), (758, 492)])
    # legend
    b += f'<line x1="20" y1="566" x2="50" y2="566" stroke="{INK2}" stroke-width="1.4"/>' + text(56, 570, "requests, control, data", 11.5)
    b += f'<line x1="230" y1="566" x2="260" y2="566" stroke="{INK2}" stroke-width="1.4" stroke-dasharray="5 4"/>' + \
        text(266, 570, "out-of-band energy read path (no work added to the GPU)", 11.5)
    return svg(1120, 584, b)


# --------------------------------------------------------------------------- Fig. 2: run protocol
def protocol():
    b = ""
    y0, h = 40, 46
    segs = [  # x, w, label1, label2, fill
        (20, 190, "vLLM start + load", "once per model × precision", "url(#hatch)"),
        (216, 130, "Idle 15 s", "gives idle power P_idle", OUTF),
        (352, 140, "Warmup wave", "unmeasured", OUTF),
        (498, 460, "Measured window, T ≥ 120 s", "B workers × k whole requests each: N_out tokens, energy E", "#dbe8fa"),
        (964, 136, "Cooldown", "5 s", OUTF),
    ]
    for x, w, l1, l2, f in segs:
        stroke = HI if "Measured" in l1 else LINE
        b += f'<rect x="{x}" y="{y0}" width="{w}" height="{h}" rx="5" fill="{f}" stroke="{stroke}" stroke-width="1.2"/>\n'
        b += text(x + w / 2, y0 + 19, l1, 12.5, INK, "middle", "bold")
        b += text(x + w / 2, y0 + 36, l2, 11.5, INK2, "middle")
    b += text(20, 26, "One run (one RunSpec: GPU, model, precision, batch B, phase, repetition)", 13.5, INK, weight="bold")
    # window markers
    for x, l in [(498, "begin: Zeus window, counter E₀"), (958, "end: counter E₁, Zeus window")]:
        b += f'<line x1="{x}" y1="{y0 + h}" x2="{x}" y2="{y0 + h + 128}" stroke="{HI}" stroke-width="1.2" stroke-dasharray="4 3"/>\n'
    b += text(504, y0 + h + 124, "begin window", 11.5, HI)
    b += text(952, y0 + h + 124, "end window", 11.5, HI, "end")
    # schematic power curve
    base, top = 196, 112
    pts = [(216, base), (346, base), (360, 140), (380, 128), (492, 130), (506, top + 6), (520, top), (950, top),
           (962, 150), (980, base), (1100, base)]
    area = [(498, base)] + [(x, y) for x, y in pts if 498 <= x <= 958] + [(958, top), (958, base)]
    b += f'<polygon points="{" ".join(f"{x},{y}" for x, y in [(498, top + 8)] + area[1:])} 498,{base}" fill="#2a78d6" fill-opacity="0.12"/>\n'
    b += f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="none" stroke="{INK}" stroke-width="2"/>\n'
    b += f'<line x1="216" y1="{base}" x2="1100" y2="{base}" stroke="{LINE}" stroke-width="0.8" stroke-dasharray="2 3"/>\n'
    b += text(222, base - 6, "P_idle", 11.5)
    b += text(728, 160, "E = GPU-board energy over the window", 12, INK, "middle")
    b += text(20, 160, "GPU power", 12, INK2)
    b += text(20, 176, "(schematic)", 11, INK2)
    # formulas
    fy = 250
    b += f'<rect x="20" y="{fy - 18}" width="1080" height="84" rx="6" fill="{OUTF}" stroke="{LINE}" stroke-width="1"/>\n'
    f = [("J per output token", "E / N_out"),
         ("idle-subtracted", "(E − P_idle · T) / N_out"),
         ("decode-only", "(E − n_req · E_prefill per request) / N_out"),
         ("validity check", "E_trace within 5% of E_counter")]
    for i, (k, v) in enumerate(f):
        x = 36 + (i % 2) * 540
        y = fy + 8 + (i // 2) * 30
        b += text(x, y, k, 12.5, INK, weight="bold") + text(x + 150, y, v, 12.5, INK)
    b += text(20, fy + 90, "Prefill-only runs use the same prompts and batch with max_tokens = 1, and supply E_prefill per request.", 11.5)
    return svg(1120, 350, b)


if __name__ == "__main__":
    import cairosvg

    for name, s in [("fig_methodology_hld", hld()), ("fig_run_protocol", protocol())]:
        (OUT / f"{name}.svg").write_text(s)
        cairosvg.svg2png(bytestring=s.encode(), write_to=str(OUT / f"{name}.png"), scale=2.5)
        cairosvg.svg2pdf(bytestring=s.encode(), write_to=str(OUT / f"{name}.pdf"))
        print("wrote", OUT / name)
