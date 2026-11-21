"""Methodology diagrams (SVG -> PNG + PDF).

    uv run --no-project --with cairosvg==2.7.1 python docs/figures/make_diagrams.py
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
# Layered layout: the Slurm job is a container holding the two processes side by side,
# the GPU board is the layer underneath, and the per-run outputs sit below the job.
# Every arrow is a straight horizontal or vertical segment; the energy path is the
# only dashed (and coloured) one. Type is sized for a ~6.5 in wide figure.
ENERGY = "#1d7f56"


def hbox(x, y, w, h, title, lines=(), fill="#ffffff", stroke=LINE, ts=15, bs=13.5, sw=1.2, rx=7):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>\n'
    s += text(x + 12, y + 22, title, ts, INK, weight="bold")
    for i, l in enumerate(lines):
        s += text(x + 12, y + 42 + i * 18, l, bs)
    return s


def hld():
    W, H = 860, 640
    ts, bs = 16, 14
    b = ""
    # job container
    b += f'<rect x="12" y="12" width="{W - 24}" height="488" rx="10" fill="#fafaf8" stroke="{LINE}" stroke-width="1.4"/>\n'
    b += text(28, 40, "One Slurm GPU job", 17.5, INK, weight="bold")
    b += text(28, 62, "starts vLLM once, then runs every repetition × batch × phase", bs)
    L, PW = 28, 330
    R = W - 28 - PW
    sx, sw = 12, PW - 24
    for x, fill, stroke, t, sub in [(L, CLIENT, HI, "Measurement process", "Rust · CPU only"),
                                    (R, SERVER, "#d9825b", "vLLM server", "serves the model")]:
        b += f'<rect x="{x}" y="80" width="{PW}" height="276" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>\n'
        b += text(x + 12, 104, t, ts, INK, weight="bold") + text(x + 12, 123, sub, bs)
    b += hbox(L + sx, 136, sw, 62, "Load generator", ["B closed-loop clients"], ts=ts, bs=bs)
    b += hbox(L + sx, 208, sw, 62, "Metrics scraper", ["running / waiting requests, KV use"], ts=ts, bs=bs)
    b += hbox(L + sx, 280, sw, 62, "Energy meter", ["Zeus · NVML counter · 100 ms trace"],
              stroke=ENERGY, sw=1.6, ts=ts, bs=bs)
    b += hbox(R + sx, 136, sw, 134, "OpenAI-compatible API", ["/v1/completions · /metrics"], ts=ts, bs=bs)
    b += hbox(R + sx, 280, sw, 62, "Scheduler + executor", ["continuous batching; BF16/FP8/INT4"], ts=ts, bs=bs)
    x0, x1 = L + sx + sw, R + sx
    xm = (x0 + x1) / 2
    b += arrow([(x0 + 2, 167), (x1 - 2, 167)], both=True) + text(xm, 157, "requests / tokens", 13.5, anchor="middle")
    b += arrow([(x0 + 2, 239), (x1 - 2, 239)]) + text(xm, 229, "/metrics", 13.5, anchor="middle")
    # GPU layer
    b += f'<rect x="{L}" y="376" width="{W - 2 * L}" height="110" rx="8" fill="{GPU}" stroke="{ENERGY}" stroke-width="1.3"/>\n'
    b += hbox(L + sx, 386, sw, 62, "Power sensor", ["energy counter (mJ)"], stroke=ENERGY, sw=1.6, ts=ts, bs=bs)
    b += hbox(R + sx, 386, sw, 62, "SMs + memory", ["run the kernels"], ts=ts, bs=bs)
    b += text(L + 12, 474, "GPU board: RTX A6000 · L40S · L40", ts, INK, weight="bold")
    cx_l, cx_r = L + sx + sw / 2, R + sx + sw / 2
    b += arrow([(cx_r, 342), (cx_r, 384)]) + text(cx_r + 8, 368, "kernels", 13.5)
    b += f'<polyline points="{cx_l},386 {cx_l},344" fill="none" stroke="{ENERGY}" stroke-width="1.8" ' \
         f'stroke-dasharray="6 4" marker-end="url(#e)"/>\n' + text(cx_l + 8, 368, "NVML", 13.5, ENERGY, weight="bold")
    b += f'<polyline points="{x1 - 2},417 {x0 + 4},417" fill="none" stroke="{ENERGY}" stroke-width="1.8" ' \
         f'stroke-dasharray="6 4" marker-end="url(#e)"/>\n' + text(xm, 408, "power", 13.5, ENERGY, anchor="middle")
    # outputs
    oy, og = 536, 30
    ow = (W - 56 - 2 * og) / 3
    outs = [("Run record", "JSON + power trace"), ("Analysis (Q1)", "J/token, factors, Shapley"),
            ("Comparison (Q2)", "vs. published figures")]
    for i, (t, l) in enumerate(outs):
        x = 28 + i * (ow + og)
        b += hbox(x, oy, ow, 62, t, [l], fill=OUTF, ts=ts, bs=bs)
        if i:
            b += arrow([(x - og + 2, oy + 31), (x - 2, oy + 31)])
    b += arrow([(28 + ow / 2, 500), (28 + ow / 2, oy - 2)]) + text(28 + ow / 2 + 8, 523, "per run", 13.5)
    # legend
    ly = 622
    b += f'<line x1="28" y1="{ly}" x2="60" y2="{ly}" stroke="{ENERGY}" stroke-width="1.8" stroke-dasharray="6 4"/>' + \
        text(68, ly + 5, "energy path: read out-of-band, adds no work to the GPU", 13.5, ENERGY)
    s = svg(W, H, b)
    return s.replace("</defs>", f'<marker id="e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                                f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{ENERGY}"/></marker>\n</defs>')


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
