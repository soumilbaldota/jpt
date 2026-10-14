"""Render PDF pages to PNG for visual checks. Usage: pdf_pages.py in.pdf outdir [dpi]"""
import sys
from pathlib import Path

import fitz  # PyMuPDF

doc = fitz.open(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 110
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=dpi).save(out / f"page{i:02d}.png")
print(f"{len(doc)} pages -> {out}")
