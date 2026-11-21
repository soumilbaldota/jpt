#!/usr/bin/env bash
# Build report/progress.pdf. Run on a compute node (pdflatex is not installed on the login nodes):
#   srun -A edu -p short --qos=h012 -c 2 --mem=4G -t 15 --exclude=ins082,ins058 bash report/build.sh
# The numbers come from paper/generated.tex; run paper/build.sh (or `python -m jpt.paper`) first
# if the analysis changed. The figure is regenerated with: $JPT_PY report/progress_figure.py
set -euo pipefail
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error progress.tex > build.log
bibtex progress >> build.log
pdflatex -interaction=nonstopmode -halt-on-error progress.tex >> build.log
pdflatex -interaction=nonstopmode -halt-on-error progress.tex > build_final.log
grep -E "Warning: (Reference|Citation)|Undefined control|Overfull|Underfull \\\\hbox" build_final.log | sort -u || true
grep -o "Output written on .*" build_final.log
