#!/usr/bin/env bash
# Regenerate numbers/tables/figures from results/ and build paper/main.pdf.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
"$JPT_PY" -m jpt.analyze
"$JPT_PY" -m jpt.published compare --all > /dev/null
"$JPT_PY" -m jpt.paper
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log
bibtex main >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build_final.log
grep -E "Warning: (Reference|Citation)|Undefined control|Overfull" build_final.log | sort -u || true  # final pass only
echo "built paper/main.pdf"
