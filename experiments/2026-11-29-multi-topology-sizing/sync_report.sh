#!/bin/bash
# Regenerate report tables/figure from results/ and copy them next to the report LaTeX. Never edit the copies.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY -I fewshot_stats.py results > /dev/null
$PY -I make_tables.py results
$PY -I make_figures.py results
DST="${REPORT_GENERATED_DIR:?set REPORT_GENERATED_DIR to the report's generated/ folder}/multi-topology"
mkdir -p "$DST"
cp results/tables.tex results/fewshot_table.tex results/numbers.tex results/figures/fewshot_curve.pdf "$DST"/
echo "copied to $DST"
