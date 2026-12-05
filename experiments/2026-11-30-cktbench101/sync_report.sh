#!/bin/bash
# Regenerate Ckt-Bench-101 tables/macros/figure and copy them next to the report LaTeX. Never edit the copies.
set -euo pipefail
cd "$(dirname "$0")"
../2026-11-29-multi-topology-sizing/.venv/bin/python -I summarize.py results > /dev/null
DST="${REPORT_GENERATED_DIR:?set REPORT_GENERATED_DIR to the report's generated/ folder}/cktbench101"
mkdir -p "$DST"
cp results/tables.tex results/numbers.tex results/figures/ocb_learning_curve.pdf "$DST"/
echo "copied to $DST"
