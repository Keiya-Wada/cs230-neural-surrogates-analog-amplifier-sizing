#!/bin/bash
# Post-sweep pipeline (PROTOCOL.md §1, §4). Resumable: evaluate.py caches each job.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python; NG=$PWD/ext/ngspice/bin/ngspice
until grep -q '^rc=' run-40.log; do sleep 10; done
grep -q '^rc=0' run-40.log
[ -f flagged.csv ] || $PY -I finalize_sizing.py flag run-40/results.csv flagged.csv
[ -f run-80/results.csv ] || { rm -rf run-80; $PY -I sweep_sizing.py --upstream ext/upstream --ngspice $NG --out run-80 --points-per-decade 80 --only flagged.csv --workers 8; }
$PY -I finalize_sizing.py merge run-40/results.csv run-80/results.csv audited.csv
ARGS="--data audited.csv --sizings run-40/sizings.csv --upstream ext/upstream --out results --workers 8"
$PY -I -W ignore evaluate.py $ARGS --models M0,M1,M2,M3
$PY -I summarize.py --res results > results/summary_M0-M3.txt
$PY -I -W ignore evaluate.py $ARGS --models M0,M1,M2,M3,M4
$PY -I summarize.py --res results > results/summary.txt
echo PIPELINE_DONE
