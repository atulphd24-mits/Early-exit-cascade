#!/usr/bin/env bash
# Resume the grace study after the 2026-10-16 interruption (session teardown killed it at
# grace1 stage2). Parsing is complete for g1/g5/g30. Runs detached; logs to results/logs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/logs
step() { echo "[resume] $1 $2 $(date +%T)"; $PY scripts/run_experiment.py --config configs/$1.yaml --stage $2 ${3:-} > "$LOG/${2}_$1.log" 2>&1 || echo "[resume] FAILED $1 $2"; }
step cic2017_grace1 stage2 --force
step cic2017_grace30 prepare
step cic2017_grace30 stage1
step cic2017_grace30 stage2
step cic2017_allfeat stage1 --force
step cic2017_grace0 ties
echo "[resume] compare_grace $(date +%T)"
$PY scripts/compare_grace.py > "$LOG/compare_grace.log" 2>&1 || echo "[resume] FAILED compare_grace"
echo "[resume] done $(date +%T)"
