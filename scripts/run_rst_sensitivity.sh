#!/usr/bin/env bash
# After the dedup-default latency pass: parse the RST-never-dedup table, train Stage 1 + Stage 2 on seed 42,
# compare per-family Stage 2 detection with the default table. Re-archives results/ if the main queue has
# already archived. Detached-safe:
#   setsid nohup scripts/run_rst_sensitivity.sh > results/logs/rst_sensitivity.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export EEC_THREADS=${EEC_THREADS:-6} OMP_NUM_THREADS=${EEC_THREADS:-6}
until grep -q "\[dd\] latency done" results/logs/dedup_default.log; do sleep 120; done
mem() { until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge $((25 * 1024 * 1024)) ]; do sleep 60; done; }
for stage in prepare stage1 stage2; do
  mem; echo "[rst] $stage $(date +%T)"
  nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_rst_nodedup.yaml --stage $stage --seed 42 \
    > results/logs/rst_nodedup_$stage.log 2>&1 || { echo "[rst] FAILED $stage"; exit 1; }
done
$PY scripts/rst_sensitivity.py 42
grep -q "\[dd\] done" results/logs/dedup_default.log && scripts/archive_results.sh
echo "[rst] done $(date +%T)"
