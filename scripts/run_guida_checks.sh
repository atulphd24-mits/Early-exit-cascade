#!/usr/bin/env bash
# Guida et al. checks on the main model (no timing at k <= 2): external stage for seeds 1-4 (after seed 42), then
# the per-episode comparison with provisional dismissal, then the summary. Detached-safe.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
WAIT_PID=${1:-}
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
for s in 1 2 3 4; do
  echo "[gc] external s$s $(date +%T)"
  EEC_THREADS=8 nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_dedup_notiming_k2.yaml --stage external \
    --seed $s > results/logs/external_nt2_s$s.log 2>&1 || echo "[gc] FAILED external s$s"
done
until grep -q "\[mm\] done" results/logs/main_m5m7.log; do sleep 30; done
echo "[gc] episode_compare $(date +%T)"
nice -n 10 $PY scripts/episode_compare.py > results/logs/episode_compare.log 2>&1 || echo "[gc] FAILED episode_compare"
$PY scripts/aggregate_external.py > results/logs/aggregate_external.log 2>&1 || echo "[gc] FAILED aggregate"
echo "[gc] done $(date +%T)"
