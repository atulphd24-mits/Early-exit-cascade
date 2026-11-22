#!/usr/bin/env bash
# RTT check (items 2c/2d, 3): matched evaluation on the models already trained, then (once
# run_train_chains.sh / run_rtt_train.sh report done) on the timing-at-k<=2 ablations and dedup 1 ms,
# then per-family episodes. Waits for MemAvailable >= 20 GB before each step (one context ~14 GB). Detached-safe:
#   setsid nohup scripts/run_rtt_check.sh > results/logs/rtt_check.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mem() { until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge $((20 * 1024 * 1024)) ]; do sleep 60; done; }
step() { mem; echo "[rtt] $* $(date +%T)"; nice -n 10 $PY scripts/rtt_check.py "$@" > "results/logs/rtt_$1_${2:-all}.log" 2>&1 || echo "[rtt] FAILED $*"; }
for e in cic2017_main cic2017_q1ms cic2017_dedup; do step eval $e; done
until grep -q "done" results/logs/rtt_train.log && grep -q "done" results/logs/rtt_train_dedup.log; do sleep 120; done
grep FAILED results/logs/rtt_train.log results/logs/rtt_train_dedup.log && echo "[rtt] training had failures"
for e in cic2017_notiming_k2 cic2017_q1ms_notiming_k2 cic2017_dedup_q1ms cic2017_dedup_notiming_k2; do step eval $e; done
step episodes
mem; $PY scripts/rtt_check.py eval_summary > results/logs/rtt_eval_summary.log 2>&1 || echo "[rtt] FAILED eval_summary"
echo "[rtt] done $(date +%T)"
