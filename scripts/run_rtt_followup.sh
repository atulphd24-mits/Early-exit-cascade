#!/usr/bin/env bash
# RTT check follow-up on the deduplicated table: once run_rtt_check.sh and the rttnorm training are done,
# cic2017_dedup again (k<=3 share, RTT-matched recalibration), then the 1 ms no-timing-at-k<=2 and the two
# RTT-normalised variants, then the summary. Detached-safe:
#   setsid nohup scripts/run_rtt_followup.sh > results/logs/rtt_followup.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mem() { until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge $((20 * 1024 * 1024)) ]; do sleep 60; done; }
until grep -q "\[rtt\] done" results/logs/rtt_check.log && grep -q "\[train\] done" results/logs/rtt_train_rttnorm.log; do sleep 120; done
grep FAILED results/logs/rtt_train_rttnorm.log && echo "[followup] training had failures"
for e in cic2017_dedup cic2017_dedup_q1ms_notiming_k2 cic2017_dedup_rttnorm cic2017_dedup_q1ms_rttnorm; do
  mem; echo "[followup] eval $e $(date +%T)"
  nice -n 10 $PY scripts/rtt_check.py eval $e > results/logs/rtt_eval_$e.log 2>&1 || echo "[followup] FAILED eval $e"
done
$PY scripts/rtt_check.py eval_summary > results/logs/rtt_eval_summary.log 2>&1 || echo "[followup] FAILED eval_summary"
echo "[followup] done $(date +%T)"
