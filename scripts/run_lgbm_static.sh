#!/usr/bin/env bash
# Paper 4 correction run (2026-12-09): Stage 2 = LightGBM only (stage2.score: lgbm; saved models, nothing retrained),
# headline calibration = static CRC, ACI corrected + skip on the main model, Guida k = 3 with timing under RTT
# matching, then the idle latency pass and core scaling. Two chains in parallel (CIC-IDS2017 / CIC-IoT), each step
# waits for 25 GB free memory; timing starts only after both chains and waits for an idle machine.
#   setsid nohup scripts/run_lgbm_static.sh > results/logs/lgbm_static.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MAIN=cic2017_dedup_notiming_k2
SEEDS="42 1 2 3 4"
mem() { until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge $((25 * 1024 * 1024)) ]; do sleep 60; done; }
step() {  # step <log name> <command...>
  local name=$1; shift
  mem; echo "[run] $name start $(date +%T)"
  systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 nice -n 10 "$@" > results/logs/ls_$name.log 2>&1 \
    && echo "[run] $name done $(date +%T)" || echo "[run] FAILED $name $(date +%T)"
}

cic() {
  for s in $SEEDS; do
    for st in m5 m7 m6; do step ${st}_s$s $PY scripts/run_experiment.py --config configs/$MAIN.yaml --stage $st --seed $s; done
    step guida_rtt_s$s $PY scripts/run_experiment.py --config configs/cic2017_main_guida_rtt.yaml --stage external --seed $s
  done
  for e in $MAIN cic2017_dedup_q1ms_notiming_k2 cic2017_main; do step rtt_eval_$e $PY scripts/rtt_check.py eval $e; done
  step rtt_eval_summary $PY scripts/rtt_check.py eval_summary
  step episode_compare $PY scripts/episode_compare.py $MAIN crc
  step matched_observed_far $PY scripts/matched_observed_far.py $MAIN
  step block_bootstrap /usr/bin/time -v $PY scripts/block_bootstrap.py $MAIN
  step online_far $PY scripts/online_far.py $MAIN
  step aggregate_m5 $PY scripts/aggregate_m5.py $MAIN
  step aggregate_m6 $PY scripts/aggregate_m6.py $MAIN
  step aggregate_m7 $PY scripts/aggregate_m7.py $MAIN
  step aggregate_external $PY scripts/aggregate_external.py $MAIN cic2017_main cic2017_main_guida_rtt
  echo "[run] cic chain done $(date +%T)"
}

iot() {
  for s in $SEEDS; do step ciciot_decide_s$s /usr/bin/time -v $PY scripts/ciciot_report.py decide $s; done
  step ciciot_aggregate $PY scripts/ciciot_report.py aggregate
  echo "[run] iot chain done $(date +%T)"
}

cic & iot & wait
grep -q FAILED results/logs/lgbm_static.log 2>/dev/null && echo "[run] some steps FAILED (see above)"

# idle timing pass (pinned, 1 thread) and core scaling, LightGBM-only Stage 2
EEC_MACHINE=training-server scripts/timing_portable.sh run $MAIN > results/logs/ls_timing.log 2>&1 \
  && echo "[run] timing done $(date +%T)" || echo "[run] FAILED timing"
$PY scripts/core_scaling.py > results/logs/ls_core_scaling.log 2>&1 \
  && echo "[run] core scaling done $(date +%T)" || echo "[run] FAILED core scaling"
echo "[run] all done $(date '+%F %T')"
