#!/usr/bin/env bash
# M5 + M7 for the main model (no timing at k <= 2) on 5 seeds, two chains. Detached-safe.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export EEC_THREADS=${EEC_THREADS:-8} OMP_NUM_THREADS=${EEC_THREADS:-8}
chain() {
  for seed in "$@"; do
    for stage in m5 m7; do
      echo "[mm] s$seed $stage $(date +%T)"
      nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_dedup_notiming_k2.yaml --stage $stage --seed $seed \
        > results/logs/main_nt2_${stage}_s$seed.log 2>&1 || { echo "[mm] FAILED s$seed $stage"; break; }
    done
  done
}
chain 42 1 2 & chain 3 4 &
wait
echo "[mm] done $(date +%T)"
