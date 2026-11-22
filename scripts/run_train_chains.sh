#!/usr/bin/env bash
# Stage 1 + Stage 2 over 5 seeds for each experiment given, one parallel chain per experiment. Detached-safe:
#   setsid nohup scripts/run_train_chains.sh <exp> [<exp> ...] > results/logs/<name>.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export EEC_THREADS=${EEC_THREADS:-6} OMP_NUM_THREADS=${EEC_THREADS:-6}
PY=.venv/bin/python
chain() {
  exp=$1
  for seed in 42 1 2 3 4; do
    for stage in stage1 stage2; do
      echo "[train] $exp s$seed $stage $(date +%T)"
      nice -n 10 $PY scripts/run_experiment.py --config configs/$exp.yaml --stage $stage --seed $seed \
        > results/logs/${exp}_${stage}_s$seed.log 2>&1 || { echo "[train] FAILED $exp s$seed $stage"; break; }
    done
  done
}
for exp in "$@"; do chain "$exp" & done
wait
echo "[train] done $(date +%T)"
