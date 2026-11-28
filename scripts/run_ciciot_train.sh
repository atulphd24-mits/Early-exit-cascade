#!/bin/bash
# CIC-IoT-2023 training chain: Stage 1, Stage 2 and the Guida et al. RF per seed (evaluation: scripts/ciciot_report.py).
#   scripts/run_ciciot_train.sh <seed> [<seed> ...]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export EEC_THREADS=${EEC_THREADS:-10} OMP_NUM_THREADS=${EEC_THREADS:-10}
for seed in "$@"; do
  for stage in stage1 stage2 external; do
    echo "[ciciot] s$seed $stage $(date +%T)"
    nice -n 10 /usr/bin/time -v $PY -u scripts/run_experiment.py --config configs/ciciot2023.yaml --stage $stage \
      --seed $seed > results/logs/ciciot_${stage}_s$seed.log 2>&1 || { echo "[ciciot] FAILED s$seed $stage"; break; }
    grep "Maximum resident" results/logs/ciciot_${stage}_s$seed.log
  done
done
echo "[ciciot] done $* $(date +%T)"
