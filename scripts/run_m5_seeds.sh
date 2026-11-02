#!/usr/bin/env bash
# Milestone 5 grid for the remaining seeds (seed 42 run interactively). Detached-safe.
cd "$(dirname "$0")/.."
for s in 1 2 3 4; do
  echo "[m5] seed $s $(date +%T)"
  EEC_THREADS=12 .venv/bin/python scripts/run_experiment.py --config configs/cic2017_main.yaml --stage m5 --seed $s \
    > results/logs/m5_s$s.log 2>&1 || echo "[m5] FAILED seed $s"
done
echo "[m5] done $(date +%T)"
