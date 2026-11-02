#!/usr/bin/env bash
# Milestone 5 grid for all 5 seeds, then the aggregate and figures. Detached-safe.
cd "$(dirname "$0")/.."
for s in 42 1 2 3 4; do
  echo "[m5] seed $s $(date +%T)"
  EEC_THREADS=8 .venv/bin/python scripts/run_experiment.py --config configs/cic2017_main.yaml --stage m5 --seed $s \
    > results/logs/m5_s$s.log 2>&1 || echo "[m5] FAILED seed $s"
done
.venv/bin/python scripts/aggregate_m5.py > results/logs/aggregate_m5.log 2>&1 || echo "[m5] FAILED aggregate"
.venv/bin/python scripts/make_figures.py --objective obj1 > /dev/null 2>&1
echo "[m5] done $(date +%T)"
