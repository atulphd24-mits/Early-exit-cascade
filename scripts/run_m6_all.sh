#!/usr/bin/env bash
# Milestone 6 for all 5 seeds (type head trained per seed), then the aggregate. Detached-safe.
cd "$(dirname "$0")/.."
for s in 42 1 2 3 4; do
  echo "[m6] seed $s $(date +%T)"
  EEC_THREADS=12 .venv/bin/python scripts/run_experiment.py --config configs/cic2017_main.yaml --stage m6 --seed $s \
    > results/logs/m6_s$s.log 2>&1 || echo "[m6] FAILED seed $s"
done
echo "[m6] done $(date +%T)"
