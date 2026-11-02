#!/usr/bin/env bash
# Milestone 6 review: re-run M5 (fallback/day, false alerts/day, matched-FAR curve) and M6
# (primary key, incident purity, full alpha sweep) for all seeds; aggregate; redraw figures.
cd "$(dirname "$0")/.."
for stage in m5 m6; do
  for s in 42 1 2 3 4; do
    echo "[review] $stage seed $s $(date +%T)"
    EEC_THREADS=12 .venv/bin/python scripts/run_experiment.py --config configs/cic2017_main.yaml --stage $stage --seed $s \
      > results/logs/${stage}_s$s.log 2>&1 || echo "[review] FAILED $stage seed $s"
  done
done
.venv/bin/python scripts/aggregate_m5.py > results/logs/aggregate_m5.log 2>&1 || echo "[review] FAILED aggregate_m5"
.venv/bin/python scripts/aggregate_m6.py > results/logs/aggregate_m6.log 2>&1 || echo "[review] FAILED aggregate_m6"
echo "[review] done $(date +%T)"
