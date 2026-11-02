#!/usr/bin/env bash
# Milestone 8, CIC-IDS2017 part: M7 with per-day rows + heuristic sweep (5 seeds), then
# leave-one-attack-out with the Stage 2 component comparison (seed 42). Detached-safe.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for s in 42 1 2 3 4; do
  echo "[m8] m7 seed $s $(date +%T)"
  EEC_THREADS=8 $PY scripts/run_experiment.py --config configs/cic2017_main.yaml --stage m7 --seed $s \
    > results/logs/m7_s$s.log 2>&1 || echo "[m8] FAILED m7 seed $s"
done
$PY scripts/aggregate_m7.py > results/logs/aggregate_m7.log 2>&1 || echo "[m8] FAILED aggregate_m7"
echo "[m8] loao seed 42 $(date +%T)"
EEC_THREADS=8 $PY scripts/run_experiment.py --config configs/cic2017_main.yaml --stage loao --seed 42 \
  > results/logs/loao_components_s42.log 2>&1 || echo "[m8] FAILED loao"
echo "[m8] done $(date +%T)"
