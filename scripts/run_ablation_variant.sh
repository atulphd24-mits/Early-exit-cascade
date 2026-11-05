#!/usr/bin/env bash
# One ablation config over the 5 seeds: Stage 1, Stage 2, M5, M7.  Usage: run_ablation_variant.sh <config>
set -uo pipefail
cd "$(dirname "$0")/.."
export EEC_THREADS=${EEC_THREADS:-6} OMP_NUM_THREADS=${EEC_THREADS:-6}
for seed in 42 1 2 3 4; do
  for stage in stage1 stage2 m5 m7; do
    echo "[ablation] $1 s$seed $stage $(date +%T)"
    nice -n 10 .venv/bin/python scripts/run_experiment.py --config configs/$1.yaml --stage $stage --seed $seed \
      > "results/logs/$1_${stage}_s$seed.log" 2>&1 || { echo "[ablation] FAILED $1 s$seed $stage"; break; }
  done
done
echo "[ablation] done $1 $(date +%T)"
