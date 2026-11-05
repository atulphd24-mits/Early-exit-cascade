#!/usr/bin/env bash
# Re-parse without duplicate frames into a separate data folder, then the three dedup variants.
set -uo pipefail
cd "$(dirname "$0")/.."
export EEC_THREADS=${EEC_THREADS:-6}
nice -n 10 .venv/bin/python scripts/run_experiment.py --config configs/cic2017_dedup.yaml --stage prepare \
  > results/logs/cic2017_dedup_prepare.log 2>&1 || { echo "[dedup] FAILED prepare"; exit 1; }
echo "[dedup] prepared $(date +%T)"
for c in cic2017_dedup cic2017_dedup_q100ms cic2017_dedup_notiming; do scripts/run_ablation_variant.sh $c & done
wait
echo "[dedup] done $(date +%T)"
