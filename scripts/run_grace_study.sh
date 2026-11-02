#!/usr/bin/env bash
# Option B study: re-parse with post-close grace 1 / 5 / 30 s, then Milestones 2-4 for each.
# grace 0 (the original pipeline) is results/cic2017_grace0, already computed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/logs
mkdir -p "$LOG"

echo "[study] parsing grace 1 / 5 / 30 in parallel $(date +%T)"
for c in cic2017_grace1 cic2017_main cic2017_grace30; do
  $PY scripts/run_experiment.py --config configs/$c.yaml --stage parse > "$LOG/parse_$c.log" 2>&1 &
done
wait
echo "[study] parsing done $(date +%T)"

for c in cic2017_main cic2017_grace1 cic2017_grace30; do
  for stage in prepare stage1 stage2; do
    echo "[study] $c $stage $(date +%T)"
    $PY scripts/run_experiment.py --config configs/$c.yaml --stage $stage > "$LOG/${stage}_$c.log" 2>&1
  done
done
echo "[study] cic2017_allfeat stage1 $(date +%T)"
$PY scripts/run_experiment.py --config configs/cic2017_allfeat.yaml --stage stage1 --force > "$LOG/stage1_cic2017_allfeat.log" 2>&1
echo "[study] done $(date +%T)"
