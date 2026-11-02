#!/usr/bin/env bash
# Pre-Milestone-5 batch (Milestone 4 review decisions):
#   1. re-flag ambiguous labels (prepare on the grace-5 s data; parsing is cached)
#   2. 5 seeds x {main (ambiguous excluded), keepamb (kept), dport (Stage 1 + dst port)}:
#      Stage 1, Stage 2, offline cascade; randomised conformal ties
#   3. leave-one-attack-out on main, seed 42
#   4. aggregate mean +/- std
# Run detached:  setsid nohup scripts/run_premilestone5.sh > results/logs/premilestone5.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/logs
mkdir -p "$LOG"
run() {  # config stage [seed]
  local tag="$1_$2${3:+_s$3}"
  echo "[batch] $tag $(date +%T)"
  $PY scripts/run_experiment.py --config configs/$1.yaml --stage $2 ${3:+--seed $3} > "$LOG/$tag.log" 2>&1 \
    || echo "[batch] FAILED $tag"
}
[ "${SKIP_PREPARE:-0}" = 1 ] || run cic2017_main prepare
for seed in 42 1 2 3 4; do
  for c in cic2017_main cic2017_keepamb cic2017_dport; do
    run $c stage1 $seed
    run $c stage2 $seed
    run $c offline $seed
  done
done
run cic2017_main loao 42
echo "[batch] aggregate $(date +%T)"
$PY scripts/aggregate_seeds.py cic2017_main cic2017_keepamb cic2017_dport > "$LOG/aggregate_seeds.log" 2>&1 || echo "[batch] FAILED aggregate"
echo "[batch] done $(date +%T)"
