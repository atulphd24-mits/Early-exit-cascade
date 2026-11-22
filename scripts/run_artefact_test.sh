#!/usr/bin/env bash
# Artefact test: train the host-feature reference (cic2017_allfeat: Stage 1 + Stage 2, 5 seeds), then
# the per-family cascade comparison over main / timing / host-feature variants. Detached-safe:
#   setsid nohup scripts/run_artefact_test.sh > results/logs/artefact_test.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export EEC_THREADS=${EEC_THREADS:-8} OMP_NUM_THREADS=${EEC_THREADS:-8}
PY=.venv/bin/python
for seed in 42 1 2 3 4; do
  for stage in stage1 stage2; do
    [ "$stage" = stage1 ] && [ -f results/cic2017_allfeat/seed$seed/stage1/models/per_k/meta.json ] && continue
    [ "$stage" = stage2 ] && [ -e results/cic2017_allfeat/seed$seed/stage2/model ] && continue
    echo "[artefact] allfeat s$seed $stage $(date +%T)"
    nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_allfeat.yaml --stage $stage --seed $seed \
      > results/logs/cic2017_allfeat_${stage}_s$seed.log 2>&1 || { echo "[artefact] FAILED allfeat s$seed $stage"; break; }
  done
done
echo "[artefact] families $(date +%T)"
nice -n 10 $PY scripts/artefact_test.py families > results/logs/artefact_families.log 2>&1 || echo "[artefact] FAILED families"
echo "[artefact] done $(date +%T)"
