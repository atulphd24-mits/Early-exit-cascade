#!/usr/bin/env bash
# Paper 4 headline curve: Stage 1 + Stage 2 for the host-feature variants at 1 / 10 / 100 ms (5 seeds, one
# chain per resolution), then `artefact_test.py curve` over all 12 variants. Detached-safe:
#   setsid nohup scripts/run_artefact_curve.sh > results/logs/artefact_curve.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export EEC_THREADS=${EEC_THREADS:-6} OMP_NUM_THREADS=${EEC_THREADS:-6}
PY=.venv/bin/python
chain() {
  for exp in "$@"; do
    for seed in 42 1 2 3 4; do
      for stage in stage1 stage2; do
        echo "[curve] $exp s$seed $stage $(date +%T)"
        nice -n 10 $PY scripts/run_experiment.py --config configs/$exp.yaml --stage $stage --seed $seed \
          > results/logs/${exp}_${stage}_s$seed.log 2>&1 || { echo "[curve] FAILED $exp s$seed $stage"; break; }
      done
    done
  done
}
for q in q1ms q10ms q100ms; do chain cic2017_allfeat_$q cic2017_dport_$q & done
wait
echo "[curve] curve $(date +%T)"
nice -n 10 $PY scripts/artefact_test.py curve > results/logs/artefact_curve_table.log 2>&1 || echo "[curve] FAILED curve"
echo "[curve] done $(date +%T)"
