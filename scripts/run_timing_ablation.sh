#!/usr/bin/env bash
# Paper 4 timing ablation: Stage 1, Stage 2, M5 and M7 per variant and seed. Variants run in parallel;
# seed 42 comes first so the direction of the result is known early. Latency is not measured here.
# Run detached:  setsid nohup scripts/run_timing_ablation.sh > results/logs/timing_ablation.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export EEC_THREADS=${EEC_THREADS:-7} OMP_NUM_THREADS=${EEC_THREADS:-7}
PY=".venv/bin/python"
LOG=results/logs
chain() {
  for seed in 42 1 2 3 4; do
    for stage in stage1 stage2 m5 m7; do
      echo "[ablation] $1 s$seed $stage $(date +%T)"
      nice -n 10 $PY scripts/run_experiment.py --config configs/$1.yaml --stage $stage --seed $seed \
        > "$LOG/$1_${stage}_s$seed.log" 2>&1 || { echo "[ablation] FAILED $1 s$seed $stage"; break; }
    done
  done
}
for c in cic2017_notiming cic2017_q1ms cic2017_q10ms; do chain $c & done
wait
echo "[ablation] done $(date +%T)"
