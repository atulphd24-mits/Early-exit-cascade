#!/usr/bin/env bash
# Re-run main-model M7 for seeds whose run failed before the per-k column fix, then re-aggregate the Guida checks.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export EEC_THREADS=8 OMP_NUM_THREADS=8
until grep -q "\[mm\] done" results/logs/main_m5m7.log; do sleep 30; done
for s in $(grep -o "FAILED s[0-9]* m7" results/logs/main_m5m7.log | grep -o "s[0-9]*" | tr -d s); do
  echo "[m7fix] s$s $(date +%T)"
  nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_dedup_notiming_k2.yaml --stage m7 --seed $s \
    > results/logs/main_nt2_m7_s$s.log 2>&1 || echo "[m7fix] FAILED s$s"
done
until grep -q "\[gc\] done" results/logs/guida_checks.log; do sleep 30; done
$PY scripts/aggregate_external.py > results/logs/aggregate_external.log 2>&1 || echo "[m7fix] FAILED aggregate"
echo "[m7fix] done $(date +%T)"
