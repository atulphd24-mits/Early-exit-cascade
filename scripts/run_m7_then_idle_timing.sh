#!/usr/bin/env bash
# 1) wait for the M5/M6 review re-runs; 2) tag existing timing CSVs provisional; 3) M7 for 5 seeds;
# 4) wait for an idle server (no paper2_final, no other experiment, 1-min load < start threshold for
#    2 consecutive checks); 5) timing-only pass for 5 seeds, single-threaded; 6) aggregate; 7) figures.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/logs
until grep -q "\[review\] done" $LOG/m5_m6_review.log 2>/dev/null; do sleep 30; done
echo "[final] review re-runs done $(date '+%F %T')"
$PY scripts/tag_provisional_timing.py
for s in 42 1 2 3 4; do
  echo "[final] m7 seed $s $(date +%T)"
  EEC_THREADS=12 $PY scripts/run_experiment.py --config configs/cic2017_main.yaml --stage m7 --seed $s \
    > $LOG/m7_s$s.log 2>&1 || echo "[final] FAILED m7 seed $s"
done
$PY scripts/aggregate_m7.py > $LOG/aggregate_m7.log 2>&1 || echo "[final] FAILED aggregate_m7"
THR=$($PY -c "import sys; sys.path.insert(0,'.'); from src.config import load_config; print(load_config('configs/cic2017_main.yaml')['timing']['start_below_load'])")
echo "[final] waiting for an idle server (load < $THR, no paper2_final / experiments) $(date '+%F %T')"
ok=0
while [ $ok -lt 2 ]; do
  sleep 60
  busy=$(pgrep -f "paper2_final|scripts/run_experiment.py" | wc -l)
  load=$(cut -d' ' -f1 /proc/loadavg)
  if [ "$busy" -eq 0 ] && awk "BEGIN{exit !($load < $THR)}"; then ok=$((ok+1)); else ok=0; fi
done
echo "[final] server idle (load $(cut -d' ' -f1 /proc/loadavg)) $(date '+%F %T'); timing pass"
for s in 42 1 2 3 4; do
  echo "[final] timing seed $s $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EEC_THREADS=1 \
    $PY scripts/run_experiment.py --config configs/cic2017_main.yaml --stage timing --seed $s \
    > $LOG/timing_s$s.log 2>&1 || echo "[final] FAILED timing seed $s"
done
$PY scripts/aggregate_timing.py > $LOG/aggregate_timing.log 2>&1 || echo "[final] FAILED aggregate_timing"
$PY scripts/make_figures.py --objective all > $LOG/make_figures.log 2>&1 || echo "[final] FAILED figures"
echo "[final] done $(date '+%F %T')"
