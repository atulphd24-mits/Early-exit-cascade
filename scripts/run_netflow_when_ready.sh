#!/usr/bin/env bash
# Milestone 8, item 3: NetFlow stress test. Waits until each dataset folder named in its config
# holds CSV/Parquet files, then runs --stage netflow (seed 42), smallest dataset first. Detached-safe.
# Args: config names (default: the v3 datasets, which carry flow timestamps).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/logs
for name in ${@:-nf_unsw_nb15_v3 nf_ton_iot_v3 nf_cse_cic_ids2018_v3}; do
  dir=$(grep -m1 "path:" configs/$name.yaml | awk '{print $2}')
  echo "[nf] waiting for $dir $(date '+%F %T')"
  until [ -n "$(find "$dir" \( -name '*.csv' -o -name '*.parquet' \) 2>/dev/null | head -1)" ]; do sleep 300; done
  prev=-1   # let a copy or unzip in progress finish: size unchanged over 2 minutes
  while size=$(du -sb "$dir" | cut -f1); [ "$size" != "$prev" ]; do prev=$size; sleep 120; done
  echo "[nf] $name start $(date '+%F %T')"
  EEC_THREADS=16 $PY scripts/run_experiment.py --config configs/$name.yaml --stage netflow --seed 42 \
    > $LOG/netflow_$name.log 2>&1 || echo "[nf] FAILED $name"
  echo "[nf] $name done $(date '+%F %T')"
done
echo "[nf] all done $(date '+%F %T')"
