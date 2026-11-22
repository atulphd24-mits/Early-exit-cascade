#!/usr/bin/env bash
# NetFlow v3 stress test over 5 seeds (traffic-time ACI), then the seed aggregate. Detached-safe:
#   setsid nohup scripts/run_netflow_seeds.sh [name:seed ...] > results/logs/netflow_seeds.log 2>&1 &
# Without arguments every dataset x seed runs. Each run waits until MemAvailable >= NF_MIN_FREE_GB
# (ToN-IoT peaks near 15 GB; on 11-18 the runs were OOM-killed next to other jobs).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MIN_KB=$(( ${NF_MIN_FREE_GB:-24} * 1024 * 1024 ))
runs=("$@")
if [ ${#runs[@]} -eq 0 ]; then
  for name in nf_unsw_nb15_v3 nf_cse_cic_ids2018_v3 nf_ton_iot_v3 nf_ton_iot_v3_clean nf_ton_iot_v3_clean_port; do
    for seed in 42 1 2 3 4; do runs+=("$name:$seed"); done
  done
fi
for r in "${runs[@]}"; do
  name=${r%%:*}; seed=${r##*:}
  until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge "$MIN_KB" ]; do sleep 60; done
  echo "[nf] $name s$seed $(date +%T) free $(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1048576 )) GB"
  nice -n 10 $PY scripts/run_experiment.py --config configs/$name.yaml --stage netflow --seed $seed \
    > results/logs/netflow_${name}_s$seed.log 2>&1 || echo "[nf] FAILED $name s$seed"
done
$PY scripts/aggregate_netflow.py > results/logs/aggregate_netflow.log 2>&1 || echo "[nf] FAILED aggregate"
echo "[nf] done $(date +%T)"
