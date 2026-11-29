#!/usr/bin/env bash
# Paper 4 latency pass, runnable on any machine: latency only has to be measured consistently on ONE stated
# machine. Two steps:
#
#   scripts/timing_portable.sh pack [exp] [out.tar.gz]
#       on the training server: code at HEAD, requirements, the experiment's flow table and its Stage 1 /
#       Stage 2 models for every seed (~0.5 GB for cic2017_main) -> one tarball.
#   EEC_MACHINE=<name you choose> scripts/timing_portable.sh run [exp]
#       on the timing machine, inside the unpacked folder with a venv from requirements.lock at .venv:
#       waits until the machine is idle (1-min load < timing.start_below_load for 2 checks a minute apart),
#       pins the job to one core (EEC_CPU, default 2) with one thread, runs the timing stage for the 5 seeds
#       and the aggregate. Every row records machine_label, CPU model, physical / logical cores, governor,
#       RAM, library versions, affinity and the load during the run (src/eval/timing_env.py).
#
# Nothing is retrained or rescored; only latency / CPU cost is measured (src/eval/timing_eval.py).
set -uo pipefail
cd "$(dirname "$0")/.."
cmd=${1:?pack or run}; exp=${2:-cic2017_main}
PY=${PY:-.venv/bin/python}
case $cmd in
pack)
  out=${3:-timing_bundle_${exp}_$(git rev-parse --short HEAD).tar.gz}
  data=$($PY -c "import sys; sys.path.insert(0,'.'); from src.config import load_config, data_dir; print(data_dir(load_config('configs/$exp.yaml')))")
  models=$(ls -d results/$exp/seed*/stage1/models results/$exp/seed*/stage2/model)
  tmp=$(mktemp -d)
  git archive --format=tar --prefix=eec/ HEAD | tar -x -C "$tmp"
  git rev-parse --short HEAD > "$tmp/eec/COMMIT"
  mkdir -p "$tmp/eec/$data"
  cp "$data/flows_labelled.parquet" "$tmp/eec/$data/"
  for m in $models; do mkdir -p "$tmp/eec/$(dirname "$m")"; cp -r "$m" "$tmp/eec/$m"; done
  tar -czf "$out" -C "$tmp" eec && rm -rf "$tmp"
  echo "[pack] $out ($(du -h "$out" | cut -f1)): code $(git rev-parse --short HEAD), $data, $(echo "$models" | wc -l) model dirs"
  echo "[pack] on the timing machine: tar -xzf $out && cd eec && python3 -m venv .venv && .venv/bin/pip install -r requirements.lock"
  echo "[pack]   EEC_MACHINE=<name> scripts/timing_portable.sh run $exp"
  ;;
run)
  mkdir -p results/logs
  [ "${EEC_MACHINE:-}" ] || { echo "set EEC_MACHINE to a name for this machine (recorded with every row)"; exit 1; }
  THR=$($PY -c "import sys; sys.path.insert(0,'.'); from src.config import load_config; print(load_config('configs/$exp.yaml')['timing']['start_below_load'])")
  echo "[timing] $EEC_MACHINE: waiting for 1-min load < $THR on 2 checks $(date '+%F %T')"
  ok=0
  while [ $ok -lt 2 ]; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    if awk "BEGIN{exit !($load < $THR)}"; then ok=$((ok+1)); else ok=0; fi
    [ $ok -lt 2 ] && sleep 60
  done
  pin=""; command -v taskset > /dev/null && pin="taskset -c ${EEC_CPU:-2}"
  for s in 42 1 2 3 4; do
    echo "[timing] seed $s $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EEC_THREADS=1 \
      $pin $PY scripts/run_experiment.py --config configs/$exp.yaml --stage timing --seed $s \
      > results/logs/timing_${EEC_MACHINE}_s$s.log 2>&1 || echo "[timing] FAILED seed $s"
  done
  $PY scripts/aggregate_timing.py $exp | tee results/logs/aggregate_timing_${EEC_MACHINE}.log
  echo "[timing] done $(date '+%F %T'); results/timing_summary/ or timing_summary_$exp/ (machine $EEC_MACHINE)"
  ;;
*) echo "usage: $0 pack|run [exp]"; exit 1;;
esac
