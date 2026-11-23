#!/usr/bin/env bash
# Make the deduplicated flow table the default for CIC-IDS2017 and re-run everything that depends on it.
# Duplicate rule (src/data/pcap_flows.py): drop a frame byte-identical (whole frame, checksums included) to one
# within 100 us; TCP RSTs only within 10 us. Table: data/processed/cic2017_g5_dd100r10 (built by
#   run_experiment.py --config configs/cic2017_dedup.yaml --stage prepare). Then:
#  1. per-family packet loss (scripts/dedup_family_loss.py);
#  2. moves captured-table results to results/superseded_captured/ and results on the earlier dedup table
#     (every frame within 100 us, RSTs included) to results/superseded_dd100/, each with a README;
#  3. sets the rule in configs/cic2017_main.yaml (every cic2017_* config extends it);
#  4. cic2017_main, 5 seeds (two chains): stage1, stage2, offline, m5, m6, m7; loao on seed 42; M5-M8 aggregates
#     and figures;
#  5. latency: timing stage on the final cic2017_main models, idle server, one pinned core, machine label
#     EEC_MACHINE (default training-server); every row records CPU model, cores, load and git commit;
#  6. retrains the RTT-check variants on the new table and re-runs scripts/rtt_check.py;
#  7. archives results/ as results_<commit>.tar.gz with MANIFEST.md (scripts/archive_results.sh).
# Detached-safe:
#   setsid nohup scripts/run_dedup_default.sh > results/logs/dedup_default.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export EEC_THREADS=${EEC_THREADS:-8} OMP_NUM_THREADS=${EEC_THREADS:-8}
TABLE=data/processed/cic2017_g5_dd100r10
until [ -f $TABLE/flows_labelled.parquet ] && ! pgrep -f "stage prepare" > /dev/null; do sleep 60; done
echo "[dd] start $(date '+%F %T'), code $(git rev-parse --short HEAD)"
$PY scripts/dedup_family_loss.py 0.5 | tee results/logs/dedup_family_loss.log

SUP=results/superseded_captured
mkdir -p $SUP
for d in results/cic2017_* results/{m5_summary,m6_summary,m7_summary,m8_summary,seed_summary,timing_summary,timing_ablation,artefact_test,figures,grace_comparison} results/stage1_comparison.*; do
  [ -e "$d" ] || continue
  case "$(basename "$d")" in cic2017_dedup*) continue;; esac
  mv "$d" $SUP/ && echo "[dd] moved $d -> $SUP"
done
cat > $SUP/README.md <<'MD'
# Superseded: CIC-IDS2017 results on the captured flow table

Everything in this folder was computed on the flow table built from the PCAPs as captured. In that table,
benign LAN -> LAN traffic carries capture-side duplicate frames: packet 2 is a byte-identical copy of
packet 1 about 3 us later (98% of LAN TCP flows, 69% of LAN UDP flows, no attack flows), which the
2-packet early exit used as a shortcut (results/superseded_dd100/rtt_check/).

From 2026-11-23 the deduplicated table is the default for all CIC-IDS2017 results: a frame byte-identical
to one within 100 us is dropped, a TCP RST only within 10 us (configs/cic2017_main.yaml). Do not quote
numbers from this folder except as the "captured table" comparison.
MD
SUP2=results/superseded_dd100
mkdir -p $SUP2
for d in results/cic2017_dedup* results/rtt_check; do
  [ -e "$d" ] && mv "$d" $SUP2/ && echo "[dd] moved $d -> $SUP2"
done
cat > $SUP2/README.md <<'MD'
# Superseded: CIC-IDS2017 results on the first deduplicated table (data/processed/cic2017_g5_dd100)

That table dropped every frame byte-identical to one within 100 us, TCP RSTs included. It also removed
genuine identical RST pairs from the attacker (DoS_Slowhttptest 1.0%, DoS_Slowloris 0.49%, DoS_GoldenEye
0.22% of packets; results/dedup_audit/family_loss.csv). The default table since 2026-11-23 keeps RSTs unless
they are within 10 us. rtt_check/ here holds both the captured-table and this table's rows (column flow_table).
MD
if ! grep -q "dedup_window_us" configs/cic2017_main.yaml; then cat >> configs/cic2017_main.yaml <<'YML'

flows:
  # Default since 2026-11-23: capture-side duplicate frames dropped, i.e. a frame byte-identical (checksums
  # included) to one within 100 us; TCP RSTs only within 10 us (src/data/pcap_flows.py,
  # results/dedup_audit/). Earlier results: results/superseded_captured/, results/superseded_dd100/.
  dedup_window_us: 100
  dedup_rst_window_us: 10
YML
fi
[ "$($PY -c "import sys; sys.path.insert(0,'.'); from src.config import load_config, data_dir; print(data_dir(load_config('configs/cic2017_main.yaml')))")" = $TABLE ] \
  || { echo "[dd] ABORT: cic2017_main does not resolve to $TABLE"; exit 1; }
echo "[dd] config switched $(date +%T)"

chain() {
  for seed in "$@"; do
    for stage in stage1 stage2 offline m5 m6 m7; do
      echo "[dd] main s$seed $stage $(date +%T)"
      nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_main.yaml --stage $stage --seed $seed \
        > results/logs/dd_main_${stage}_s$seed.log 2>&1 || { echo "[dd] FAILED main s$seed $stage"; break; }
    done
  done
}
chain 42 1 2 & chain 3 4 &
wait
echo "[dd] main loao s42 $(date +%T)"
nice -n 10 $PY scripts/run_experiment.py --config configs/cic2017_main.yaml --stage loao --seed 42 \
  > results/logs/dd_main_loao_s42.log 2>&1 || echo "[dd] FAILED loao"
for s in aggregate_seeds aggregate_m5 aggregate_m6 aggregate_m7 m8_report online_far block_bootstrap crc_diagnostics; do
  echo "[dd] $s $(date +%T)"
  args=""; [ $s = aggregate_seeds ] && args="cic2017_main"
  nice -n 10 $PY scripts/$s.py $args > results/logs/dd_$s.log 2>&1 || echo "[dd] FAILED $s"
done
$PY scripts/make_figures.py --objective all > results/logs/dd_make_figures.log 2>&1 || echo "[dd] FAILED make_figures"
echo "[dd] headline done $(date +%T)"

echo "[dd] latency $(date +%T)"
EEC_MACHINE=${EEC_MACHINE:-training-server} scripts/timing_portable.sh run cic2017_main \
  > results/logs/dd_timing.log 2>&1 || echo "[dd] FAILED timing"
tail -3 results/logs/dd_timing.log
echo "[dd] latency done $(date +%T)"

VARS="cic2017_dedup_q1ms cic2017_dedup_notiming_k2 cic2017_dedup_q1ms_notiming_k2 cic2017_dedup_rttnorm cic2017_dedup_q1ms_rttnorm"
EEC_THREADS=6 scripts/run_train_chains.sh $VARS > results/logs/dd_train_variants.log 2>&1
grep FAILED results/logs/dd_train_variants.log && echo "[dd] variant training had failures"
mem() { until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge $((20 * 1024 * 1024)) ]; do sleep 60; done; }
for cmd in dist importance; do
  mem; echo "[dd] rtt $cmd $(date +%T)"
  nice -n 10 $PY scripts/rtt_check.py $cmd > results/logs/dd_rtt_$cmd.log 2>&1 || echo "[dd] FAILED rtt $cmd"
done
for e in cic2017_main $VARS; do
  mem; echo "[dd] rtt eval $e $(date +%T)"
  nice -n 10 $PY scripts/rtt_check.py eval $e > results/logs/dd_rtt_eval_$e.log 2>&1 || echo "[dd] FAILED rtt eval $e"
done
for cmd in eval_summary counts episodes; do
  mem; echo "[dd] rtt $cmd $(date +%T)"
  nice -n 10 $PY scripts/rtt_check.py $cmd > results/logs/dd_rtt_$cmd.log 2>&1 || echo "[dd] FAILED rtt $cmd"
done
echo "[dd] rtt done $(date +%T)"

scripts/archive_results.sh > results/logs/dd_archive.log 2>&1 || echo "[dd] FAILED archive"
tail -2 results/logs/dd_archive.log
echo "[dd] done $(date '+%F %T')"
