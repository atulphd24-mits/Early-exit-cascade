#!/usr/bin/env bash
# Make the deduplicated flow table (duplicate frames dropped, flows.dedup_window_us = 100) the default for
# CIC-IDS2017 and re-run the headline results on it. Waits for the NetFlow batch and the RTT follow-up, then:
#  1. moves every captured-table CIC-IDS2017 result to results/superseded_captured/ (with a README);
#  2. sets flows.dedup_window_us: 100 in configs/cic2017_main.yaml (every cic2017_* config extends it);
#  3. cic2017_main, 5 seeds (two parallel chains): stage1, stage2, offline, m5, m6, m7; loao on seed 42;
#  4. the M5-M8 aggregates and figures.
# The idle-server timing stage is not re-run here (it needs an idle machine). Detached-safe:
#   setsid nohup scripts/run_dedup_default.sh > results/logs/dedup_default.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export EEC_THREADS=${EEC_THREADS:-8} OMP_NUM_THREADS=${EEC_THREADS:-8}
until grep -q "\[nf\] done" results/logs/netflow_seeds.log && grep -q "\[followup\] done" results/logs/rtt_followup.log; do sleep 120; done
echo "[dd] start $(date +%T)"

SUP=results/superseded_captured
mkdir -p $SUP
for d in results/cic2017_* results/{m5_summary,m6_summary,m7_summary,m8_summary,seed_summary,timing_summary,timing_ablation,artefact_test,figures,grace_comparison} results/stage1_comparison.*; do
  [ -e "$d" ] || continue
  case "$(basename "$d")" in cic2017_dedup*) continue;; esac
  mv "$d" $SUP/ && echo "[dd] moved $d"
done
cat > $SUP/README.md <<'MD'
# Superseded: CIC-IDS2017 results on the captured flow table

Everything in this folder was computed on the flow table built from the PCAPs as captured. In that table,
benign LAN -> LAN traffic carries capture-side duplicate frames: packet 2 is a byte-identical copy of
packet 1 about 3 us later (98% of LAN TCP flows, 69% of LAN UDP flows, no attack flows), which the
2-packet early exit used as a shortcut (results/rtt_check/).

From 2026-11-22 the deduplicated table (flows.dedup_window_us = 100, set in configs/cic2017_main.yaml)
is the default for all CIC-IDS2017 results. Do not quote numbers from this folder except as the
"captured table" comparison. results/rtt_check/ keeps both tables side by side (column flow_table),
and results/cic2017_dedup* were always on the deduplicated table.
MD
grep -q "dedup_window_us" configs/cic2017_main.yaml || cat >> configs/cic2017_main.yaml <<'YML'

flows:
  # Default since 2026-11-22: capture-side duplicate frames dropped (byte-identical frame within 100 us,
  # src/data/pcap_flows.py). Captured-table results: results/superseded_captured/.
  dedup_window_us: 100
YML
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
echo "[dd] done $(date +%T)"
