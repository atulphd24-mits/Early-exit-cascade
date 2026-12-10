#!/usr/bin/env bash
# Archive results/ (not in git) as results_<commit>.tar.gz with a MANIFEST.md saying which folder feeds which
# paper table. Models and logs are included; the tarball goes to archives/ (ignored by git).
#   scripts/archive_results.sh [out_dir]
set -uo pipefail
cd "$(dirname "$0")/.."
out=${1:-archives}
commit=$(git rev-parse --short HEAD)
[ -n "$(git status --porcelain --untracked-files=no)" ] && commit="$commit-dirty"
mkdir -p "$out"
cat > results/MANIFEST.md <<MD
# results/ (Paper 4) — archive results_${commit}.tar.gz

Code: commit ${commit}. Archived $(date '+%F %T %Z').
CIC-IDS2017 flow table: data/processed/cic2017_g5_dd100r10 (a frame byte-identical to one within 100 us is
dropped, a TCP RST only within 10 us; configs/cic2017_main.yaml). Every CIC-IDS2017 number quotable from
this archive comes from that table unless the folder name starts with superseded_.

**Main model (Paper 4) = cic2017_dedup_notiming_k2** (no timing features at k <= 2); its summaries are the
*_cic2017_dedup_notiming_k2 folders. cic2017_main is the all-features model (ablation / reference); the folders
without a suffix (m5_summary/, m7_summary/, timing_summary/, seed_summary/) and every M6 / M8 table belong to it.
NetFlow / ACI and ToN-IoT results are final as frozen (main ACI variant: corrected denominator + skip guard).
Stage 2 = LightGBM only (stage2.score: lgbm, since 2026-12-09) for every main-model and CIC-IoT-2023 result; the
all-features model's folders keep the earlier stacked LightGBM + AE score. Headline calibration on both datasets =
static CRC (m5 "crc"; CIC-IoT: pooled calibration blocks; block bootstrap reference "cascade crc"); rolling CRC is a
secondary row, "full label feedback (upper bound)". NetFlow results are NetFlow v3 (nf_*_v3).

## Main model: headline tables

| Table / figure | Folder | Written by |
|---|---|---|
| Realised FAR vs alpha, detection, per day, worst day, per family, matched FAR (CIC-IDS2017) | m5_summary_cic2017_dedup_notiming_k2/ | scripts/aggregate_m5.py cic2017_dedup_notiming_k2 |
| Episode time-to-detect | m5_summary_cic2017_dedup_notiming_k2/episode_ttd.* | scripts/aggregate_m5.py cic2017_dedup_notiming_k2 |
| Baselines vs cascade (M7) | m7_summary_cic2017_dedup_notiming_k2/ | scripts/aggregate_m7.py cic2017_dedup_notiming_k2 |
| Paired block-bootstrap 95% CIs (episodes + 1-h benign blocks, 2000 draws), cascade vs union / full-flow / Stage 2 / heuristic / Guida / TRIAGE, alpha = 0.1% and 1% | m8_summary_cic2017_dedup_notiming_k2/ (paired_block_bootstrap: differences; block_bootstrap_values: each method) | scripts/block_bootstrap.py cic2017_dedup_notiming_k2 |
| ACI corrected denominator + skip guard on the main model (300 s / 3600 s triage delays), static / rolling / weighted CRC: overall and per-day FAR / alpha | m8_summary_cic2017_dedup_notiming_k2/online_far* | scripts/online_far.py cic2017_dedup_notiming_k2 |
| Guida et al. k = 3 WITH timing features under RTT matching (shortcut figure) | cic2017_main_guida_rtt/; external_baselines/rtt_matched.csv | scripts/run_experiment.py --config configs/cic2017_main_guida_rtt.yaml --stage external |
| Alert correlation (M6): alert reduction, false incidents / day, incident purity, type accuracy | m6_summary_cic2017_dedup_notiming_k2/ | scripts/aggregate_m6.py cic2017_dedup_notiming_k2 |
| External baselines (Guida et al. with the same features, TRIAGE), matched observed FAR | external_baselines/ | scripts/aggregate_external.py, scripts/matched_observed_far.py |
| Latency / CPU per flow, replay timing, correlation cost (idle, pinned, 1 thread) | timing_summary_cic2017_dedup_notiming_k2/; cic2017_dedup_notiming_k2/seed*/timing | scripts/timing_portable.sh run cic2017_dedup_notiming_k2 |
| Core scaling: sharded replay on 1 / 4 / 12 physical cores, throughput, latency, efficiency | core_scaling/ | scripts/core_scaling.py |
| **Paper 4 package (Computer Networks): headline tables T0a / T0b, final tables T1-T9, figures F1-F5 (vector PDF + PNG + data CSV), method details; see paper4/README.md** | paper4/ | scripts/paper4_package.py |
| CIC-IoT-2023: per-class labels, manifest, split counts | ciciot2023/sanity/ | scripts/run_experiment.py --stage prepare (src/data/ciciot.py) |
| CIC-IoT-2023: leakage check (rule a vs rule b) | ciciot2023/leakage/ | scripts/ciciot_leakage.py |
| CIC-IoT-2023: Stage 1 feature importance at k = 1 (gain, mean abs SHAP on 20k test flows; overall and the 5 largest classes; header-derived features flagged) | ciciot2023/importance/ | scripts/ciciot_importance.py |
| CIC-IoT-2023: cascade vs Guida, overall / per class, FAR on Benign_Final vs background, bootstrap CIs, matched observed FAR + crossover, capture-boundary FAR | ciciot2023/report/ | scripts/ciciot_report.py (decide <seed>, aggregate) |

Only for the all-features model (cic2017_main): m8_summary/ (online FAR with total-denominator ACI / PID, frontier,
heuristic stress test, CRC diagnostics, its own block bootstrap), LOAO, offline seed summary.

## All-features model (cic2017_main) and supporting analyses

## Paper 4, objective 1 (obj1): accuracy / false-alarm control

| Table / figure | Folder | Written by |
|---|---|---|
| Offline cascade, Stage 1 / Stage 2 headline, per family (M5 base) | seed_summary/ | scripts/aggregate_seeds.py cic2017_main |
| Realised FAR vs alpha, overall, per day, worst day; detection (M5) | m5_summary/overall.*, per_day, worst_day, per_family, matched_far* | scripts/aggregate_m5.py |
| Alert reduction, incidents / day, type accuracy (M6; correlation is a simple supporting component, its main contribution belongs to a separate paper) | m6_summary/ | scripts/aggregate_m6.py |
| Baselines vs cascade (M7) | m7_summary/ | scripts/aggregate_m7.py |
| Frontier, heuristic baselines, LOAO Stage 2 components (M8) | m8_summary/frontier.*, heuristic_*, loao_stage2_components | scripts/m8_report.py |
| Online / rolling / weighted CRC FAR, lambda trace (M8) | m8_summary/online_far* | scripts/online_far.py |
| Paired block-bootstrap CIs (M8) | m8_summary/paired_block_bootstrap.csv | scripts/block_bootstrap.py |
| CRC diagnostics (drift, per day, calibration dedup) | m8_summary/crc_diag_* | scripts/crc_diagnostics.py |
| NetFlow stress test, ACI variants (main: corrected + skip, no bound; bound = ablation) | netflow_summary/stress.csv, periods.csv; nf_*/ per seed | scripts/aggregate_netflow.py |
| Duplicate-frame rule: per-family packet loss, per capture, RST sensitivity (Stage 2, seed 42) | dedup_audit/family_loss.csv, per_capture.csv, rst_sensitivity.csv | scripts/dedup_family_loss.py, scripts/rst_sensitivity.py |
| External baselines (Guida et al. RF on first k packets, TRIAGE) next to the cascade, both objectives; Guida with the main model's features, k chosen on validation (two rules) / oracle, RTT-matched | external_baselines/summary.csv, rtt_matched.csv, matched_observed_far.csv (scripts/matched_observed_far.py); cic2017_dedup_notiming_k2/seed*/external (main model), cic2017_main/seed*/external (TRIAGE) | scripts/run_experiment.py --stage external, scripts/aggregate_external.py |
| Per-episode comparison: cascade vs Guida k = 3, provisional dismissal | episode_compare/ | scripts/episode_compare.py |
| Open questions raised after the scope freeze | OPEN_QUESTIONS.md | - |
| Figures | figures/obj1, figures/obj2 | scripts/make_figures.py --objective all |

## Paper 4, objective 2 (obj2): response time / early exit

| Table / figure | Folder | Written by |
|---|---|---|
| Episode time-to-detect | m5_summary/episode_ttd.* | scripts/aggregate_m5.py |
| Latency / CPU cost per flow, replay timing, correlation cost (machine, CPU, cores, load, git commit in every row) | timing_summary/; cic2017_main/seed*/timing | scripts/timing_portable.sh run, scripts/aggregate_timing.py |
| Network-distance (RTT) check: gap / RTT distributions, k = 2 importance, LAN->LAN and RTT-matched evaluation with host-pair CIs, split counts, per-family episodes | rtt_check/ | scripts/rtt_check.py |
| RTT-check variants (1 ms, no timing at k <= 2, RTT-normalised) | cic2017_dedup_q1ms, cic2017_dedup_notiming_k2, cic2017_dedup_q1ms_notiming_k2, cic2017_dedup_rttnorm, cic2017_dedup_q1ms_rttnorm | scripts/run_train_chains.sh |

## Per-experiment folders

results/<experiment>/seed<N>/ holds the per-seed stage outputs (stage1/, stage2/ with models, offline, m5, m6,
m7, loao, timing) that every summary above is aggregated from. cic2017_main is the headline experiment.

## Not for quoting

- superseded_captured/: captured flow table (mirror duplicates on LAN traffic). Comparison only.
- superseded_dd100/: first deduplicated table (RSTs deduplicated too; removed genuine attacker RSTs).
- Any other cic2017_* folder not listed above was computed before the dedup-default switch and is in
  superseded_captured/; ablations not re-run on the new table are not in this archive's quotable set.
- logs/: run logs.
MD
tar -czf "$out/results_${commit}.tar.gz" results
echo "[archive] $out/results_${commit}.tar.gz ($(du -h "$out/results_${commit}.tar.gz" | cut -f1)), manifest results/MANIFEST.md"
