# Conformal early-exit cascade for SIEM

Stage 1 (LightGBM) scores each flow after every packet k = 1..20. A class-conditional
split-conformal set decides whether to alert, dismiss or wait for another packet. Flows still
ambiguous at k_max go to Stage 2 (full-flow LightGBM; Paper 4 uses LightGBM only, `stage2.score: lgbm`). The false-alarm
budget alpha is split across all exits, so the end-to-end false-alarm rate stays at or below
alpha. Alerts are then deduplicated and correlated by a simple supporting component (the main
alert-correlation contribution belongs to a separate paper).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # CPU-only torch
# exact versions: requirements.lock
```

## Layout

- `src/data`: PCAP to flows, per-packet prefix features, label join, time-ordered splits
- `src/models`: Stage 1 and Stage 2 models, autoencoder
- `src/conformal`: class-conditional conformal, rolling calibration, alpha allocation, CRC
- `src/cascade`: decision policy, streaming replay, timing
- `src/correlation`: alert deduplication and sliding-window grouping (a simple supporting component, not a
  contribution of this paper)
- `src/baselines`, `src/eval`, `scripts/`, `tests/`, `configs/`

Splits are always time-ordered and never random. Inference is timed with `n_jobs=1`.

## Design decisions

These were open before Milestone 2 and are now settled (see `configs/base.yaml`, `configs/cic2017_main.yaml`):

- Split protocol: within-day time blocks (`splits.protocol: within_day_blocks`), 60/10/10/20, 60 s embargo
- The dismiss-exit miss budget: delta = 0.05
- Stage 2 input for long flows: the full flow (`stage2.input: full_flow`); the K2-packet prefix is reserved
- A multi-class type head for correlation: yes (`src/models/type_head.py`, used by Milestone 6)
- The label source: BCCC-CIC-IDS-2017 (no Engelen et al. CSVs were available)
- Main model (Paper 4): no timing features at k <= 2 (`configs/cic2017_dedup_notiming_k2.yaml`); NetFlow ACI main
  variant: corrected denominator + skip guard (bound = ablation); autoencoder: negative ablation only
- Stage 2 score (since 2026-12-09): **LightGBM only** (`stage2.score: lgbm` in `configs/base.yaml`): the
  probability of the saved Stage 2 LightGBM, nothing retrained. The autoencoder is still trained for the LOAO ablation
  only. Main-model results (CIC-IDS2017 and CIC-IoT-2023) were re-evaluated with it (`scripts/run_lgbm_static.sh`);
  all-features-model results (`cic2017_main`: m5_summary/, m6_summary/, m7_summary/, m8_summary/, seed_summary/,
  LOAO) still carry the earlier stacked LightGBM + AE score
- Headline calibration (both datasets, since 2026-12-09): **static CRC** (m5 method `crc`; CIC-IoT: pooled
  calibration blocks). It is deployable as it stands: it needs no labels on dismissed flows. **Rolling CRC** (`crc_rolling`) is a
  secondary row labelled "full label feedback (upper bound)"; recency-weighted CRC likewise. The paired block
  bootstrap uses static CRC as its reference; M6 plots static first
- Which model each CIC-IDS2017 result comes from: the main model's summaries are the `*_cic2017_dedup_notiming_k2`
  folders (M5, M6, M7, paired block bootstrap and ACI `m8_summary_cic2017_dedup_notiming_k2/`, timing, external
  baselines, core scaling). ACI on the main model: `scripts/online_far.py cic2017_dedup_notiming_k2` (corrected
  denominator + skip guard, 300 s / 3,600 s triage delays). `m8_summary/` (no suffix) is the all-features model,
  and so are LOAO and the offline seed summary
- Dismissals are final in the main results. Provisional dismissal (`scripts/episode_compare.py`: dismissed flows keep
  being scored up to k_max and by Stage 2, CRC recomputed at the same alpha) is an optional safety net: episode
  detection 0.87 -> 0.95, Stage 2 load 8% -> 85% of flows, recovered episodes detected at flow end. Early dismissal
  at packet 1 is the known limitation (every flow of the missed episodes is dismissed there)

## CIC-IDS2017 duplicate-frame removal

The PCAPs contain capture-side duplicates: on benign LAN -> LAN traffic most packets appear twice, the copy
byte-identical and a few microseconds later (a mirror port), so packet 2 of a flow is often a copy of packet 1.
Since 2026-11-23 every CIC-IDS2017 result uses the deduplicated flow table (`configs/cic2017_main.yaml`,
`src/data/pcap_flows.py`, table `data/processed/cic2017_g5_dd100r10`):

- a frame is dropped when it is byte-identical (the whole frame: MAC and IP headers incl. IP ID, TCP seq / ack,
  IP and TCP checksums, payload) to a frame seen at most 100 us earlier (`flows.dedup_window_us: 100`);
- a TCP RST frame is dropped only when the identical frame is at most 10 us earlier
  (`flows.dedup_rst_window_us: 10`): two genuine RSTs answering two segments can be byte-identical (IP ID 0,
  same ack), and the wider window removed such pairs from the attacker's DoS traffic.

Packets per family, whole flow table (`results/dedup_audit/family_loss.csv`, `scripts/dedup_family_loss.py`):

| Family | Captured | Deduplicated | Removed |
|---|---|---|---|
| Benign | 47,598,670 | 45,725,518 | 3.94% |
| DoS_Slowhttptest | 51,676 | 51,313 | 0.70% |
| DoS_Slowloris | 49,932 | 49,748 | 0.37% |
| DoS_GoldenEye | 118,268 | 118,099 | 0.14% |
| DoS_Hulk | 2,247,551 | 2,247,496 | 0.002% |
| Every other attack family | | | 0 |

In the four DoS families every affected flow loses exactly one packet, the second of two identical flow-ending
RSTs about 3 us apart (Slowhttptest: 363 of 5,350 flows); no flow is lost or split. Per capture, frames
dropped and RSTs dropped / kept: `results/dedup_audit/per_capture.csv`. Results on the captured table and on
the first deduplicated table (RSTs within 100 us) are kept in `results/superseded_captured/` and
`results/superseded_dd100/` for comparison only.

## External baselines (Paper 4)

Two published methods, re-run on our deduplicated, time-ordered CIC-IDS2017 splits and scored with the cascade's
own metrics (`src/eval/external_baselines.py`, stage `external`; summary `scripts/aggregate_external.py` ->
`results/external_baselines/summary.csv`). Both are MIT-licensed; licences and pinned commits are in
`src/baselines/vendor/`.

- **Guida et al., "Shortcut Learning in Early Intrusion Detection" (IEEE TPS 2026)**,
  github.com/micheleguidaa/early-nids-artifact @ 9ee7804. Their random forest (100 trees, unlimited depth,
  `class_weight="balanced"`, multi-class) on the first k = 1..5 packets; shorter flows keep all their packets.
  Code changes: the RF settings are re-implemented (no file vendored); our host-agnostic prefix features replace
  their CICFlowMeter-style aggregates; our time-ordered splits replace their stratified random split; training uses
  our per-k Stage 1 rows (400k cap, every family >= 5,000); NaN is kept rather than dropping non-finite rows; no
  minimum class size. Added for comparability: a class-conditional conformal threshold on 1 - P(benign) at the
  cascade's alpha (alpha-matched FAR), and the cascade's decision-time rule (packet k, or flow end + grace / idle
  for shorter flows).
- **TRIAGE**, github.com/Haj4li/triage-ids @ 05e85c3, `triage_ids.py` vendored verbatim
  (`src/baselines/vendor/triage_ids.py`, no edits). Defaults kept (delta = 0.01, gamma = 0.1, conformal alpha =
  0.05, 2% analyst budget, LightGBM Stage 2). Adapter changes only: our host-agnostic full-flow Stage 2 features
  replace the CICFlowMeter CSV columns; train / calibration / test are our time-ordered splits (calibration split
  in random halves for its two calibration sets, as in their code) instead of their stratified i.i.d. split, with
  no 400k row cap. Reported with the analyst tier (error-free analyst, 2% of test flows) and without it, at delta = 0.01 (their
  default; on CIC-IDS2017 it escalates no flow, as their article also reports) and delta = 5e-4 (their article's
  second CIC-IDS2017 point). TRIAGE
  bounds the miss rate, not the false-alarm rate, so its realised FAR is reported as is; decisions are at flow end
  (+ grace / idle), analyst time excluded.

## CIC-IoT-2023 protocol

Second packet dataset (`configs/ciciot2023.yaml`; parse with `--stage parse`, label and split with
`--stage prepare` -> `src/data/ciciot.py`). One PCAP folder per class, split by tcpdump into files of <= 2 GB;
the files of a folder are contiguous in time and each folder was recorded on its own day(s).

- **Flows**: same assembler as CIC-IDS2017 (120 s idle / active timeout, 5 s post-close grace), no duplicate-frame
  removal; Ethernet addresses are kept (`flows.keep_mac`). The residual-fragment filter is not applied (the ACK,
  RST-FIN and PSH-ACK floods are payload-less SYN-less flows); its count is reported only. Non-first IP fragments
  are skipped by the parser, so a fragmentation flood is represented by its first fragments.
- **Labels, rule (b), every reported result**: a flow of an attack folder is an attack iff one endpoint is an
  attacking device and the other a victim (web attacks: the three Raspberry Pi web servers of the victims list;
  all other classes: any unicast IoT device). Devices are matched by MAC address, which survives IP spoofing on
  the testbed's single switched LAN. The seven attacking Raspberry Pis are the Pi addresses that are not on the
  victims list and send millions of packets in the DDoS folders but < 100 in Benign_Final
  (`results/ciciot2023/sanity/ciciot_devices.csv`). Attacker flows to the gateway, to multicast / broadcast, and
  (web attacks) to non-victims are excluded; every other flow is benign background; Benign_Final is benign.
  Per class: attack, background and excluded flows and the exclusion rate, `results/ciciot2023/sanity/ciciot_labels.csv`.
  Guida et al.'s repository labels CIC-IoT-2023 by folder only (no address matching; its `tables/exclusion`
  covers CIC-IDS2017/2018), so this matching is ours.
- **Labels, rule (a), leakage check only**: every flow takes its folder's label (the dataset's and Guida et al.'s
  rule). `scripts/ciciot_leakage.py` asks whether the capture or file of a flow is predictable without any attack
  (background flows labelled by folder; flows labelled by tcpdump file) and what a rule (a) model alerts on.
- **Files** (`src/data/ciciot.select_pcaps`; manifest `results/ciciot2023/sanity/ciciot_manifest.csv`): every
  Benign_Final file; every file of the web, recon, spoofing, brute-force and single-file DDoS / DoS classes; for
  each multi-file DDoS / DoS / Mirai class only the first two files in recording order (first-packet time), a
  badly truncated file (`scripts/pcap_integrity.py`) being replaced by the next intact one. **Capped classes
  therefore cover only the first ~4 GB of their recording**, as in Guida et al.'s early-stop parsing.
  MITM-ArpSpoofing is excluded (ARP, no IP flows): 32 attack classes + benign.
- **Attack-flow cap**: as in Guida et al. (100,000 flows per DDoS / DoS / Mirai class), applied to the TRAIN split
  only (val: the same share of its size): at most 100,000 rule (b) attack flows per such class, drawn uniformly
  with a fixed seed (`ciciot.attack_cap_per_class`, `cap_seed: 0`). Calibration and test cannot keep the natural
  ratio (about 34M attack flows; out of memory at 40 GB), so each is capped at 100,000 attack flows per DDoS / DoS
  / Mirai class, drawn uniformly, hence uniformly across the split's time span (`ciciot.test_calib_attack_cap`).
  Classes below the cap keep every flow; the share kept per class and split is `<split>_attack_keep_frac` in
  `ciciot_labels.csv` (e.g. DDoS-RSTFINFlood test 1.0%), so counts and precision can be reweighted to the natural
  ratio. Benign flows are never subsampled.
  Classes with < 100 attack flows in test are flagged low-sample (`low_sample_test` in `ciciot_labels.csv`).
- **Label checks** (`ciciot_labels.csv`): per class the share of flows matching attacker <-> victim
  (`attack_share_rule_b`), the share of flows involving an attacker MAC (in Benign_Final expected ~0), and two
  signs of gateway MAC rewriting: LAN addresses (192.168.137.x other than the gateway) behind the gateway MAC,
  and attacker LAN addresses appearing behind a non-attacker MAC.
- **Split**: time-ordered within each capture (class folder): its flows, by start time, are cut into
  train (60%) -> val (10%) -> calibration (10%) -> test (20%) with a 60 s embargo between blocks
  (`splits.protocol: within_capture_blocks`). Every class appears in every split; the test split is the end of
  every capture. Counts per class and split: `results/ciciot2023/sanity/ciciot_split_counts.csv`. A folder may
  hold several recording sessions (DDoS-HTTP_Flood: 2022-09-14 and 2022-11-07), which are kept in time order.
- **Leakage check, before any training** (`scripts/ciciot_leakage.py`, `results/ciciot2023/leakage/`): under
  rule (a) the capture is learnable without any attack (background flows labelled by folder: balanced accuracy
  0.16-0.19 vs chance 0.03; per-folder background vs Benign_Final, median AUC 0.86-0.89), and a rule (a) model at
  1% FAR on Benign_Final alerts on ~40% of the rule (b) background of attack folders. Hence rule (b) everywhere.

### CIC-IoT-2023 training and evaluation

Main model (`host_agnostic_notiming_k2`) and the Guida et al. RF with identical features, 5 seeds (42, 1, 2, 3, 4),
rule (b) labels, the within-capture split (`scripts/run_ciciot_train.sh`: Stage 1, Stage 2, `--stage external`
with Guida k = 1..10; `scripts/ciciot_report.py decide <seed>` then `aggregate`; tables in
`results/ciciot2023/report/`).

- **Headline calibration**: static CRC on the POOLED calibration blocks of all 33 captures. The captures are
  separate recordings, so chaining them in one stream would create artificial drift at capture boundaries.
  Guida's alpha-matched threshold uses the same pooled calibration flows (like-for-like). Secondary: rolling CRC
  chained over the captures in recording order, reported with the weighted-CRC fallback count and the FAR in the
  first 10 min after each capture boundary (`boundary.csv`, `weighted_fallback.csv`).
- **The guarantee is marginal over traffic exchangeable with the calibration flows.** On CIC-IoT the calibration
  block (10% just before each capture's test block) and the test block (the last 20%) are not exchangeable, and
  the realised FAR exceeds alpha on attack-folder background while staying below it on Benign_Final (static
  pooled CRC, FAR / alpha: 0.18 / 2.04 at alpha = 0.1%, 0.22 / 2.96 at 1%). Guida's conformal threshold on the
  same calibration overshoots as well (1.2-2.8 overall), so this is a property of the data, not of the cascade.
  FAR is therefore always reported on the two benign sources separately: Benign_Final and the background
  (rule (b) benign) flows of attack folders.
- **Variants**: cascade (static, rolling); Guida k = 2, 3, 5, k chosen on validation (max detection; smallest k
  within 0.5 pt of the best), oracle k on test (upper bound only). alpha = 0.1% and 1%.
- **Metrics**, overall and per class (< 100 test attack flows = low-sample): detection (attack flows), FAR and
  FAR / alpha (all benign, Benign_Final, background), false alerts per 24 h of test traffic (the denominator is
  the test block's span, first start -> last end, summed over captures: 51.9 h, `m7.test_days: 2.162`), median
  packets to decision and the share decided by packet 2 / 3 (escalated flows count every packet up to flow end),
  episode detection and median episode TTD (attack flows of one capture with gaps <= 600 s).
- **Bootstrap CIs**: 95%, units = (capture, tcpdump file, 10-min block of the test split), resampled with
  replacement within each capture, 2000 draws, paired across variants and seeds (each metric averaged over the 5
  seeds inside a draw); episodes belong to the unit of their first flow; each unit carries an equal share of its
  capture's test span. Captures whose test block is a single unit get degenerate per-class CIs (all low-sample).
- **Matched observed-FAR curve** (`matched_far_curve.csv`, `crossover.csv`): for every alpha of the cascade's
  grid (31 values, 1e-4 .. 0.1) Guida's threshold is set on the test benign scores so its observed FAR equals the
  cascade's; the crossover is where the seed-mean detection difference changes sign.
- Calibration and test hold at most 100,000 attack flows per DDoS / DoS / Mirai class, so flow-level detection is
  pooled over a capped class mix; precision needs reweighting by `<split>_attack_keep_frac`.
- ACI (corrected denominator + skip guard) is not run on CIC-IoT: `scripts/online_far.py` is CIC-IDS2017-only and
  has neither option, and the NetFlow path takes NetFlow scores, so it would need new code.

## Results layout: Paper 4, two objectives

The codebase feeds one paper, **Paper 4**, which covers two objectives. The obj1 / obj2 tags organise
its sections: **obj1** = detection accuracy, false alarms, conformal FAR guarantee; **obj2** = response
time, early exit, latency, throughput; **shared** metrics (alert reduction ratio, data-description
tables) belong to both.

- Every results CSV has an `objective` column. Metric columns are mapped to an objective by
  `src/eval/objectives.py`; a table mixing objectives is written as `name.obj1.csv` /
  `name.obj2.csv` / `name.shared.csv` (context columns repeated in each part). Code reads tables
  with `read_results("…/name.csv")`, which merges the parts back.
- Figures are saved to `results/figures/obj1/` and `results/figures/obj2/` as
  `<run>__<figure>.{pdf,png}`; each figure's objective is registered in `objectives.FIGURES`.
- `python scripts/make_figures.py --objective obj1|obj2|all` redraws figures from the saved CSVs.
