# Paper 4: method details (part A)

The main model is `cic2017_dedup_notiming_k2`. Stage 2 is LightGBM only. The headline calibration on both datasets is static CRC; rolling CRC is reported as full label feedback (upper bound). Every value below comes from the configs (`configs/base.yaml`, `configs/cic2017_main.yaml`, `configs/cic2017_dedup.yaml`, `configs/cic2017_dedup_notiming_k2.yaml`, `configs/ciciot2023.yaml`), the saved models, or the run logs.

## A1. Label release (CIC-IDS2017)

- **Labels used:** the BCCC-CIC-IDS-2017 re-labelled flow CSVs from the Behaviour-Centric Cybersecurity Center (BCCC), York University. There are 18 per-activity CSV files, such as `dos_hulk.csv` and `monday_benign.csv`.
- **Labels not used:** the Engelen et al. (2021) corrected CSVs. They were not available, as the README says.
- **Joining to the PCAPs:** each label row is matched to a PCAP flow:
  - on 5-tuple and start time, with a 5 s tolerance;
  - unmatched flows inherit the label of their 5-tuple when that label is unambiguous;
  - "Attempted" flows are dropped;
  - benign-labelled flows touching the attacker NAT address 172.16.0.1 inside an attack episode are dropped as ambiguous (76 flows).
- **Not recorded in the repository:**
  - The exact release or version string and the download date.
  - The citation for the release. Confirm it on the BCCC dataset page before submission. My understanding is that it is Shafi, Lashkari and Roudsari's NTLFlowLyzer / BCCC-CIC-IDS2017 paper, but that is not verified here.

## A2. Duplicate-frame key and window

Implemented in `src/data/pcap_flows.py`, `pcap_to_parquet`, and applied to CIC-IDS2017 only. CIC-IoT-2023 has no deduplication.

- **Key:**
  - A hash of the entire captured frame, including the Ethernet header, the IP header (IP ID and checksum included), the TCP sequence and acknowledgement numbers, the TCP checksum and the payload.
  - Two frames match only if they are byte-identical.
  - The comparison runs within one capture file and against the most recent earlier frame with the same bytes.
- **Window:**
  - A frame is dropped if its identical predecessor is at most **100 µs** earlier (`flows.dedup_window_us: 100`).
  - TCP RST frames are dropped only if their predecessor is at most **10 µs** earlier (`flows.dedup_rst_window_us: 10`), because genuine repeated RSTs can be byte-identical.
- **Resulting table:** `data/processed/cic2017_g5_dd100r10`. Per-family loss is in Table T9: 3.94% of benign packets are removed, at most 0.70% of any attack family's packets, and no flow is lost or split.

## A3. K_max, Stage 1 features, model layout

- **K_max = 20.** Stage 1 scores after every packet, k = 1..20. Flows not decided by k = 20 go to Stage 2 at flow end.
- **Model layout:** one LightGBM model per k (20 models, `stage1.modes: [per_k]`). `k` is also a constant input column of each per-k model, which has no effect.
- **Host-agnostic features:**
  - No IP addresses, no ports (`use_dst_port: false`), no TTL.
  - No IP-length sizes, header bytes or TCP window.
  - Packet size enters only as payload bytes.
  - Positions after the k-th packet are empty (missing).

**k ≤ 2 (105 columns):**

| Group | Columns |
|---|---|
| Counts and protocol | `k`, `proto`, `n_fwd`, `n_bwd`, `fwd_frac` |
| Payload statistics | `pay_{all,fwd,bwd}_{sum,mean,std,min,max}`, `bwd_fwd_pay` |
| TCP flag counts | `{fin,syn,rst,psh,ack,urg,ece,cwr}_{all,fwd,bwd}` |
| Per position i = 1..20 | `pos_dir_i`, `pos_pay_i`, `pos_flags_i` |

**k ≥ 3 (143 columns):** the 105 above plus the timing features:

| Group | Columns |
|---|---|
| Flow timing | `duration_us`, `pkts_per_s`, `pay_per_s` |
| Inter-arrival statistics | `iat_{all,fwd,bwd}_{sum,mean,std,min,max}` |
| Per position i = 1..20 | `pos_iat_i` |

The exact lists, read from the saved boosters, are in `results/<exp>/seed*/stage1/models/per_k/model_k{1,3}.txt`.

**Stage 2 features (52 full-flow columns):**

| Group | Columns |
|---|---|
| Duration and inter-arrival | `ff_duration_us`, `ff_iat_{mean,std,min,max}` |
| Per direction (forward and backward) | packets, payload bytes and payload mean/std/min/max, IAT mean/std/min/max, 8 TCP flag counts |
| Activity and idle | `ff_active_{mean,max,min}`, `ff_idle_{mean,max,min}` |
| Rates and ratios | `ff_pkts_per_s`, `ff_payload_per_s`, `ff_bwd_fwd_payload`, `ff_fwd_frac` |
| Protocol | `proto` |

**Stage 2 composition:** LightGBM only. The cascade's Stage 2 score is the probability from the saved Stage 2 LightGBM model (`stage2.score: lgbm`, `src/models/stage2_hybrid.py`). Stage 1 and Stage 2 were not retrained for this change; the cascade evaluation was re-run with this score on 2026-12-09.

The autoencoder is still trained alongside (`stage2_eval`), but only for the LOAO ablation (Table T5, all-features model), where LightGBM only, autoencoder only and their stacked hybrid are compared. Results before 2026-12-09 used the stacked hybrid as the Stage 2 score.

## A4. LightGBM hyperparameters and how they were chosen

Stage 1 (per k) and Stage 2 LightGBM use the **same fixed parameters** (`configs/base.yaml`):

| Parameter | Value |
|---|---|
| `n_estimators` (cap) | 2000 |
| `learning_rate` | 0.05 |
| `num_leaves` | 63 |
| `min_child_samples` | 50 |
| `subsample` | 0.8, with `subsample_freq` 1 |
| `colsample_bytree` | 0.8 |
| Objective | binary log-loss |
| Class weighting | none |

**Chosen by:**

- **No hyperparameter search.** There is no search code in the repository. The values were fixed a priori as standard LightGBM settings for tabular data of this size.
- **Number of trees:** only this was data-driven, by early stopping after 50 rounds without improvement in validation log-loss on the time-ordered validation block.
  - Stage 1: 124–374 trees per k across the 5 seeds.
  - Stage 2: 200–220 trees.

**Training data:**

- **Stage 1 rows per k:** at most 400k train and 100k validation (flow, k) rows. Families keep `max(5000, proportional share)` rows.
- **Stage 2:** all 1,101,285 train flows.
- **Autoencoder:**
  - Architecture: 64-unit hidden layer, 16-unit bottleneck.
  - Training: 30 epochs at most, batch 1024, learning rate 1e-3, early-stopping patience 4.
  - Data: up to 300k benign train flows.
- **Threads:** training uses 16 threads. Inference is timed with 1 thread.

## A5. Calibration and online-control parameters actually used

**Calibration split:** the time-ordered calib block, which is 10% of each day (CIC-IDS2017) or of each capture (CIC-IoT).

| Dataset | Calibration flows | Benign | Attack |
|---|---|---|---|
| CIC-IDS2017 | 162,727 | 120,317 | 42,410 |
| CIC-IoT-2023 | 1,297,933 | 169,559 | 1,128,374 |

**CRC (`m5`):**

- **Split of the calibration flows:** a random 50% (`ref_fraction: 0.5`) is the conformal p-value reference set. The other 50% is the risk set used to choose λ.
- **Static CRC (headline on both datasets):** λ is fixed from the calibration risk set; on CIC-IoT the risk set pools all 33 captures. It is deployable as it stands: it needs no labels on dismissed flows.
- **Rolling CRC (secondary row, full label feedback, upper bound):** it assumes every benign flow's label arrives, including dismissed flows.
  - λ is refitted every **600 s** of traffic time (`refit_s`).
  - It uses the **50,000** most recent benign flows whose labels have arrived (`window`).
  - Labels arrive **300 s** after the flow ends (`conformal.label_delay_s`).
  - The pool is the calibration flows followed by test flows.
- **Weighted CRC (secondary):** same pool, with weights halving every 3,600 s of label age (`half_life_s`).
- **Dismiss exit:** miss budget δ = 0.05.

**ACI (NetFlow v3, final variant):**

- **Step:** γ = 0.1 on log λ per update, with the error normalised by α.
- **Updates:** one every **600 s** of traffic time (`aci_step_s`).
- **Analyst (triage) label delays:** **300 s** (main) and **3,600 s** (sensitivity).
- **Corrected denominator:** total flows minus triaged-attack alerts.
- **Skip guard:** no update when triaged-attack alerts exceed **90%** of the slice (`aci_skip_attack_share: 0.9`).
- **No bound on α_t.** The bounded variant (α_t ∈ [α/4, 4α]) is the comparison.
- **Evaluation periods:** the test split is cut into 10 contiguous periods.

**ACI on CIC-IDS2017 (main model, `scripts/online_far.py cic2017_dedup_notiming_k2`):** the same final variant as on NetFlow (corrected denominator + skip guard at 90%, γ = 0.1, no bound). λ is updated every 600 s of traffic, starting from the static-CRC λ. Triage delays are 300 s and 3,600 s. The total-denominator ACI and PID rows in the same files (kp = 0.2, ki = 0.05, integral clamp 20, 1 h / 6 h delays) are earlier comparisons.

**Block bootstrap:**

- CIC-IDS2017: attack episodes (600 s gap) plus 1-hour benign blocks, 2,000 draws; the paired differences use static CRC as the reference.
- CIC-IoT: (capture, file, 10-minute block) units, resampled within each capture.

## A6. Software

| Component | Version |
|---|---|
| Python | 3.12.3 |
| LightGBM | 4.7.0 |
| scikit-learn | 1.9.1 |
| numpy | 2.5.4 |
| pandas | 3.0.6 |
| scipy | 1.18.1 |
| PyTorch | 2.14.1+cpu |
| matplotlib | 3.11.2 |

The full lock file is `requirements.lock`.

**Unit tests:** 83 (pytest), all passing on 2026-12-09.
