# results/paper4: tables and figures for Paper 4 (Computer Networks)

`scripts/paper4_package.py` builds everything here from saved results; there was no training and no model inference. The commit is given in `results/MANIFEST.md` and in the archive name.

- **Main model:** `cic2017_dedup_notiming_k2`, with no timing features at k ≤ 2.
- **Stage 2:** LightGBM only (`stage2.score: lgbm`). The saved models were re-evaluated on 2026-12-09; nothing was retrained.
- **Headline calibration on both datasets:** static CRC (CIC-IoT: pooled calibration blocks). Rolling CRC is a secondary row labelled "full label feedback (upper bound)".
- **NetFlow:** all NetFlow results are NetFlow v3.
- **Rows from another model** name it in their `model` column.
- **CIs and seeds:** unless a column says otherwise, values are means over 5 seeds (42, 1, 2, 3, 4). CIs are 95% bootstrap intervals.

`METHOD_DETAILS.md` answers part A: label release, duplicate-frame key, features, hyperparameters, calibration and ACI settings, and versions.

## Tables (`tables/`)

**T0a. `T0a_headline_cic2017.csv`: CIC-IDS2017 headline table**

- **Rows:** cascade with static CRC (headline); ACI corrected + skip guard (300 s and 3,600 s triage delays); rolling and weighted CRC (upper bound); union bound; full-flow LightGBM; Guida et al. (k = 3, both validation rules, oracle k); TRIAGE; heuristic cascade. α = 0.1% and 1%.
- **Columns:** detection, FAR, FAR ÷ α, worst-day FAR ÷ α, false alerts per day, episode detection, median episode time to detect in **ms**, and mean packets.
- **CIs:** 95% block bootstrap over 19 attack episodes × 26 one-hour benign blocks, 2,000 draws.
- **ACI rows:** seed mean with standard deviation, no bootstrap. `online_far.py` reports FAR and detection only, so the episode columns are empty for these rows.

**T0b. `T0b_headline_ciciot2023.csv`: CIC-IoT-2023 headline table**

- **Rows:** static pooled CRC (headline), rolling CRC (upper bound), and the Guida variants.
- **Columns:** detection; FAR ÷ α on Benign_Final, on attack-capture background, and overall; false alerts per day; episode detection; median packets; share decided by packet 2 and 3; episode time to detect in ms.
- **CIs:** bootstrap over (capture, file, 10-minute block) units.

**T1. `T1_dataset_statistics.csv`: dataset statistics per split**

- **Columns:** flows, attack flows, benign flows, attack classes and episodes for train/val/calib/test, for CIC-IDS2017 and CIC-IoT-2023.
- **Durations:** three duration columns. The `note` column says which one to quote for each dataset.

**T2. `T2_rtt_matched.csv`: RTT-matched evaluation**

- **Comparison:** cascade (static CRC; rolling CRC as upper bound) vs Guida et al. RF at k = 3, α = 0.1% and 1%.
- **Feasibility:** at α = 0.1% static CRC is infeasible on this subset and abstains. The `feasibility` column explains why: the matched calibration set has 1,005 benign flows, too few for that α.
- **Population:** test TCP handshakes, RTT-matched and recalibrated on matched benign flows.
- **CIs:** cluster-bootstrap, resampling benign flows by host pair and attack flows by episode.

**T3. `T3_timestamp_resolution.csv`: timestamp resolution**

- **Main model:** only full resolution and 1 ms exist. 10 ms and 100 ms were not run for it (`OPEN_QUESTIONS.md`, item 11).
- **All-features model:** full and 1 ms on the current table. Its full / 1 / 10 / 100 ms curve exists only on the superseded captured table; those rows are marked not quotable.

**T4. `T4_netflow_online_control.csv`: NetFlow online control**

- **Variants:** ACI corrected + skip (final), compared with static conformal and with the bounded variants.
- **Metrics:** mean-period and worst-period FAR ÷ α per dataset, 5 seeds.
- **Settings:** α = 0.1% and 1%; label delays 300 s and 3,600 s.
- **ToN-IoT:** the label-noise variants are included as sensitivity rows.

**T5. `T5_leave_one_attack_out.csv`: leave-one-attack-out**

- **Comparison:** Stage 2 LightGBM vs hybrid vs autoencoder alone, on each held-out family. Metrics are detection, FAR and AUC at α = 0.1% and 1%.
- **Model:** the all-features model. LOAO was not run for the main model.

**T6. `T6_heuristic_threshold_sweep.csv`: heuristic threshold sweep**

- **Metrics:** realised FAR per test day and overall for each threshold h, with the static-CRC cascade at α = 0.1% and 1% as reference rows.
- **Model:** main model.

**T7. `T7_provisional_dismissal.csv`: provisional dismissal vs final dismissal**

- **Metrics:** episodes, episode detection, flow detection, FAR ÷ α, Stage 2 load and mean packets.
- **Model and calibration:** main model, static CRC.

**T8. `T8_ciciot_leakage_check.csv`: CIC-IoT-2023 leakage check**

- **Checks:**
  - capture identifiable from background flows;
  - file identifiable within a capture;
  - alert rates of the rule (a) folder-label model on attack, background and Benign_Final flows.
- **Packets:** k = 3 and k = 20.

**T9. `T9_dedup_packet_loss_per_family.csv`: duplicate-frame removal on CIC-IDS2017**

- **Columns:** packets captured, kept and removed per family, and flows losing packets.

## Figures (`figures/`)

Each figure is a vector PDF (fonts embedded, TrueType) with a 300 dpi PNG preview and a `_data.csv` holding the plotted numbers.

- **Size:** single column 8.5 cm or full width 17.5 cm.
- **Font:** Liberation Sans, metric-compatible with Arial/Helvetica, 7–8 pt.
- **Colours:** one colour-blind-safe palette, checked with the dataviz validator. Each entity keeps the same colour, marker and line style in every figure:

| Entity | Colour | Marker | Line |
|---|---|---|---|
| Cascade / ACI (ours) | blue | circle | solid |
| Guida et al. RF, k = 3 | orange | square | dashed |
| Guida et al. RF, k chosen on validation | green | triangle | dash-dot |
| Full-flow LightGBM | yellow | diamond | dotted |
| TRIAGE | pink | inverted triangle | — |
| Static conformal | pink | inverted triangle | dashed |

**F1. `F1_detection_vs_observed_far` (full width): detection vs observed FAR**

- **Axes:** detection against observed FAR, with a log x-axis.
- **Series:** cascade vs Guida k = 3, Guida with k chosen on validation (max-detection rule) and full-flow LightGBM.
- **Panels:** one per dataset.
- **Calibration:** the cascade uses static CRC on both datasets.
- **Crossover:** the cascade vs Guida k = 3 crossover is marked. It occurs on CIC-IDS2017 at 3.2e-3; CIC-IoT has none in the grid.
- **Full-flow points:**
  - CIC-IDS2017: the M7 full-flow baseline at its 5 α values.
  - CIC-IoT: a single point, Stage 2 LightGBM on all test flows at α = 0.5%, the only saved setting.

**F2. `F2_episode_ttd_cdf` (single column): episode time to detect, CIC-IDS2017, α = 0.1%**

- **Cascade:** the per-episode CDF with static CRC, 19 episodes × 5 seeds.
- **Other methods:** Guida k = 3, full-flow and TRIAGE are shown as median episode TTD with the 95% block-bootstrap CI. Their per-episode TTDs were not saved.

**F3. `F3_shortcut_effect` (single column): detection with vs without timing features at k ≤ 2**

- **Panels:** all test flows and the RTT-matched subset.
- **Comparison:** cascade (static CRC) vs Guida k = 3, at **α = 1%**.
- **Why α = 1%:** at 0.1%, static CRC is infeasible on the RTT-matched subset (see T2). The 0.1% values are in the data CSV.
- **Guida with timing under RTT matching:** now run, in `cic2017_main_guida_rtt`. It reproduces the frozen `cic2017_main` all-flows rows exactly.

**F4. `F4_netflow_far_per_period` (full width): FAR ÷ α per test period**

- **Comparison:** static conformal vs ACI (corrected + skip, 300 s delay).
- **Layout:** one column per NetFlow dataset (CSE-CIC-IDS2018, ToN-IoT, UNSW-NB15); rows for α = 0.1% and 1%.
- **Values:** line = seed mean, band = seed min–max. Periods with FAR = 0 sit on the "0" floor line.

**F5. `F5_throughput_vs_cores` (single column): throughput vs workers**

- **Axes:** throughput against 1, 4 and 12 workers, one per physical core.
- **Reference:** an ideal linear-scaling line, with efficiency labelled.
- **Run:** main model with the LightGBM-only Stage 2, sharded replay, 3 repeats, re-run on 2026-12-09.
