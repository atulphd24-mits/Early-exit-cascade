# results/paper4: tables and figures for Paper 4 (Computer Networks)

`scripts/paper4_package.py` builds everything here except T11 to T14 (see their entries) from saved results; there was no training and no model inference. The commit is given in `results/MANIFEST.md` and in the archive name.

- **Main model:** `cic2017_dedup_notiming_k2`, with no timing features at k ≤ 2.
- **Stage 2:** LightGBM only (`stage2.score: lgbm`). The saved models were re-evaluated on 2026-12-09; nothing was retrained.
- **Headline calibration on both datasets:** static CRC (CIC-IoT: pooled calibration blocks). Rolling CRC is a secondary row labelled "full label feedback (upper bound)".
- **NetFlow:** all NetFlow results are NetFlow v3.
- **Rows from another model** name it in their `model` column.
- **CIs and seeds:** unless a column says otherwise, values are means over 5 seeds (42, 1, 2, 3, 4). CIs are 95% bootstrap intervals.
- **Alert and incident counts per 24 h:** columns ending `per_24h_active` divide by **active test time**: 1-minute bins holding a test flow start, the same definition on both datasets (T1 `duration_h_active`: 8.42 h for CIC-IDS2017, 21.8 h for CIC-IoT-2023). They are the counts to quote.
  - CIC-IDS2017 `per_capture_day` columns divide by 5 capture days, although the test blocks hold only 8.42 h of traffic. Per 24 h active = per capture day × 5 ÷ 8.42 × 24 (× 14.26). Per-day rows use that day's active test hours (Mon 1.72, Tue 1.63, Wed 2.08, Thu 0.65, Fri 2.33 h).
  - CIC-IoT-2023 `per_24h_span` columns divide by the test span, first start to last end per capture (51.9 h in total; Benign_Final 6.99 h; background 44.9 h). The active hours are 21.8 h, 7.02 h and 14.8 h.
  - The per-24 h CIs are the saved bootstrap CIs rescaled with the test hours **treated as fixed**; the bootstrap was not re-run.

`METHOD_DETAILS.md` answers part A: label release, duplicate-frame key, features, hyperparameters, calibration and ACI settings, and versions.

## Tables (`tables/`)

**T0a. `T0a_headline_cic2017.csv`: CIC-IDS2017 headline table**

- **Rows:** cascade with static CRC (headline); ACI corrected + skip guard (300 s and 3,600 s triage delays); rolling and weighted CRC (upper bound); union bound; full-flow LightGBM; Guida et al. (k = 3, both validation rules, oracle k); TRIAGE; heuristic cascade. α = 0.1% and 1%.
- **Columns:** detection, FAR, FAR ÷ α, worst-day FAR ÷ α, false alerts per capture day and per 24 h of active test time, episode detection, median episode time to detect in **ms**, and mean packets.
- **CIs:** 95% block bootstrap over 19 attack episodes × 26 one-hour benign blocks, 2,000 draws.
- **ACI rows:** seed mean with standard deviation, no bootstrap. `online_far.py` reports FAR and detection only, so the episode columns are empty for these rows.

**T0b. `T0b_headline_ciciot2023.csv`: CIC-IoT-2023 headline table**

- **Rows:** static pooled CRC (headline), rolling CRC (upper bound), and the Guida variants.
- **Columns:** detection; FAR ÷ α on Benign_Final, on attack-capture background, and overall; false alerts per 24 h of test span and per 24 h of active test time (each overall, Benign_Final and background); episode detection; median packets; share decided by packet 2 and 3; episode time to detect in ms.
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

- **Metrics:** realised FAR and false alerts (per capture day and per 24 h of active test time) per test day and overall for each threshold h, with the static-CRC cascade at α = 0.1% and 1% as reference rows.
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

**T10. `T10_m6_incident_load.csv`: alert correlation (M6), static CRC**

- **Rows:** every α (0.1% to 5%), correlation window and key, (source, destination) and (source, destination, type).
- **Columns:** detection; false alerts, false incidents and attack incidents per capture day and per 24 h of active test time (seed mean and SD); alert reduction; median incidents per episode.
- **Model:** main model.

**T11. `T11_heuristic_ciciot2023.csv`: heuristic cascade on CIC-IoT-2023**

- **Rows:** cut-offs h = 0.9 to 0.999 (alert at p ≥ h, dismiss at p ≤ 1 − h, Stage 2 at 0.5), with the static-CRC cascade at α = 0.1% and 1% as reference rows.
- **Metrics:** detection and FAR with 95% block-bootstrap CIs (units as in T0b), FAR on Benign_Final and on background, false alerts per 24 h of active test time, episode detection, and the detection of static CRC at the same observed FAR.
- **Scripts:** `scripts/heuristic_ciciot.py`, then `scripts/heuristic_ciciot_aggregate.py`. Saved models, no training.

**T12. `T12_rttnorm_ablation.csv`: timing ablation on CIC-IDS2017**

- **Models:** raw timing at every k; no timing at k ≤ 2 (main); no timing at k ≤ 2 and timing in units of the flow's RTT from k = 3.
- **Evaluations:** all flows; attack and benign flows reweighted to the same handshake RTT mix without recalibration; RTT-matched and recalibrated (static CRC abstains there at α = 0.1%, see T2).
- **Settings:** static CRC, Stage 2 = LightGBM only, 5 seeds. **Script:** `scripts/rttnorm_eval.py`.

**T13. Fixed-k LightGBM baseline (both datasets)**

- **Question:** how much of the cascade's lead over the fixed-k random forest is due to the model family. The baseline is the cascade's own Stage 1 LightGBM model at packet k with the same features and the same alpha-matched conformal threshold; shorter flows are scored at their last packet. Saved models, no training, 5 seeds.
- `T13a_fixed_k_lightgbm.csv`: values and paired differences with 95% bootstrap CIs (units as in T0a and T0b). `row` = `value` or `diff` (`method` minus `minus`).
- `T13b_fixed_k_lightgbm_by_k.csv`: validation and test detection and FAR for k = 1 to 10.
- `T13c_matched_far_lightgbm.csv`: test detection at the cascade's observed FAR for every k (columns `far` and `cascade`).
- **Scripts:** `scripts/fixed_k_lgbm_cic.py`, `scripts/fixed_k_lgbm_ciciot.py`, then `scripts/fixed_k_lgbm_tables.py`.

**T14. `T14_cpu_cost.csv`: CPU time per flow, cascade vs full-flow LightGBM**

- **Unit:** microseconds per flow on one thread (µs per flow ÷ 1,000 = CPU-seconds per 1,000 flows), CIC-IDS2017 test set, α = 0.1%, one row per seed and the mean.
- **Method:** both are timed in the same run with the same per-packet feature code. Full-flow updates beyond packet 20 are extrapolated from packets 11 to 20. Packet capture is excluded. The replay uses the union-bound thresholds, as in `src/cascade/replay.py`.
- **Script:** `scripts/cpu_vs_full_flow.py` (idle machine, one pinned core), then `scripts/fixed_k_lgbm_tables.py`.

## Figures (`figures/`)

Each figure is a vector PDF (fonts embedded, TrueType) with a 300 dpi PNG preview and a `_data.csv` holding the plotted numbers.

- **Size:** single column 8.5 cm or full width 17.5 cm.
- **Font:** Liberation Sans, metric-compatible with Arial/Helvetica, 7–8 pt.
- **Colours:** one colour-blind-safe palette, checked with the dataviz validator. Each entity keeps the same colour, marker and line style in every figure:

| Entity | Colour | Marker | Line |
|---|---|---|---|
| Cascade / ACI (ours) | blue | circle | solid |
| Guida et al. RF, k = 3 (legend: "Fixed-k RF, k = 3") | orange | square | dashed |
| Guida et al. RF, k chosen on validation (legend: "Fixed-k RF, k chosen on validation") | green | triangle | dash-dot |
| Fixed-k LightGBM, k chosen on validation | purple | plus | dash-dot |
| Full-flow LightGBM | yellow | diamond | dotted |
| TRIAGE | pink | inverted triangle | — |
| Static conformal | pink | inverted triangle | dashed |

- **Panel letters:** multi-panel figures label their panels (a), (b) in the panel title (F1, F2).
- **Legend names:** the figures call Guida et al.'s fixed-k random forest "Fixed-k RF"; tables and data CSVs keep the "Guida" method names.

**F0. `F0_decision_flow` (full width): Fig. 1, per-packet decision flow**

- **Content:** packet k arrives → Stage 1 scores the first k packets → prediction set. {attack} alerts; {benign} is a final dismissal; {benign, attack} waits for the next packet until k = K_max, then Stage 2 (full-flow model) decides attack (alert) or benign (dismiss). Alerts are grouped into incidents by (source, destination) in a 300 s window, the window the M6 results are reported for.
- **Data:** a diagram, so there is no `_data.csv`.

**F1. `F1_detection_vs_observed_far` (full width): detection vs observed FAR**

- **Axes:** detection against observed FAR, with a log x-axis.
- **Series:** cascade vs Guida k = 3, Guida and fixed-k LightGBM with k chosen on validation (max-detection rule), and full-flow LightGBM.
- **Panels:** one per dataset.
- **Calibration:** the cascade uses static CRC on both datasets.
- **Crossover:** the cascade vs Guida k = 3 crossover is marked. It occurs on CIC-IDS2017 at 3.2e-3; CIC-IoT has none in the grid.
- **Full-flow points:**
  - CIC-IDS2017: the M7 full-flow baseline at its 5 α values.
  - CIC-IoT: a single point, Stage 2 LightGBM on all test flows at α = 0.5%, the only saved setting.

**F2. `F2_episode_ttd_cdf` (single column): episode time to detect, CIC-IDS2017, α = 0.1%**

- **(a) Cascade, all episodes:** the per-episode CDF with static CRC, 19 episodes × 5 seeds pooled. The curve levels off at the share of episodes detected (0.87), not at 1.
- **(b) Median over detected episodes, 95% CI:** one row each for the cascade, Guida k = 3, full-flow LightGBM and TRIAGE (δ = 0.01): median episode TTD with the 95% block-bootstrap CI. The baselines' per-episode TTDs were not saved, so they have no CDF; they are in their own panel so that no marker height reads as a share of episodes.
- **Row labels:** each row also gives the method's episode detection, read from T0a (`episode_detection`), so the figure and the table cannot disagree.
- **Data CSV:** the "bootstrap median" rows have no `cdf` value (the earlier 0.5 was only a plotting height).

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
- **Reference:** an ideal linear-scaling line. Each point is labelled with throughput and scaling efficiency; the 1-worker label sits on one line to the right of its point, so it does not cross the lines.
- **Run:** main model with the LightGBM-only Stage 2, sharded replay, 3 repeats, re-run on 2026-12-09.
