# Conformal early-exit cascade for SIEM

Stage 1 (LightGBM) scores each flow after every packet k = 1..20. A class-conditional
split-conformal set decides whether to alert, dismiss or wait for another packet. Flows still
ambiguous at k_max go to Stage 2 (LightGBM + benign-trained autoencoder). The false-alarm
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
