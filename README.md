# Conformal early-exit cascade for SIEM

Stage 1 (LightGBM) scores each flow after every packet k = 1..20. A class-conditional
split-conformal set decides whether to alert, dismiss or wait for another packet. Flows still
ambiguous at k_max go to Stage 2 (LightGBM + benign-trained autoencoder). The false-alarm
budget alpha is split across all exits, so the end-to-end false-alarm rate stays at or below
alpha. Alerts are then deduplicated and correlated.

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
- `src/correlation`: alert deduplication and sliding-window grouping
- `src/baselines`, `src/eval`, `scripts/`, `tests/`, `configs/`

Splits are always time-ordered and never random. Inference is timed with `n_jobs=1`.

## Design decisions

These were open before Milestone 2 and are now settled (see `configs/base.yaml`, `configs/cic2017_main.yaml`):

- Split protocol: within-day time blocks (`splits.protocol: within_day_blocks`), 60/10/10/20, 60 s embargo
- The dismiss-exit miss budget: delta = 0.05
- Stage 2 input for long flows: the full flow (`stage2.input: full_flow`); the K2-packet prefix is reserved
- A multi-class type head for correlation: yes (`src/models/type_head.py`, used by Milestone 6)
- The label source: BCCC-CIC-IDS-2017 (no Engelen et al. CSVs were available)

## Results layout: two papers

The results feed two papers: **obj1** = Paper 2 (detection accuracy, false alarms, conformal
FAR guarantee) and **obj2** = Paper 3 (response time, early exit, latency, throughput); **shared**
metrics (alert reduction ratio, data-description tables) belong to both.

- Every results CSV has an `objective` column. Metric columns are mapped to an objective by
  `src/eval/objectives.py`; a table mixing objectives is written as `name.obj1.csv` /
  `name.obj2.csv` / `name.shared.csv` (context columns repeated in each part). Code reads tables
  with `read_results("…/name.csv")`, which merges the parts back.
- Figures are saved to `results/figures/obj1/` and `results/figures/obj2/` as
  `<run>__<figure>.{pdf,png}`; each figure's objective is registered in `objectives.FIGURES`.
- `python scripts/make_figures.py --objective obj1|obj2|all` redraws figures from the saved CSVs.
