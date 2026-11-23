"""
Time-ordered train / val / calib / test splits. Nothing is ever shuffled.

within_day_blocks (main protocol)
    CIC-IDS2017 runs different attacks on different days, so cutting by whole days would make
    every test attack unseen (that setting is day_order / leave-one-attack-out instead).
    Within each day, every attack family's episodes (runs of its flows with gaps <=
    episode_gap_s) get their OWN time cuts at the 60/70/80% quantiles of that episode's flow
    start times: train on the earliest part of the episode, test on the latest. Families are
    never merged, because a long low-rate family (Botnet_ARES runs all Friday afternoon) would
    otherwise swallow the short dense ones (PortScan, DDoS) and push each of them into a
    single split. A benign flow inside attack activity follows the cuts of the densest episode
    covering it, so each test window keeps its background traffic; benign flows outside any
    episode are cut by their own stretch's times. Flows starting less than embargo_s after a
    cut of their own stratum are dropped, stopping early once 5% of the next block's flows
    are gone (floods are bursty), so near-duplicates do not straddle the boundary.

day_order (strict, unseen-attack protocol)
    Whole days (or fractions of days, in time order) are assigned to splits by the config.
"""

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "calib", "test")


def _episodes(ts, family, y, gap_us):
    """[(n_attack_flows, row_indices)] per family episode; families are never merged."""
    out = []
    att = np.flatnonzero(y == 1)
    for fam in np.unique(family[att]):
        rows = att[family[att] == fam]
        rows = rows[np.argsort(ts[rows], kind="stable")]
        t = ts[rows]
        breaks = np.flatnonzero(np.diff(t) > gap_us)
        for chunk in np.split(rows, breaks + 1):
            out.append((len(chunk), chunk))
    return out


def _cut(seg_ts, ref_ts, fractions, embargo_us, max_embargo_frac=0.05):
    """Assign split names to seg_ts by time cut points at cumulative quantiles of ref_ts."""
    out = np.empty(len(seg_ts), dtype=object)
    if len(ref_ts) == 0:
        return out
    q = np.cumsum([fractions[s] for s in SPLITS])[:-1]
    cuts = np.quantile(ref_ts, q)
    which = np.searchsorted(cuts, seg_ts, side="right")
    out[:] = np.array(SPLITS, dtype=object)[which]
    # Embargo after each cut, stopped early once it would drop 5% of the next block's
    # reference flows: bursty floods (DoS Hulk ~300 flows/s) would otherwise lose thousands.
    ref_sorted = np.sort(ref_ts)
    ref_block = np.searchsorted(cuts, ref_sorted, side="right")
    for i, c in enumerate(cuts):
        nxt = ref_sorted[ref_block == i + 1]
        if len(nxt) == 0:
            continue
        e = min(embargo_us, np.quantile(nxt, max_embargo_frac) - c)
        out[(seg_ts >= c) & (seg_ts < c + e) & (which == i + 1)] = None
    return out


def within_day_blocks(ts_us, family, y, fractions, embargo_s=60, episode_gap_s=600, tz_offset_h=0):
    ts = np.asarray(ts_us, dtype=np.int64)
    family, y = np.asarray(family), np.asarray(y)
    day = pd.to_datetime(ts + int(tz_offset_h * 3600e6), unit="us").normalize().to_numpy()
    emb = int(embargo_s * 1e6)
    split = np.empty(len(ts), dtype=object)
    for d in np.unique(day):
        rows = np.flatnonzero(day == d)
        t, yy = ts[rows], y[rows]
        benign = np.flatnonzero(yy == 0)
        covered = np.zeros(len(rows), dtype=bool)
        # sparse episodes first, so the densest episode covering a benign flow decides last
        for _, ep in sorted(_episodes(t, family[rows], yy, int(episode_gap_s * 1e6)), key=lambda e: e[0]):
            ref = t[ep]
            split[rows[ep]] = _cut(ref, ref, fractions, emb)
            inside = benign[(t[benign] >= ref.min()) & (t[benign] <= ref.max())]
            split[rows[inside]] = _cut(t[inside], ref, fractions, emb)
            covered[inside] = True
        # benign stretches outside every episode: cut each contiguous stretch by its own times
        free = benign[~covered[benign]]
        if len(free):
            # a stretch = free flows with no attack or covered flow between them in time
            busy = np.sort(t[covered | (yy == 1)])
            stretch = np.searchsorted(busy, t[free], side="right")
            for r in np.unique(stretch):
                part = free[stretch == r]
                split[rows[part]] = _cut(t[part], t[part], fractions, emb)
    return split


def day_order(ts_us, assignment, tz_offset_h=0):
    """assignment: {"YYYY-MM-DD": [[split, fraction], ...]} cut in time order within the day."""
    ts = np.asarray(ts_us, dtype=np.int64)
    day = pd.to_datetime(ts + int(tz_offset_h * 3600e6), unit="us").strftime("%Y-%m-%d").to_numpy()
    split = np.empty(len(ts), dtype=object)
    for d, parts in assignment.items():
        rows = np.flatnonzero(day == d)
        if len(rows) == 0:
            continue
        cum = np.cumsum([f for _, f in parts])[:-1]
        cuts = np.quantile(ts[rows], cum) if len(cum) else []
        which = np.searchsorted(cuts, ts[rows], side="right")
        split[rows] = np.array([s for s, _ in parts], dtype=object)[which]
    return split


def within_capture_blocks(ts_us, capture, fractions, embargo_s=60):
    """CIC-IoT-2023: each capture (one class folder, its tcpdump files in time order) is cut by flow start time
    into consecutive blocks train -> val -> calib -> test (fractions of its flows), with the embargo between blocks."""
    ts = np.asarray(ts_us, dtype=np.int64)
    capture = np.asarray(capture)
    split = np.empty(len(ts), dtype=object)
    for c in np.unique(capture):
        rows = np.flatnonzero(capture == c)
        split[rows] = _cut(ts[rows], ts[rows], fractions, int(embargo_s * 1e6))
    return split


def make_splits(df, cfg):
    sc = cfg["splits"]
    if sc["protocol"] == "within_capture_blocks":
        return within_capture_blocks(df["first_ts_us"], df["capture"], sc["fractions"], sc.get("embargo_s", 60))
    if sc["protocol"] == "within_day_blocks":
        return within_day_blocks(df["first_ts_us"], df["family"], df["y"], sc["fractions"],
                                 sc.get("embargo_s", 60), sc.get("episode_gap_s", 600),
                                 sc.get("tz_offset_h", 0))
    if sc["protocol"] == "day_order":
        return day_order(df["first_ts_us"], sc["day_assignment"], sc.get("tz_offset_h", 0))
    raise ValueError(f"unknown split protocol {sc['protocol']}")
