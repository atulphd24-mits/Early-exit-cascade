"""
Join flow-level ground truth (Engelen et al. corrected CIC-IDS2017, or BCCC) to our PCAP flows.

Label rows are matched on the direction-free 5-tuple plus the nearest flow start time within a
tolerance. CIC-family CSVs store local wall-clock time while PCAPs are UTC, so the clock offset
is chosen as the whole-hour shift that maximizes the match rate on a sample, and it is reported.
Flows left unmatched inherit the label of their 5-tuple when it is unambiguous (see
join_labels); the rest keep label NaN and are dropped. sanity.py reports both counts.
"""

import glob
import os
import re

import numpy as np
import pandas as pd

PROTO = {"tcp": 6, "udp": 17, "icmp": 1, "6": 6, "17": 17, "1": 1, "0": 0}

# normalized column name -> candidates (lowercase, non-alphanumerics removed)
COLUMNS = {
    "src_ip": ("srcip", "sourceip"),
    "src_port": ("srcport", "sourceport"),
    "dst_ip": ("dstip", "destinationip"),
    "dst_port": ("dstport", "destinationport"),
    "proto": ("protocol", "proto"),
    "timestamp": ("timestamp", "starttime", "flowstarttime"),
    "label": ("label",),
}


def _norm(c):
    return re.sub(r"[^a-z0-9]", "", c.lower())


def load_label_csvs(path_or_glob):
    """Read every label CSV (a directory or glob) into the normalized schema."""
    paths = sorted(glob.glob(os.path.join(path_or_glob, "*.csv")) if os.path.isdir(path_or_glob)
                   else glob.glob(path_or_glob))
    if not paths:
        raise FileNotFoundError(f"no label CSVs at {path_or_glob}")
    parts = []
    for p in paths:
        head = pd.read_csv(p, nrows=0)
        lookup = {_norm(c): c for c in head.columns}
        use = {}
        for name, cands in COLUMNS.items():
            hit = next((lookup[c] for c in cands if c in lookup), None)
            if hit is None:
                raise ValueError(f"{p}: no column for {name}; header is {list(head.columns)[:20]}...")
            use[hit] = name
        df = pd.read_csv(p, usecols=list(use), low_memory=False).rename(columns=use)
        df["source_file"] = os.path.basename(p)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["proto"] = df["proto"].astype(str).str.strip().str.lower().map(PROTO).fillna(-1).astype(int)
    for c in ("src_port", "dst_port"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(int)
    ts = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
    df["ts_us"] = (ts.astype("datetime64[us]").astype("int64")).where(ts.notna())
    df["label"] = df["label"].astype(str).str.strip()
    df["attempted"] = df["label"].str.contains("attempt", case=False)
    n_bad = int(df["ts_us"].isna().sum())
    if n_bad:
        print(f"[labels] dropped {n_bad} label rows with unparseable timestamps")
    return df.dropna(subset=["ts_us"]).astype({"ts_us": "int64"})


def _key(df):
    a = df["src_ip"].astype(str) + ":" + df["src_port"].astype(str)
    b = df["dst_ip"].astype(str) + ":" + df["dst_port"].astype(str)
    lo, hi = np.where(a <= b, a, b), np.where(a <= b, b, a)
    return df["proto"].astype(str) + "|" + pd.Series(lo, index=df.index) + "|" + pd.Series(hi, index=df.index)


def _asof(flows_ts, flows_key, labels, tol_us):
    left = pd.DataFrame({"key": flows_key.values, "ts": flows_ts.values, "row": np.arange(len(flows_ts))})
    right = pd.DataFrame({"key": labels["key"].values, "ts": labels["ts_us"].values,
                          "label": labels["label"].values, "attempted": labels["attempted"].values})
    out = pd.merge_asof(left.sort_values("ts"), right.sort_values("ts"), on="ts", by="key",
                        direction="nearest", tolerance=tol_us)
    return out.sort_values("row")


def _by_day(ts_us, offset_h):
    day = pd.to_datetime(ts_us + int(offset_h * 3600e6), unit="us").dt.strftime("%Y-%m-%d %a")
    return day.value_counts().sort_index().to_dict()


def join_labels(flows, labels, tol_s=2.0, offsets_h=range(-12, 13), sample=50_000, seed=0,
                inherit_by_key=True, coverage_bin_s=600):
    """Return (flows with label/attempted columns, report dict).

    Flows starting in a coverage_bin_s time bin that holds no label row lie outside what the
    label source labelled (BCCC omits Thursday after 11:00, including Infiltration). They are
    left unlabelled and never inherit a label, so unlabelled attack traffic cannot become benign.
    """
    labels = labels.copy()
    labels["key"] = _key(labels)
    fkey = _key(flows)
    tol_us = int(tol_s * 1e6)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flows), size=min(sample, len(flows)), replace=False)
    rates = {}
    for h in offsets_h:
        shifted = labels.assign(ts_us=labels["ts_us"] - int(h * 3600e6))
        m = _asof(flows["first_ts_us"].iloc[idx], fkey.iloc[idx], shifted, tol_us)
        rates[h] = float(m["label"].notna().mean())
    best = max(rates, key=rates.get)

    shifted = labels.assign(ts_us=labels["ts_us"] - int(best * 3600e6))
    m = _asof(flows["first_ts_us"], fkey, shifted, tol_us)
    out = flows.copy()
    out["label"] = m["label"].values
    out["attempted"] = m["attempted"].values
    direct = float(out["label"].notna().mean())

    bin_us = int(coverage_bin_s * 1e6)
    covered_bins = np.unique(shifted["ts_us"].to_numpy() // bin_us)
    in_cov = pd.Series(np.isin(flows["first_ts_us"].to_numpy() // bin_us, covered_bins), index=out.index)
    out["label_covered"] = in_cov.values

    # Unmatched flows are mostly repeats/continuations of a labelled 5-tuple (DNS, NTP, flows
    # cut by the active timeout) that the label source grouped differently. They inherit the
    # label when every directly matched flow of that 5-tuple agrees; otherwise they stay NaN.
    n_inherited = 0
    if inherit_by_key:
        matched = out["label"].notna()
        per_key = pd.DataFrame({"key": fkey[matched].values, "label": out.loc[matched, "label"].values,
                                "attempted": out.loc[matched, "attempted"].values})
        agg = per_key.groupby("key").agg(n=("label", "nunique"), label=("label", "first"),
                                         attempted=("attempted", "first"))
        agg = agg[agg["n"] == 1]
        miss = ~matched & in_cov
        inh = fkey[miss].map(agg["label"])
        ok = inh.notna()
        idx = inh[ok].index
        out.loc[idx, "label"] = inh[ok].values
        out.loc[idx, "attempted"] = fkey[idx].map(agg["attempted"]).values
        n_inherited = int(ok.sum())

    report = {"offset_hours": best, "direct_match_rate": direct, "n_inherited_by_key": n_inherited,
              "match_rate": float(out["label"].notna().mean()),
              "n_outside_label_coverage": int((~in_cov).sum()),
              "outside_coverage_by_day": _by_day(flows.loc[~in_cov.values, "first_ts_us"], best),
              "sample_rates_by_offset": rates, "tolerance_s": tol_s,
              "n_flows": len(out), "n_label_rows": len(labels)}
    return out, report


def binarize(df, benign_label="BENIGN", attempted="drop"):
    """Add y (0 benign / 1 attack) and family. attempted: drop | benign | attack."""
    df = df[df["label"].notna()].copy()
    if attempted == "drop":
        df = df[~df["attempted"].astype(bool)]
    df["family"] = df["label"].str.replace(r"\s*-?\s*attempted", "", case=False, regex=True)
    df["y"] = (df["family"].str.upper() != benign_label.upper()).astype(np.int8)
    if attempted == "benign":
        df.loc[df["attempted"].astype(bool), "y"] = 0
    return df
