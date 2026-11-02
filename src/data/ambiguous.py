"""
Ambiguous labels (Milestone 4 review, decision 1a).

On CIC-IDS2017, 98.9% of attack flows involve the attacker's NAT address 172.16.0.1, but 207
flows touching it are labelled benign, all inside the Tuesday SSH-Patator window
(192.168.10.51 -> 172.16.0.1:443). They are most likely attack-related traffic the label source
marked benign. Rule: a flow is "ambiguous" if it is labelled benign, has an attacker address
as an endpoint, and starts inside a labelled attack episode (same definition as the splits:
attack flows of one family with gaps <= episode_gap_s). The flag is written by `prepare`;
loaders drop flagged flows when labels.ambiguous.drop is true, identically in every split.
"""

import numpy as np
import pandas as pd

from src.data.splits import _episodes


def ambiguous_mask(df, attacker_ips, episode_gap_s=600):
    ts = df["first_ts_us"].to_numpy(np.int64)
    y, fam = df["y"].to_numpy(), df["family"].to_numpy()
    in_window = np.zeros(len(df), dtype=bool)
    for _, ep in _episodes(ts, fam, y, int(episode_gap_s * 1e6)):
        lo, hi = ts[ep].min(), ts[ep].max()
        in_window |= (ts >= lo) & (ts <= hi)
    touches = df["src_ip"].isin(attacker_ips).to_numpy() | df["dst_ip"].isin(attacker_ips).to_numpy()
    return (y == 0) & touches & in_window


def ambiguous_report(df, mask):
    split = df["split"].fillna("dropped_embargo")
    day = pd.to_datetime(df["first_ts_us"], unit="us").dt.strftime("%a")
    return pd.crosstab([day[mask], df.loc[mask, "dst_port"]], split[mask], margins=True, margins_name="total")


def drop_ambiguous(df, cfg):
    """Loader-side filter: remove flagged flows if the config asks for it."""
    if cfg["labels"].get("ambiguous", {}).get("drop", False) and "ambiguous" in df.columns:
        return df[~df["ambiguous"].to_numpy()]
    return df
