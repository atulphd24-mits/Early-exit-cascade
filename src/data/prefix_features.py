"""
Stage 1 features for a flow after its k-th packet, computed only from packets 1..k.

Only flows with at least k packets have a row at k: in a live stream the detector cannot know a
flow will end, so "fewer than k packets" is never an input. A flow that ends while still
ambiguous is escalated at its end (cascade/, Milestone 5).

Everything is vectorized over flows from the (n_flows, K_MAX) packet arrays built by
pcap_flows.packet_arrays. Positional columns (pos_size_i, ...) exist for every i <= K_MAX and are
NaN for i > k, so one-model-with-k and one-model-per-k share a feature space. tests/ checks that
changing packets after k never changes the features at k.
"""

import numpy as np
import pandas as pd

from src.data.pcap_flows import FLAG_NAMES


# Timing ablations (Paper 3): "drop" removes every time-derived feature; an integer floors timing to
# that many microseconds, which hides sub-millisecond RTT (the attacker's LAN position) but keeps
# application-scale timing. Only features change: decision times still use the true timestamps.
TIMING_SETS = {"host_agnostic_notiming": ("host_agnostic", "drop"),
               "host_agnostic_q1ms": ("host_agnostic", 1_000),
               "host_agnostic_q10ms": ("host_agnostic", 10_000),
               "host_agnostic_q100ms": ("host_agnostic", 100_000),
               # host-fingerprint reference (cic2017_allfeat) at the same resolutions
               "all_q1ms": ("all", 1_000), "all_q10ms": ("all", 10_000), "all_q100ms": ("all", 100_000),
               # RTT check: every timing feature dropped at k <= 2 only (TIMING_DROP_UP_TO_K); later k and
               # Stage 2 keep full / 1 ms timing
               "host_agnostic_notiming_k2": ("host_agnostic", None),
               "host_agnostic_q1ms_notiming_k2": ("host_agnostic", 1_000),
               # RTT check: no timing at k <= 2; at k >= 3 every timing feature in units of the flow's own
               # first fwd -> bwd turnaround (SYN -> SYN-ACK for TCP handshakes), so network distance cancels
               "host_agnostic_rttnorm": ("host_agnostic", None),
               "host_agnostic_q1ms_rttnorm": ("host_agnostic", 1_000)}
TIMING_DROP_UP_TO_K = {"host_agnostic_notiming_k2": 2, "host_agnostic_q1ms_notiming_k2": 2,
                       "host_agnostic_rttnorm": 2, "host_agnostic_q1ms_rttnorm": 2}
RTT_NORMALISED = {"host_agnostic_rttnorm", "host_agnostic_q1ms_rttnorm"}
TIMING_PREFIXES = ("iat_", "pos_iat_")
TIMING_COLUMNS = ("duration_us", "pkts_per_s", "pay_per_s")


def split_feature_set(feature_set):
    """(base feature set, timing treatment): treatment is None, "drop" or a quantum in microseconds."""
    return TIMING_SETS.get(feature_set, (feature_set, None))


def is_timing(column):
    return column.startswith(TIMING_PREFIXES) or column in TIMING_COLUMNS


def is_ff_timing(column):
    """Stage 2 full-flow columns measured in time (rates are derived in stage2_features)."""
    return (column == "ff_duration_us" or column.startswith(("ff_iat_", "ff_active_", "ff_idle_"))
            or "_iat_" in column)


def _masked_stats(x, mask, prefix):
    if x.shape[1] == 0:  # e.g. inter-arrival gaps at k = 1
        nan = np.full(x.shape[0], np.nan)
        return {f"{prefix}_{s}": nan for s in ("sum", "mean", "std", "min", "max")}
    cnt = mask.sum(1)
    xm = np.where(mask, x, 0.0)
    total = xm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, total / cnt, np.nan)
        var = np.where(cnt > 0, (np.where(mask, x * x, 0.0)).sum(1) / cnt - mean ** 2, np.nan)
    return {f"{prefix}_sum": total, f"{prefix}_mean": mean,
            f"{prefix}_std": np.sqrt(np.clip(var, 0, None)),
            f"{prefix}_min": np.where(cnt > 0, np.where(mask, x, np.inf).min(1), np.nan),
            f"{prefix}_max": np.where(cnt > 0, np.where(mask, x, -np.inf).max(1), np.nan)}


def _same_dir_gaps(t, mask, dmask):
    """Gap from each packet in dmask to the previous packet of the same direction (NaN otherwise)."""
    k = t.shape[1]
    prev = np.full(t.shape, np.nan)
    last = np.full(t.shape[0], np.nan)
    for i in range(k):
        sel = mask[:, i] & dmask[:, i]
        prev[sel, i] = t[sel, i] - last[sel]
        last = np.where(sel, t[:, i], last)
    return prev


def prefix_features(arrays, n_pkts, proto, k, dst_port=None, feature_set="all"):
    """
    arrays: {field: (n, K_MAX)} from packet_arrays; n_pkts, proto: (n,).
    Returns (features DataFrame, row index into the input) for the flows with n_pkts >= k.
    """
    drop_up_to_k = TIMING_DROP_UP_TO_K.get(feature_set, 0)
    rtt_norm = feature_set in RTT_NORMALISED
    feature_set, timing = split_feature_set(feature_set)
    rows = np.flatnonzero(np.asarray(n_pkts) >= k)
    k_max = arrays["t"].shape[1]
    a = {name: v[rows, :k] for name, v in arrays.items()}
    n = len(rows)
    mask = np.ones((n, k), dtype=bool)
    fwd, bwd = a["dir"] == 0, a["dir"] == 1
    f = {"k": np.full(n, k, dtype=np.float32), "proto": np.asarray(proto)[rows]}
    if dst_port is not None:
        f["dst_port"] = np.asarray(dst_port)[rows]

    f["n_fwd"] = fwd.sum(1)
    f["n_bwd"] = bwd.sum(1)
    f["fwd_frac"] = f["n_fwd"] / k
    for field, tag in (("size", "size"), ("pay", "pay")):
        for m, d in ((mask, "all"), (fwd, "fwd"), (bwd, "bwd")):
            f.update(_masked_stats(a[field], m, f"{tag}_{d}"))
    f.update({k_: v for k_, v in _masked_stats(a["hdr"], mask, "hdr_all").items()
              if k_.endswith(("_mean", "_max"))})

    t = a["t"] if not isinstance(timing, int) else a["t"] // timing * timing
    dur = t[:, k - 1] - t[:, 0]
    f["duration_us"] = dur
    gaps = np.diff(t, axis=1) if k > 1 else np.zeros((n, 0))
    f.update(_masked_stats(gaps, np.ones_like(gaps, dtype=bool), "iat_all"))
    for m, d in ((fwd, "fwd"), (bwd, "bwd")):
        g = _same_dir_gaps(t, mask, m)
        f.update(_masked_stats(np.nan_to_num(g), ~np.isnan(g), f"iat_{d}"))
    with np.errstate(invalid="ignore", divide="ignore"):
        f["bytes_per_s"] = np.where(dur > 0, f["size_all_sum"] / dur * 1e6, np.nan)
        f["pkts_per_s"] = np.where(dur > 0, k / dur * 1e6, np.nan)
        f["bwd_fwd_bytes"] = np.where(f["size_fwd_sum"] > 0, f["size_bwd_sum"] / f["size_fwd_sum"], np.nan)
        f["pay_per_s"] = np.where(dur > 0, f["pay_all_sum"] / dur * 1e6, np.nan)
        f["bwd_fwd_pay"] = np.where(f["pay_fwd_sum"] > 0, f["pay_bwd_sum"] / f["pay_fwd_sum"], np.nan)

    flags = a["flags"].astype(np.int64)
    for b, flag in enumerate(FLAG_NAMES):
        on = (flags >> b) & 1
        f[f"{flag}_all"] = on.sum(1)
        f[f"{flag}_fwd"] = (on * fwd).sum(1)
        f[f"{flag}_bwd"] = (on * bwd).sum(1)

    win = np.where(a["win"] >= 0, a["win"], np.nan)
    f["init_win_fwd"] = win[:, 0]
    first_bwd = np.where(bwd.any(1), bwd.argmax(1), -1)
    f["init_win_bwd"] = np.where(first_bwd >= 0, win[np.arange(n), np.maximum(first_bwd, 0)], np.nan)

    # positional features: signed size (+fwd/-bwd), direction, payload, gap to previous packet, flags
    sign = np.where(fwd, 1.0, -1.0)
    for i in range(k_max):
        if i < k:
            f[f"pos_size_{i + 1}"] = a["size"][:, i] * sign[:, i]
            f[f"pos_dir_{i + 1}"] = a["dir"][:, i]
            f[f"pos_pay_{i + 1}"] = a["pay"][:, i]
            f[f"pos_iat_{i + 1}"] = gaps[:, i - 1] if i > 0 else np.full(n, np.nan)
            f[f"pos_flags_{i + 1}"] = a["flags"][:, i]
        else:
            for name in ("size", "dir", "pay", "iat", "flags"):
                f[f"pos_{name}_{i + 1}"] = np.full(n, np.nan)
    if rtt_norm and k > drop_up_to_k:
        _normalise_by_turnaround(f, t, a["dir"], timing if isinstance(timing, int) else 1)
    out = pd.DataFrame({c: np.asarray(v, dtype=np.float32) for c, v in f.items()})
    if feature_set == "host_agnostic":
        out = out[host_agnostic(out.columns)]
    elif feature_set != "all":
        raise ValueError(f"unknown feature_set {feature_set}")
    if timing == "drop" or k <= drop_up_to_k:
        out = out[[c for c in out.columns if not is_timing(c)]]
    return out, rows


def _normalise_by_turnaround(f, t, direction, quantum):
    """Timing features in units of the flow's first fwd -> bwd turnaround among packets 1..k (its RTT for a
    TCP handshake), floored at the timestamp quantum; NaN when packets 1..k hold no turnaround.
    Durations and gaps are divided by it, per-second rates multiplied by it (per RTT)."""
    turn = (direction[:, :-1] == 0) & (direction[:, 1:] == 1)
    first = np.where(turn.any(1), turn.argmax(1), -1)
    rows = np.arange(len(t))
    ref = np.where(first >= 0, t[rows, np.maximum(first, 0) + 1] - t[rows, np.maximum(first, 0)], np.nan)
    ref = np.maximum(ref, quantum)
    for c in list(f):
        if is_timing(c):
            v = np.asarray(f[c], dtype=np.float64)
            f[c] = v * ref / 1e6 if c.endswith("_per_s") else v / ref


# Host fingerprints (option B, Milestone 3 review). On CIC-IDS2017 nearly all attacks come from
# one Kali machine: its OS's TCP initial window and SYN options (header length, hence IP packet
# length) identify the attacker host, not the attack. IP-length sizes and rates, header lengths
# and TCP windows are therefore excluded; payload sizes, flags, direction and timing remain.
FINGERPRINT_PREFIXES = ("size_", "pos_size_", "hdr_", "init_win_")
FINGERPRINT_COLUMNS = ("bytes_per_s", "bwd_fwd_bytes")
FF_FINGERPRINT = ("_size_", "_header_bytes", "_init_win", "_bytes")  # Stage 2 full-flow analogues


def host_agnostic(columns):
    return [c for c in columns if not c.startswith(FINGERPRINT_PREFIXES) and c not in FINGERPRINT_COLUMNS]


def full_flow_columns(columns, feature_set="all"):
    """Stage 2 full-flow feature columns (written by pcap_flows), excluding identifiers.
    host_agnostic drops IP-length sizes/bytes, header bytes and TCP windows (payload_bytes stay)."""
    feature_set, timing = split_feature_set(feature_set)
    cols = [c for c in columns if c.startswith("ff_")]
    if feature_set == "host_agnostic":
        cols = [c for c in cols if not any(p in c for p in FF_FINGERPRINT) or c.endswith("_payload_bytes")]
    if timing == "drop":
        cols = [c for c in cols if not is_ff_timing(c)]
    return cols
