import numpy as np
import pandas as pd

from src.data.prefix_features import is_ff_timing, is_timing, prefix_features
from src.models.stage2_hybrid import stage2_features

K = 20


def _random_arrays(n, rng):
    t = np.cumsum(rng.exponential(1000, size=(n, K)), axis=1)
    t -= t[:, :1]
    return {"t": t, "size": rng.integers(40, 1500, (n, K)).astype(float),
            "pay": rng.integers(0, 1400, (n, K)).astype(float),
            "dir": rng.integers(0, 2, (n, K)).astype(float),
            "flags": rng.integers(0, 256, (n, K)).astype(float),
            "hdr": np.full((n, K), 40.0), "win": rng.integers(0, 65535, (n, K)).astype(float)}


def test_no_future_packet_leaks():
    """Features at k must not change when packets after k (or the total length) change."""
    rng = np.random.default_rng(0)
    n = 300
    arrays = _random_arrays(n, rng)
    n_pkts = np.full(n, K)
    proto = np.full(n, 6)
    for k in (1, 2, 5, 13, 20):
        base, rows = prefix_features(arrays, n_pkts, proto, k)
        changed = {name: v.copy() for name, v in arrays.items()}
        other = _random_arrays(n, np.random.default_rng(k))
        for name in changed:
            changed[name][:, k:] = other[name][:, k:]
        changed["t"][:, k:] += changed["t"][:, [k - 1]]
        alt, rows2 = prefix_features(changed, n_pkts + 7, proto, k)
        assert (rows == rows2).all()
        assert np.array_equal(base.to_numpy(), alt.to_numpy(), equal_nan=True), k


def test_only_flows_reaching_k_and_values():
    rng = np.random.default_rng(1)
    arrays = _random_arrays(4, rng)
    feats, rows = prefix_features(arrays, np.array([1, 3, 5, 20]), np.full(4, 6), 3)
    assert list(rows) == [1, 2, 3]
    r, i = 0, 1
    sizes = arrays["size"][i, :3]
    assert np.isclose(feats["size_all_sum"][r], sizes.sum())
    assert np.isclose(feats["size_all_max"][r], sizes.max())
    assert np.isclose(feats["duration_us"][r], arrays["t"][i, 2] - arrays["t"][i, 0], rtol=1e-6)
    assert np.isnan(feats["pos_size_4"]).all() and not np.isnan(feats["pos_size_3"]).any()
    assert feats["n_fwd"][r] + feats["n_bwd"][r] == 3


def test_k1_has_no_gap_features():
    arrays = _random_arrays(3, np.random.default_rng(2))
    feats, _ = prefix_features(arrays, np.full(3, 5), np.full(3, 6), 1)
    assert np.isnan(feats["iat_all_mean"]).all()


def test_host_agnostic_ignores_sizes_headers_windows():
    """Option B: changing IP lengths, header lengths or TCP windows (the attacker-OS fingerprint)
    must not change a single host-agnostic feature."""
    rng = np.random.default_rng(4)
    arrays = _random_arrays(200, rng)
    other = {name: v.copy() for name, v in arrays.items()}
    other["size"] = arrays["size"] + rng.integers(1, 40, arrays["size"].shape)
    other["hdr"] = arrays["hdr"] + 20
    other["win"] = rng.integers(0, 65535, arrays["win"].shape).astype(float)
    for k in (1, 3, 20):
        a, _ = prefix_features(arrays, np.full(200, K), np.full(200, 6), k, feature_set="host_agnostic")
        b, _ = prefix_features(other, np.full(200, K), np.full(200, 6), k, feature_set="host_agnostic")
        assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)
        assert not any(c.startswith(("size_", "pos_size_", "hdr_", "init_win_")) for c in a.columns)
        assert {"pos_dir_1", "pay_per_s", "pos_pay_1"} <= set(a.columns)


def test_full_flow_host_agnostic_columns():
    from src.data.prefix_features import full_flow_columns
    cols = ["ff_fwd_size_mean", "ff_fwd_bytes", "ff_fwd_payload_bytes", "ff_fwd_header_bytes",
            "ff_fwd_init_win", "ff_fwd_payload_mean", "ff_iat_mean", "ff_fwd_syn", "src_ip"]
    assert full_flow_columns(cols, "host_agnostic") == [
        "ff_fwd_payload_bytes", "ff_fwd_payload_mean", "ff_iat_mean", "ff_fwd_syn"]


def _timing_case(n=50, seed=3):
    rng = np.random.default_rng(seed)
    return _random_arrays(n, rng), np.full(n, K), np.full(n, 6)


def test_notiming_removes_every_time_feature_and_nothing_else():
    arrays, n_pkts, proto = _timing_case()
    base, _ = prefix_features(arrays, n_pkts, proto, 5, feature_set="host_agnostic")
    drop, _ = prefix_features(arrays, n_pkts, proto, 5, feature_set="host_agnostic_notiming")
    gone = set(base.columns) - set(drop.columns)
    assert gone == {c for c in base.columns if is_timing(c)} and gone
    assert not [c for c in drop.columns if "iat" in c or "dur" in c or "per_s" in c]
    assert base[drop.columns].equals(drop)


def test_quantised_timing_hides_lan_rtt_but_keeps_coarse_gaps():
    arrays, n_pkts, proto = _timing_case(2)
    t = np.zeros((2, K))
    t[0, 1:], t[1, 1:] = 50.0, 440.0            # attacker vs benign RTT in microseconds
    t[:, 2:] += 25_000.0                        # application-scale gap, same in both flows
    arrays["t"], before = t, t.copy()
    q, _ = prefix_features(arrays, n_pkts, proto, 3, feature_set="host_agnostic_q1ms")
    raw, _ = prefix_features(arrays, n_pkts, proto, 3, feature_set="host_agnostic")
    assert raw["pos_iat_2"].iloc[0] != raw["pos_iat_2"].iloc[1]
    assert q["pos_iat_2"].iloc[0] == q["pos_iat_2"].iloc[1] == 0
    assert q["pos_iat_3"].iloc[0] == q["pos_iat_3"].iloc[1] == 25_000
    assert np.array_equal(arrays["t"], before)  # decision times read this array: it must stay exact


def test_stage2_timing_sets():
    rng = np.random.default_rng(0)
    cols = ["ff_duration_us", "ff_iat_min", "ff_fwd_iat_mean", "ff_active_mean", "ff_idle_max",
            "ff_fwd_pkts", "ff_bwd_pkts", "ff_fwd_payload_bytes", "ff_bwd_payload_bytes"]
    df = pd.DataFrame(rng.integers(1, 90_000, (20, len(cols))).astype(float), columns=cols).assign(proto=6)
    base = stage2_features(df, "host_agnostic")
    drop = stage2_features(df, "host_agnostic_notiming")
    assert not [c for c in drop.columns if is_ff_timing(c) or c.endswith("_per_s")]
    assert {"ff_fwd_pkts", "ff_bwd_fwd_payload", "ff_fwd_frac", "proto"} <= set(drop.columns)
    q = stage2_features(df, "host_agnostic_q10ms")
    assert list(q.columns) == list(base.columns)
    assert (q["ff_iat_min"] % 10_000 == 0).all() and q["ff_fwd_pkts"].equals(base["ff_fwd_pkts"])


def test_rtt_normalised_timing_is_invariant_to_network_distance():
    """Scaling every packet time (a host 300x further away) leaves the rttnorm features unchanged; there is
    no timing at k <= 2."""
    rng = np.random.default_rng(3)
    n, K = 200, 20
    t = np.cumsum(rng.integers(1, 500, (n, K)), 1).astype(float)
    t[:, 0] = 0
    a = {f: rng.integers(0, 100, (n, K)).astype(float) for f in ("size", "pay", "flags", "hdr", "win")}
    a["dir"] = rng.integers(0, 2, (n, K)).astype(float)
    a["dir"][:, 0], a["dir"][:, 1] = 0, 1
    from src.data.prefix_features import is_timing
    X2, _ = prefix_features({**a, "t": t}, np.full(n, K), np.full(n, 6), 2, None, "host_agnostic_rttnorm")
    assert not any(is_timing(c) for c in X2.columns)
    near, _ = prefix_features({**a, "t": t}, np.full(n, K), np.full(n, 6), 8, None, "host_agnostic_rttnorm")
    far, _ = prefix_features({**a, "t": t * 300}, np.full(n, K), np.full(n, 6), 8, None, "host_agnostic_rttnorm")
    np.testing.assert_allclose(near.to_numpy(), far.to_numpy(), rtol=1e-5, equal_nan=True)


def test_cutoff_features_keep_short_flows_at_their_last_packet():
    import pandas as pd
    from src.eval.external_baselines import cutoff_features
    rng = np.random.default_rng(0)
    n, k_max = 30, 6
    n_pkts = rng.integers(1, k_max + 1, n)
    arrays = {f: rng.integers(0, 50, (n, k_max)).astype(np.float64) for f in ("size", "pay", "flags", "hdr", "win")}
    arrays["dir"] = rng.integers(0, 2, (n, k_max)).astype(np.float64)
    arrays["t"] = np.cumsum(rng.integers(1, 1000, (n, k_max)), axis=1).astype(np.float64) - 1
    arrays["t"][:, 0] = 0
    d = {"y": np.zeros(n), "arrays": arrays, "n_pkts": n_pkts, "proto": np.full(n, 6)}
    X = cutoff_features(d, 4, "host_agnostic")
    assert len(X) == n and np.array_equal(X["k"].to_numpy(), np.minimum(n_pkts, 4))
    i = int(np.flatnonzero(n_pkts == 2)[0])
    ref, idx = prefix_features({f: v[[i]] for f, v in arrays.items()}, n_pkts[[i]], np.array([6]), 2, None,
                               "host_agnostic")
    pd.testing.assert_series_equal(X.iloc[i][ref.columns].reset_index(drop=True),
                                   ref.iloc[0].reset_index(drop=True), check_names=False)
