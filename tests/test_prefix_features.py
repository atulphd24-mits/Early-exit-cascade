import numpy as np

from src.data.prefix_features import prefix_features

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
