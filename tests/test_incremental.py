import numpy as np

from src.cascade.incremental import FlowFeatures
from src.data.prefix_features import prefix_features

K = 20


def _flows(n, rng):
    t = np.cumsum(rng.exponential(1000, size=(n, K)), axis=1)
    t -= t[:, :1]
    d = rng.integers(0, 2, (n, K)).astype(float)
    d[:, 0] = 0                               # packet 1 defines the forward direction
    d[: n // 4, 1:] = 0                       # some flows never answer (empty bwd groups)
    return {"t": np.round(t), "size": rng.integers(40, 1500, (n, K)).astype(float),
            "pay": rng.integers(0, 1400, (n, K)).astype(float), "dir": d,
            "flags": rng.integers(0, 256, (n, K)).astype(float),
            "hdr": rng.integers(20, 60, (n, K)).astype(float),
            "win": np.where(rng.random((n, K)) < 0.1, -1, rng.integers(0, 65535, (n, K))).astype(float)}


def test_incremental_matches_batch_features():
    rng = np.random.default_rng(0)
    n = 300
    arr = _flows(n, rng)
    n_pkts = rng.integers(1, K + 1, n)
    proto = rng.choice([6, 17], n)
    for fset in ("all", "host_agnostic", "host_agnostic_notiming_k2"):
        # the main model drops timing at k <= 2 only, so its feature names differ by k
        cols = {k: list(prefix_features(arr, np.full(n, K), proto, k, feature_set=fset)[0].columns)
                for k in range(1, K + 1)}
        states = [FlowFeatures(cols, proto[i], K) for i in range(n)]
        for k in range(1, K + 1):
            batch, rows = prefix_features(arr, n_pkts, proto, k, feature_set=fset)
            for i in range(n):
                if n_pkts[i] >= k:
                    states[i].add(*(arr[f][i, k - 1] for f in ("t", "size", "pay", "dir", "flags", "hdr", "win")))
            inc = np.stack([states[i].vector() for i in rows]) if len(rows) else np.zeros((0, len(cols[k])))
            assert np.allclose(inc, batch.to_numpy(), rtol=1e-5, atol=1e-6, equal_nan=True), (fset, k)
