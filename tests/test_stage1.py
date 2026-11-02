import numpy as np
import pandas as pd

from src.models.stage1_lgbm import PrefixData, Stage1, sample_rows

K = 5


def _flows(n, seed):
    """Attacks send big first packets; benign small ones."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    cols = {"n_pkts": rng.integers(1, 9, n), "proto": 6, "dst_port": 80, "y": y,
            "family": np.where(y == 1, "DoS", "Benign")}
    for i in range(1, K + 1):
        cols[f"t_{i}"] = (i - 1) * 1000.0
        cols[f"size_{i}"] = np.where(y == 1, 1200, 80) + rng.normal(0, 200, n)
        for name in ("pay", "dir", "flags", "hdr", "win"):
            cols[f"{name}_{i}"] = 0.0
    return pd.DataFrame(cols)


def test_sample_rows_keeps_rare_families():
    fam = np.array(["big"] * 10000 + ["rare"] * 30)
    rows = sample_rows(fam, cap=1000, min_per_family=50, rng=np.random.default_rng(0))
    assert (fam[rows] == "rare").sum() == 30 and len(rows) < 1200


def test_stage1_modes_train_and_rank():
    tr, va, te = (PrefixData(_flows(3000, s), K) for s in (0, 1, 2))
    params = {"n_estimators": 50, "num_leaves": 7, "n_jobs": 2}
    for mode in ("per_k", "single"):
        m = Stage1(mode, K, params, train_cap=2000, val_cap=1000, min_per_family=100).fit(tr, va, log=lambda *_: None)
        for k in (1, K):
            X, idx = te.at(k)
            p = m.predict(k, X)
            y = te.df["y"].to_numpy()[idx]
            assert len(p) == len(idx) and p[y == 1].mean() > p[y == 0].mean() + 0.5
