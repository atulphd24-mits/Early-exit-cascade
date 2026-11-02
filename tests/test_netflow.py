import numpy as np
import pandas as pd

from src.eval.netflow_eval import features, ordered_split


def test_ordered_split_per_family_and_basis():
    n = 1000
    df = pd.DataFrame({"Attack": np.where(np.arange(n) % 5 == 0, "DoS", "Benign"), "Label": (np.arange(n) % 5 == 0).astype(int),
                       "IN_BYTES": np.arange(n, dtype=float), "MIN_TTL": 64, "L4_DST_PORT": 80, "_row": np.arange(n)})
    split, key, basis = ordered_split(df)
    assert "row order" in basis
    for fam in ("DoS", "Benign"):
        m = df["Attack"].to_numpy() == fam
        tr, te = key[m & (split == "train")], key[m & (split == "test")]
        assert tr.max() < te.min() and abs((split[m] == "test").mean() - 0.2) < 0.02
    df["FLOW_START_MILLISECONDS"] = np.arange(n)[::-1]
    _, _, basis = ordered_split(df)
    assert "timestamp" in basis
    X, cols = features(df)
    assert "MIN_TTL" not in cols and "L4_DST_PORT" not in cols and "IN_BYTES" in cols
