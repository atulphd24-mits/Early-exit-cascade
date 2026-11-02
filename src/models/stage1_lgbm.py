"""
Stage 1: LightGBM attack scores after packet k = 1..K_MAX from prefix features only.

Two variants are compared:
  per_k  - one model per k, each trained on the flows that reach k;
  single - one model for all k, with k as a feature (positional columns beyond k are NaN).
Training rows are subsampled per k (about 10M (flow, k) rows exist; caps are per k in both
modes, set per mode in the config): every flow of a rare family is kept and the large families and benign traffic are downsampled in proportion. The
scores need not be calibrated probabilities; the conformal layer sets the thresholds.
"""

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.pcap_flows import packet_arrays
from src.data.prefix_features import prefix_features


class PrefixData:
    """Packet arrays of one split, with prefix-feature matrices built on demand per k."""

    def __init__(self, df, k_max, use_dst_port=False, drop_features=(), feature_set="all"):
        self.drop = [c for c in drop_features]
        self.feature_set = feature_set
        self.df = df.reset_index(drop=True)
        self.k_max = k_max
        self.arrays = packet_arrays(self.df, k_max)
        self.n_pkts = self.df["n_pkts"].to_numpy()
        self.proto = self.df["proto"].to_numpy()
        self.dst_port = self.df["dst_port"].to_numpy() if use_dst_port else None

    def at(self, k, rows=None):
        """(features, row index into df) for flows reaching k, optionally restricted to rows."""
        arrays, n, proto, port = self.arrays, self.n_pkts, self.proto, self.dst_port
        if rows is not None:
            arrays = {name: v[rows] for name, v in arrays.items()}
            n, proto = n[rows], proto[rows]
            port = port[rows] if port is not None else None
        X, idx = prefix_features(arrays, n, proto, k, port, self.feature_set)
        if self.drop:
            X = X.drop(columns=[c for c in self.drop if c in X.columns])
        return X, (idx if rows is None else np.asarray(rows)[idx])


def sample_rows(family, cap, min_per_family, rng):
    """Row positions: each family keeps min(n, max(min_per_family, n * cap / N)) rows."""
    family = np.asarray(family)
    n_total = len(family)
    if cap is None or n_total <= cap:
        return np.arange(n_total)
    keep = []
    for fam in np.unique(family):
        rows = np.flatnonzero(family == fam)
        n = min(len(rows), max(min_per_family, round(len(rows) * cap / n_total)))
        keep.append(rng.choice(rows, size=n, replace=False))
    return np.sort(np.concatenate(keep))


def _xy(data, k, cap, min_per_family, rng):
    reach = np.flatnonzero(data.n_pkts >= k)
    rows = reach[sample_rows(data.df["family"].to_numpy()[reach], cap, min_per_family, rng)]
    X, idx = data.at(k, rows)
    return X, data.df["y"].to_numpy()[idx]


class Stage1:
    def __init__(self, mode, k_max, params, train_cap, val_cap, min_per_family=5000,
                 early_stopping=50, seed=42):
        assert mode in ("per_k", "single")
        self.mode, self.k_max, self.params = mode, k_max, dict(params)
        self.train_cap, self.val_cap = train_cap, val_cap
        self.min_per_family, self.early_stopping, self.seed = min_per_family, early_stopping, seed
        self.models = {}

    def _fit_one(self, Xtr, ytr, Xva, yva):
        model = lgb.LGBMClassifier(**self.params, random_state=self.seed, verbose=-1)
        model.fit(Xtr, ytr, eval_X=Xva, eval_y=yva, eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        return model.booster_

    def fit(self, train, val, log=print):
        rng = np.random.default_rng(self.seed)
        if self.mode == "per_k":
            for k in range(1, self.k_max + 1):
                Xtr, ytr = _xy(train, k, self.train_cap, self.min_per_family, rng)
                Xva, yva = _xy(val, k, self.val_cap, self.min_per_family // 5, rng)
                self.models[k] = self._fit_one(Xtr, ytr, Xva, yva)
                log(f"[stage1 per_k] k={k}: train {len(ytr):,} rows ({ytr.mean():.2f} attack), "
                    f"{self.models[k].best_iteration} trees")
        else:
            # train_cap / val_cap are per k here too (set smaller in the config for this mode)
            parts_tr = [_xy(train, k, self.train_cap, self.min_per_family, rng) for k in range(1, self.k_max + 1)]
            parts_va = [_xy(val, k, self.val_cap, self.min_per_family // 5, rng) for k in range(1, self.k_max + 1)]
            Xtr = pd.concat([p[0] for p in parts_tr], ignore_index=True)
            ytr = np.concatenate([p[1] for p in parts_tr])
            Xva = pd.concat([p[0] for p in parts_va], ignore_index=True)
            yva = np.concatenate([p[1] for p in parts_va])
            self.models[0] = self._fit_one(Xtr, ytr, Xva, yva)
            log(f"[stage1 single] train {len(ytr):,} rows ({ytr.mean():.2f} attack), "
                f"{self.models[0].best_iteration} trees")
        return self

    def booster(self, k):
        return self.models[k if self.mode == "per_k" else 0]

    def predict(self, k, X, num_threads=0):
        b = self.booster(k)
        return b.predict(X, num_iteration=b.best_iteration, num_threads=num_threads)

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        for k, b in self.models.items():
            b.save_model(os.path.join(out_dir, f"model_k{k}.txt"))
        json.dump({"mode": self.mode, "k_max": self.k_max}, open(os.path.join(out_dir, "meta.json"), "w"))

    @classmethod
    def load(cls, out_dir):
        meta = json.load(open(os.path.join(out_dir, "meta.json")))
        obj = cls.__new__(cls)
        obj.mode, obj.k_max = meta["mode"], meta["k_max"]
        keys = range(1, obj.k_max + 1) if obj.mode == "per_k" else [0]
        obj.models = {k: lgb.Booster(model_file=os.path.join(out_dir, f"model_k{k}.txt")) for k in keys}
        return obj
