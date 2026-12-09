"""
Stage 2: accurate refiner for the flows Stage 1 escalates.

  supervised score  - LightGBM on host-agnostic full-flow features (trained on all train flows)
  anomaly score     - benign-only autoencoder reconstruction error
  fusion            - "stacking": logistic regression on [LightGBM logit, log AE error], fitted
                      on the val split; or "weighted": w * rank(LightGBM) + (1 - w) * rank(AE)
                      with ranks taken against the val distribution
The fused score gets a conformal alert threshold in the evaluation / cascade (alert if above,
dismiss otherwise: Stage 2 is the last stage, so it never waits).
"""

import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from src.data.prefix_features import full_flow_columns, is_ff_timing, split_feature_set
from src.models.autoencoder import BenignAutoencoder


def stage2_features(df, feature_set="host_agnostic"):
    timing = split_feature_set(feature_set)[1]
    cols = full_flow_columns(df.columns, feature_set)
    X = df[cols].astype(np.float32).copy()
    dur = df["ff_duration_us"].to_numpy(np.float64)
    if isinstance(timing, int):   # full-flow statistics have no packet times left, so floor the values
        dur = np.floor(dur / timing) * timing
        for c in filter(is_ff_timing, cols):
            X[c] = (np.floor(df[c].to_numpy(np.float64) / timing) * timing).astype(np.float32)
    n = (df["ff_fwd_pkts"] + df["ff_bwd_pkts"]).to_numpy(np.float64)
    pay = (df["ff_fwd_payload_bytes"] + df["ff_bwd_payload_bytes"]).to_numpy(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        X["ff_pkts_per_s"] = np.where(dur > 0, n / dur * 1e6, np.nan)
        X["ff_payload_per_s"] = np.where(dur > 0, pay / dur * 1e6, np.nan)
        X["ff_bwd_fwd_payload"] = np.where(df["ff_fwd_payload_bytes"] > 0,
                                           df["ff_bwd_payload_bytes"] / df["ff_fwd_payload_bytes"], np.nan)
        X["ff_fwd_frac"] = df["ff_fwd_pkts"] / n
    if timing == "drop":
        X = X.drop(columns=["ff_pkts_per_s", "ff_payload_per_s"])
    X["proto"] = df["proto"].astype(np.float32)
    return X


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class Stage2:
    def __init__(self, params, ae_params, fusion="stacking", weight=0.7, early_stopping=50, seed=42):
        self.params, self.ae_params = dict(params), dict(ae_params)
        self.fusion, self.weight, self.early_stopping, self.seed = fusion, weight, early_stopping, seed

    def fit(self, Xtr, ytr, Xva, yva, ae_train_cap=300_000, log=print):
        model = lgb.LGBMClassifier(**self.params, random_state=self.seed, verbose=-1)
        model.fit(Xtr, ytr, eval_X=Xva, eval_y=yva, eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        self.lgbm = model.booster_
        log(f"[stage2] lightgbm: {self.lgbm.best_iteration} trees on {len(ytr):,} flows")

        rng = np.random.default_rng(self.seed)
        ben_tr = np.flatnonzero(ytr == 0)
        ben_tr = rng.choice(ben_tr, size=min(ae_train_cap, len(ben_tr)), replace=False)
        ben_va = np.flatnonzero(yva == 0)
        ben_va = rng.choice(ben_va, size=min(ae_train_cap // 5, len(ben_va)), replace=False)
        self.ae = BenignAutoencoder(**self.ae_params, seed=self.seed).fit(
            Xtr.iloc[ben_tr].to_numpy(), Xva.iloc[ben_va].to_numpy(), log)

        s_l, s_a = self.components(Xva)
        if self.fusion == "stacking":
            self.stacker = LogisticRegression(C=1.0, max_iter=1000).fit(np.c_[s_l, s_a], yva)
            log(f"[stage2] stacking weights lgbm={self.stacker.coef_[0][0]:.3f} ae={self.stacker.coef_[0][1]:.3f}")
        else:
            self.ref_l, self.ref_a = np.sort(s_l), np.sort(s_a)
        return self

    def components(self, X, num_threads=0):
        """(LightGBM logit, log AE error)."""
        p = self.lgbm.predict(X, num_iteration=self.lgbm.best_iteration, num_threads=num_threads)
        if not hasattr(self, "ae"):    # loaded with score="lgbm": no AE component
            return _logit(p), np.full(len(p), np.nan)
        return _logit(p), np.log(self.ae.score(X.to_numpy() if hasattr(X, "to_numpy") else X) + 1e-9)

    def fuse(self, s_l, s_a):
        if self.fusion == "stacking":
            # same as stacker.predict_proba(...)[:, 1], without sklearn's per-call overhead
            z = self.stacker.coef_[0][0] * s_l + self.stacker.coef_[0][1] * s_a + self.stacker.intercept_[0]
            return 1.0 / (1.0 + np.exp(-z))
        r_l = np.searchsorted(self.ref_l, s_l) / len(self.ref_l)
        r_a = np.searchsorted(self.ref_a, s_a) / len(self.ref_a)
        return self.weight * r_l + (1 - self.weight) * r_a

    def score(self, X, num_threads=0):
        if getattr(self, "score_mode", "fused") == "lgbm":   # Paper 4 Stage 2: LightGBM probability only
            return self.lgbm.predict(X, num_iteration=self.lgbm.best_iteration, num_threads=num_threads)
        return self.fuse(*self.components(X, num_threads))

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.lgbm.save_model(os.path.join(out_dir, "lgbm.txt"))
        torch.save(self.ae.state(), os.path.join(out_dir, "ae.pt"))
        meta = {k: getattr(self, k) for k in ("fusion", "weight") }
        meta.update({k: getattr(self, k) for k in ("stacker", "ref_l", "ref_a") if hasattr(self, k)})
        pickle.dump(meta, open(os.path.join(out_dir, "fusion.pkl"), "wb"))

    @classmethod
    def load(cls, out_dir, score="fused"):
        """score: "fused" (LightGBM + AE stacking) or "lgbm" (LightGBM probability only; the AE is not loaded)."""
        assert score in ("fused", "lgbm"), score
        obj = cls.__new__(cls)
        obj.score_mode = score
        obj.lgbm = lgb.Booster(model_file=os.path.join(out_dir, "lgbm.txt"))
        if score == "fused":
            obj.ae = BenignAutoencoder.from_state(torch.load(os.path.join(out_dir, "ae.pt"), weights_only=False))
        for k, v in pickle.load(open(os.path.join(out_dir, "fusion.pkl"), "rb")).items():
            setattr(obj, k, v)
        return obj
