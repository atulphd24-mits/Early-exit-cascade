"""
Attack-type head for alert correlation (Milestone 6).

A multi-class LightGBM over the attack families, trained on the train split's attack flows with
the same prefix features Stage 1 sees (k is a feature, positions beyond k are NaN), pooled over
k = 1..K_MAX. It runs only on alerted flows, at the packet where the alert was raised (Stage 2
alerts use the flow's last Stage 1 prefix), so it adds no waiting.
"""

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.stage1_lgbm import sample_rows


class TypeHead:
    def __init__(self, params, k_max, cap_per_k=20000, min_per_family=1500, early_stopping=30, seed=42):
        self.params, self.k_max = dict(params), k_max
        self.cap, self.min_per_family, self.early_stopping, self.seed = cap_per_k, min_per_family, early_stopping, seed

    def _xy(self, data, rng, cap, min_fam):
        att = np.flatnonzero(data.df["y"].to_numpy() == 1)
        fam = data.df["family"].to_numpy()
        Xs, ys = [], []
        for k in range(1, self.k_max + 1):
            reach = att[data.n_pkts[att] >= k]
            if len(reach) == 0:
                continue
            rows = reach[sample_rows(fam[reach], cap, min_fam, rng)]
            X, idx = data.at(k, rows)
            Xs.append(X)
            ys.append(fam[idx])
        return pd.concat(Xs, ignore_index=True), np.concatenate(ys)

    def fit(self, train, val, log=print):
        rng = np.random.default_rng(self.seed)
        Xtr, ftr = self._xy(train, rng, self.cap, self.min_per_family)
        Xva, fva = self._xy(val, rng, self.cap // 4, self.min_per_family // 5)
        self.classes = sorted(set(ftr))
        idx = {c: i for i, c in enumerate(self.classes)}
        keep = np.isin(fva, self.classes)
        params = {**self.params, "objective": "multiclass", "num_class": len(self.classes)}
        model = lgb.LGBMClassifier(**params, random_state=self.seed, verbose=-1)
        model.fit(Xtr, np.array([idx[c] for c in ftr]), eval_X=Xva[keep], eval_y=np.array([idx[c] for c in fva[keep]]),
                  callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        self.booster = model.booster_
        log(f"[type] {len(self.classes)} families, {len(ftr):,} training prefixes, {self.booster.best_iteration} trees")
        return self

    def predict(self, X, num_threads=0):
        # training pools prefixes over k: when the feature set differs by k (no timing at k <= 2) the training
        # columns are the union and the missing ones are NaN; give every prefix the same columns (no-op otherwise)
        if isinstance(X, pd.DataFrame):
            X = X.reindex(columns=self.booster.feature_name())
        p = self.booster.predict(X, num_iteration=self.booster.best_iteration, num_threads=num_threads)
        return np.array(self.classes, dtype=object)[np.asarray(p).argmax(1)]

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.booster.save_model(os.path.join(out_dir, "type_head.txt"))
        json.dump({"classes": self.classes}, open(os.path.join(out_dir, "type_head.json"), "w"))

    @classmethod
    def load(cls, out_dir):
        obj = cls.__new__(cls)
        obj.booster = lgb.Booster(model_file=os.path.join(out_dir, "type_head.txt"))
        obj.classes = json.load(open(os.path.join(out_dir, "type_head.json")))["classes"]
        return obj
