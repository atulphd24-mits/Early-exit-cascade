"""
CIC-IoT-2023 per-file leakage check (rule (a) labels: every flow labelled by its folder), run BEFORE the main
cascade. Question: can a model trained on folder labels score well by recognising WHICH CAPTURE a flow comes from,
rather than the attack? Three checks, all with the main model's features (host_agnostic_notiming_k2) at k = 3
(early exit) and k = 20 (k_max; shorter flows use all their packets), LightGBM, the within-capture time split
(train = start of each capture, test = end):

  1. capture from background: only flows rule (b) calls benign background (no attacking device involved),
     labelled by their folder. Balanced accuracy vs chance (1 / folders), and per attack folder the AUC of
     "background of this folder" vs Benign_Final. Well above chance = the captures differ in their background
     traffic, so a folder label is learnable without seeing any attack.
  2. file from flows: inside every multi-file folder (tcpdump splits in time order), every flow labelled by its
     file. Balanced accuracy vs chance. Above chance = time-local artefacts per file, i.e. a random flow split
     (as in the published CSVs) leaks; our split is time-ordered within the capture.
  3. what rule (a) does to the false alarms: an attack-vs-benign model trained on folder labels (rule a),
     scored on the test split with rule (b) labels. Alert rate on rule (b) background of attack folders vs on
     Benign_Final at the threshold that gives 1% FAR on Benign_Final calib flows. A high rate on background =
     the rule (a) model flags the capture, not the attack.

  python scripts/ciciot_leakage.py [--config configs/ciciot2023.yaml] [--max-per-file N] [--out DIR]

Excluded (rule b) flows take part in 1 and 3 only through their folder label in rule (a) training (3).
Writes <out>/{capture_from_background,file_from_flows,rule_a_alerts}.csv (default results/ciciot2023/leakage).
"""

import argparse
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import data_dir, load_config  # noqa: E402
from src.data.ciciot import BENIGN_FOLDER  # noqa: E402
from src.data.pcap_flows import packet_arrays  # noqa: E402
from src.eval.external_baselines import cutoff_features  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402

KS = (3, 20)
PARAMS = dict(n_estimators=300, learning_rate=0.1, num_leaves=63, min_child_samples=50, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def load(cfg, max_per_file, seed):
    df = pd.read_parquet(os.path.join(data_dir(cfg), "flows_labelled.parquet"))
    df = df[df["split"].notna()]                      # embargo gaps out; val kept for the per-file check
    if max_per_file:                      # same draw for every check; time order kept
        rng = np.random.default_rng(seed)
        keep = [idx if len(idx) <= max_per_file else np.sort(rng.choice(idx, max_per_file, False))
                for idx in df.groupby(["capture", "pcap"]).indices.values()]
        df = df.iloc[np.sort(np.concatenate(keep))]
    return df.reset_index(drop=True)


def features(df, k, cfg):
    d = {"arrays": packet_arrays(df, cfg["flows"]["k_max"]), "n_pkts": df["n_pkts"].to_numpy(),
         "proto": df["proto"].to_numpy(), "y": df["y"].to_numpy()}
    return cutoff_features(d, k, cfg["features"]["set"])


def fit(X, y, threads, seed):
    m = lgb.LGBMClassifier(**PARAMS, n_jobs=threads, random_state=seed, class_weight="balanced")
    return m.fit(X, y)


def capture_from_background(df, X, k, threads, seed):
    bg = (df["label_b"] == "benign").to_numpy()
    tr, te = bg & (df["split"] == "train").to_numpy(), bg & (df["split"] == "test").to_numpy()
    m = fit(X[tr], df["capture"][tr], threads, seed)
    pred, proba = m.predict(X[te]), m.predict_proba(X[te])
    y = df["capture"][te].to_numpy()
    rows = [{"k": k, "check": "all folders", "n_test": int(te.sum()), "classes": len(m.classes_),
             "balanced_accuracy": balanced_accuracy_score(y, pred), "chance": 1 / len(m.classes_)}]
    ben = list(m.classes_).index(BENIGN_FOLDER)
    for j, c in enumerate(m.classes_):
        if c == BENIGN_FOLDER:
            continue
        s = (y == c) | (y == BENIGN_FOLDER)
        if (y[s] == c).sum() == 0:
            continue
        score = proba[s, j] / (proba[s, j] + proba[s, ben] + 1e-12)
        rows.append({"k": k, "check": f"{c} background vs {BENIGN_FOLDER}", "n_test": int((y[s] == c).sum()),
                     "auc": roc_auc_score(y[s] == c, score)})
    return rows


def file_from_flows(df, X, k, threads, seed):
    rows = []
    for c, g in df.groupby("capture"):
        if g["pcap"].nunique() < 2:
            continue
        # the capture-level time split puts different files in different splits; cut each FILE in time
        # instead (first 70% train, rest test, one flow skipped at the cut)
        tr, te = [], []
        for _, f in g.groupby("pcap"):
            n = len(f)
            tr += list(f.index[: int(0.7 * n)])
            te += list(f.index[int(0.7 * n) + 1:])
        m = fit(X.loc[tr], df.loc[tr, "pcap"], threads, seed)
        y = df.loc[te, "pcap"].to_numpy()
        rows.append({"k": k, "capture": c, "files": g["pcap"].nunique(), "n_test": len(te),
                     "balanced_accuracy": balanced_accuracy_score(y, m.predict(X.loc[te])),
                     "chance": 1 / g["pcap"].nunique()})
    return rows


def rule_a_alerts(df, X, k, threads, seed, far=0.01):
    y_a = (df["capture"] != BENIGN_FOLDER).astype(int).to_numpy()
    tr = (df["split"] == "train").to_numpy()
    m = fit(X[tr], y_a[tr], threads, seed)
    s = m.predict_proba(X)[:, 1]
    cal_ben = (df["split"] == "calib").to_numpy() & (df["capture"] == BENIGN_FOLDER).to_numpy()
    t = np.quantile(s[cal_ben], 1 - far)
    te = (df["split"] == "test").to_numpy()
    rows = []
    for c, g in df[te].groupby("capture"):
        for lb, h in g.groupby("label_b"):
            rows.append({"k": k, "capture": c, "label_b": lb, "n_test": len(h),
                         "alert_rate_rule_a_model": float((s[h.index] > t).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ciciot2023.yaml")
    ap.add_argument("--max-per-file", type=int, default=50_000, help="flows per tcpdump file (time order kept)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = a.out or os.path.join(cfg["paths"]["results"], cfg["name"], "leakage")
    threads = int(os.environ.get("EEC_THREADS", 16))
    df = load(cfg, a.max_per_file, a.seed)
    print(f"[leakage] {len(df):,} flows, {df['capture'].nunique()} folders, {df['pcap'].nunique()} files", flush=True)
    res = {"capture_from_background": [], "file_from_flows": [], "rule_a_alerts": []}
    for k in KS:
        X = features(df, k, cfg)
        res["capture_from_background"] += capture_from_background(df, X, k, threads, a.seed)
        res["file_from_flows"] += file_from_flows(df, X, k, threads, a.seed)
        res["rule_a_alerts"] += rule_a_alerts(df, X, k, threads, a.seed)
        print(f"[leakage] k = {k} done", flush=True)
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250)
    for name, rows in res.items():
        t = pd.DataFrame(rows)
        write_results(t, os.path.join(out, f"{name}.csv"))
        print(f"\n{name}\n{t.round(4).to_string(index=False)}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
