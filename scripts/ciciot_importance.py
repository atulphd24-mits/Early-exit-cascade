"""
CIC-IoT-2023: feature importance of the Stage 1 model at k = 1 (saved models, no retraining), 5 seeds.

  python scripts/ciciot_importance.py

- gain: LightGBM total gain per feature, as a share of the model's total gain, mean over seeds;
- SHAP: mean |SHAP value| (LightGBM pred_contrib, log-odds) on the test split at k = 1: overall on a uniform
  sample of 20,000 test flows, and per class on up to 20,000 test attack flows of each of the 5 largest classes
  (by rule (b) attack flows before any cap: DDoS-RSTFINFlood, DDoS-SYN_Flood, DDoS-TCP_Flood, DDoS-PSHACK_Flood,
  DoS-SYN_Flood); same samples for every seed (seed 0), mean over seeds.
Header fields: the feature set (host_agnostic_notiming_k2) has no initial TCP window, TCP options / header length,
IP flags / ID or TTL feature, so these cannot rank; the header-derived features it has are `proto` (IP protocol)
and the TCP flag counts / positions (*syn*, *ack*, *fin*, *rst*, *psh*, *urg*, *ece*, *cwr*, pos_flags_*), which are
flagged as "TCP flags" / "IP protocol" in the output.
Writes results/ciciot2023/importance/{gain,shap,top10}.csv.
"""

import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import data_dir, load_config  # noqa: E402
from src.data.ambiguous import drop_ambiguous  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402
from src.models.stage1_lgbm import PrefixData, Stage1  # noqa: E402

SEEDS = (42, 1, 2, 3, 4)
K = 1
N = 20_000
CLASSES = ["DDoS-RSTFINFlood", "DDoS-SYN_Flood", "DDoS-TCP_Flood", "DDoS-PSHACK_Flood", "DoS-SYN_Flood"]


def header_kind(f):
    if f == "proto":
        return "IP protocol (header)"
    if re.search(r"(^|_)(syn|ack|fin|rst|psh|urg|ece|cwr)(_|$)", f) or f.startswith("pos_flags_"):
        return "TCP flags (header)"
    if re.search(r"win|ttl|ipid|ip_id|hdr|opt", f):
        return "header field"
    return ""


def main():
    cfg = load_config("configs/ciciot2023.yaml")
    fc, k_max = cfg["features"], cfg["flows"]["k_max"]
    path = os.path.join(data_dir(cfg), "flows_labelled.parquet")
    names = pq.read_schema(path).names
    pk = [f"{n}_{i}" for n in ("t", "size", "pay", "dir", "flags", "hdr", "win") for i in range(1, k_max + 1)]
    cols = ["first_ts_us", "last_ts_us", "n_pkts", "proto", "src_ip", "dst_ip", "dst_port", "y", "family", "split",
            "capture", "ambiguous", "end_reason"] + [c for c in pk if c in names]
    df = drop_ambiguous(pd.read_parquet(path, columns=cols, filters=[("split", "==", "test")]), cfg).reset_index(drop=True)
    df["capture"] = df["capture"].astype(str)
    rng = np.random.default_rng(0)
    samples = {"overall (uniform test sample)": np.sort(rng.choice(len(df), min(N, len(df)), replace=False))}
    for c in CLASSES:
        idx = np.flatnonzero((df["capture"] == c).to_numpy() & (df["y"] == 1).to_numpy())
        samples[c] = np.sort(rng.choice(idx, min(N, len(idx)), replace=False))
    pdat = PrefixData(df, k_max, fc["use_dst_port"], fc.get("drop", []), fc.get("set", "all"))
    gain, shap = [], []
    for seed in SEEDS:
        s1 = Stage1.load(os.path.join(cfg["paths"]["results"], cfg["name"], f"seed{seed}", "stage1", "models", "per_k"))
        b = s1.booster(K)
        feat = b.feature_name()
        g = b.feature_importance("gain")
        gain.append(pd.Series(g / g.sum(), index=feat, name=seed))
        for name, rows in samples.items():
            X, idx = pdat.at(K, rows)
            X = X.reindex(columns=feat)
            contrib = b.predict(X, pred_contrib=True)[:, :-1]          # last column = expected value
            shap.append(pd.DataFrame({"sample": name, "seed": seed, "feature": feat,
                                      "mean_abs_shap": np.abs(contrib).mean(0), "n": len(idx)}))
        print(f"[importance] seed {seed} done", flush=True)
    G = pd.concat(gain, axis=1)
    gain_t = pd.DataFrame({"feature": G.index, "gain_share_mean": G.mean(1).to_numpy(), "gain_share_std": G.std(1).to_numpy()})
    gain_t["header"] = gain_t["feature"].map(header_kind)
    gain_t = gain_t.sort_values("gain_share_mean", ascending=False).reset_index(drop=True)
    S = pd.concat(shap).groupby(["sample", "feature"]).agg(mean_abs_shap=("mean_abs_shap", "mean"),
                                                           seed_std=("mean_abs_shap", "std"), n=("n", "first")).reset_index()
    S["header"] = S["feature"].map(header_kind)
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "importance")
    write_results(gain_t, os.path.join(out, "gain.csv"))
    write_results(S, os.path.join(out, "shap.csv"))
    top = [gain_t.head(10).assign(ranking="gain share (overall)", rank=range(1, 11))
           .rename(columns={"gain_share_mean": "value"})[["ranking", "rank", "feature", "value", "header"]]]
    for name in samples:
        t = S[S["sample"] == name].sort_values("mean_abs_shap", ascending=False).head(10)
        top.append(t.assign(ranking=f"mean |SHAP|: {name}", rank=range(1, len(t) + 1))
                   .rename(columns={"mean_abs_shap": "value"})[["ranking", "rank", "feature", "value", "header"]])
    top = pd.concat(top, ignore_index=True)
    write_results(top, os.path.join(out, "top10.csv"))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(top.round(4).to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
