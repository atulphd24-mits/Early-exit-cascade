"""
Milestone 6: alert deduplication and correlation on the cascade's alerts.

For each method / alpha (src/eval/m5_eval.py decision rule), every alerted test flow gets a
predicted attack type (src/models/type_head.py, at the packet where it alerted) and a decision
time; alerts are then correlated per key within a sliding window (src/correlation/dedup.py).

Keys: "src_dst" (primary, Milestone 6 review: source IP, destination IP; each incident is labelled
with the majority predicted type of its alerts) and the ablation "src_dst_type" (predicted type in
the key, as in the original spec). Window 0 = no correlation (every alert is an incident; Milestone 7 baseline).
Reported: alert reduction ratio and compression (shared), false incidents per day and type
accuracy (obj1), correlation cost per alert (obj2), incidents per attack episode.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.correlation.dedup import StreamingCorrelator, correlate, incident_stats
from src.data.splits import _episodes
from src.eval.m5_eval import build_context, decide, lambdas
from src.eval.objectives import write_results
from src.eval.timing_env import provisional_columns
from src.models.stage1_lgbm import PrefixData
from src.models.type_head import TypeHead


def _prefix(cfg, df):
    fc = cfg["features"]
    return PrefixData(df, cfg["flows"]["k_max"], fc["use_dst_port"], fc.get("drop", []), fc.get("set", "all"))


def predict_types(head, pdat, rows, k):
    """Predicted family of each alerted flow from its prefix at the alerting packet k."""
    out = np.empty(len(rows), dtype=object)
    for kk in np.unique(k):
        sel = k == kk
        X, idx = pdat.at(int(kk), rows[sel])
        out[sel] = head.predict(X)
    return out


def episode_ids(test, gap_s=600):
    ep = np.full(len(test["y"]), -1)
    for i, (_, rows) in enumerate(_episodes(test["first"], test["family"], test["y"], int(gap_s * 1e6))):
        ep[rows] = i
    return ep


def run_m6(cfg, log=print):
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    out = os.path.join(res, "m6")
    os.makedirs(out, exist_ok=True)
    m6 = cfg["m6"]
    ctx = build_context(cfg, log)
    split, test = ctx["split"], ctx["test"]
    tdf = split["test"]

    hdir = os.path.join(out, "type_head")
    if os.path.exists(os.path.join(hdir, "type_head.txt")):
        head = TypeHead.load(hdir)
    else:
        tp = cfg["m6"]["type_head"]
        head = TypeHead(cfg["stage1"]["params"], cfg["flows"]["k_max"], tp["cap_per_k"], tp["min_per_family"],
                        tp["early_stopping"], cfg["seed"]).fit(_prefix(cfg, split["train"]), _prefix(cfg, split["val"]), log)
        head.save(hdir)
    pdat = _prefix(cfg, tdf)
    ep = episode_ids(test)
    n_days = len(np.unique(pd.to_datetime(test["first"] - 4 * 3600 * 10**6, unit="us").date))
    src, dst = tdf["src_ip"].astype(str).to_numpy(), tdf["dst_ip"].astype(str).to_numpy()

    rows, type_rows = [], []
    for alpha in m6["alphas"]:
        lam_by, _ = lambdas(ctx, alpha)
        for method in m6["methods"]:
            alert, stage, exit_k, t_dec = decide(ctx, method, lam_by[method])
            a = np.flatnonzero(alert)
            k_alert = np.where(stage[a] == 1, exit_k[a], test["n_reach"][a])
            t0 = time.perf_counter()
            types = predict_types(head, pdat, a, k_alert)
            type_batch_s = time.perf_counter() - t0
            att = test["y"][a] == 1
            true = test["family"][a]
            type_rows.append({"method": method, "alpha": alpha, "n_attack_alerts": int(att.sum()),
                              "type_accuracy": float((types[att] == true[att]).mean()),
                              "type_macro_f1": float(f1_score(true[att], types[att], average="macro")),
                              "type_us_per_alert_batch": 1e6 * type_batch_s / max(len(a), 1)})
            keys = {"src_dst": pd.Series(src[a]) + "|" + dst[a],
                    "src_dst_type": pd.Series(src[a]) + "|" + dst[a] + "|" + types.astype(str)}
            detection = alert[test["y"] == 1].mean()
            for key_name, key in keys.items():
                key = key.to_numpy()
                for w_s in m6["windows_s"]:
                    inc = correlate(t_dec[a], key, int(w_s * 1e6))
                    st = incident_stats(inc, att, ep[a], true_type=true, pred_type=types)
                    ta = t_dec[a]
                    order = np.argsort(ta, kind="stable")
                    stream_t, stream_k = ta[order].tolist(), key[order].tolist()
                    sc = StreamingCorrelator(int(w_s * 1e6))
                    t1 = time.perf_counter_ns()
                    for tj, kj in zip(stream_t, stream_k):   # one alert at a time, in time order
                        sc.add(tj, kj)
                    corr_us = (time.perf_counter_ns() - t1) / 1e3 / max(len(a), 1)
                    rows.append({"method": method, "alpha": alpha, "key": key_name, "window_s": w_s,
                                 "detection": detection, **st,
                                 "false_alerts_per_day": int((~att).sum()) / n_days,
                                 "false_incidents_per_day": st["n_false_incidents"] / n_days,
                                 "attack_incidents_per_day": st["n_attack_incidents"] / n_days,
                                 "correlation_us_per_alert": corr_us})
            log(f"[m6] {method} alpha={alpha}: {len(a):,} alerts, type acc {type_rows[-1]['type_accuracy']:.3f}; "
                + ", ".join(f"W={r['window_s']}s ARR={r['alert_reduction_ratio']:.4f}" for r in rows
                            if r["method"] == method and r["alpha"] == alpha and r["key"] == "src_dst"))
    grid = pd.DataFrame(rows).assign(**provisional_columns())
    write_results(grid, os.path.join(out, "grid.csv"))
    write_results(pd.DataFrame(type_rows), os.path.join(out, "type_head.csv"))
    pd.set_option("display.width", 250)
    log(grid[["method", "alpha", "key", "window_s", "detection", "n_alerts", "n_incidents", "alert_reduction_ratio",
              "false_incidents_per_day", "incident_purity", "incident_type_accuracy", "incidents_per_episode_median"]]
        .round(4).to_string(index=False))
    log(pd.DataFrame(type_rows).round(4).to_string(index=False))
    return grid
