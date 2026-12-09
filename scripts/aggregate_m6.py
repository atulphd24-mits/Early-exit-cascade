"""
Milestone 6 across seeds: alert reduction (shared), false incidents per day and type accuracy
(obj1), correlation cost (obj2). Writes results/m6_summary/*.csv and two figures.

  python scripts/aggregate_m6.py [experiment]
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402
from src.eval.plots import MARKERS, SERIES, plt, save  # noqa: E402

METRICS = ["detection", "alert_reduction_ratio", "attack_alert_reduction", "false_alert_reduction", "compression",
           "false_alerts_per_day", "false_incidents_per_day", "attack_incidents_per_day",
           "incidents_per_episode_median", "incident_purity", "incident_type_accuracy",
           "incident_class_purity_mean", "correlation_us_per_alert"]
# Paper 4 headline calibration = static CRC (deployable: no labels on dismissed flows); rolling CRC = full label
# feedback (upper bound); weighted CRC and the union bound are secondary series
SERIES_ORDER = [("crc", "src_dst"), ("crc", "src_dst_type"), ("crc_rolling", "src_dst"), ("union", "src_dst")]
OPERATING_POINT = {0.001: "headline (Paper 4)", 0.01: "guarantee check"}
LABEL = {"crc": "CRC static", "crc_rolling": "CRC rolling (full label feedback)", "crc_weighted": "CRC weighted", "union": "union bound", "src_dst_type": "(src, dst, type)", "src_dst": "(src, dst)"}


def main(exp="cic2017_main"):
    # cic2017_main keeps results/m6_summary/; any other experiment gets results/m6_summary_<exp>/
    out = os.path.join("results", "m6_summary" if exp == "cic2017_main" else f"m6_summary_{exp}")
    os.makedirs(out, exist_ok=True)
    grids, types = [], []
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "m6"))):
        seed = int(d.split("seed")[1].split(os.sep)[0])
        grids.append(read_results(os.path.join(d, "grid.csv")).assign(seed=seed))
        types.append(read_results(os.path.join(d, "type_head.csv")).assign(seed=seed))
    g, t = pd.concat(grids), pd.concat(types)
    keys = ["method", "alpha", "key", "window_s"]
    agg = g.groupby(keys)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = g.groupby(keys).size()
    agg["operating_point"] = [OPERATING_POINT.get(a, "sweep") for a in agg.index.get_level_values("alpha")]
    write_results(agg, os.path.join(out, "correlation.csv"), index=True)
    ty = t.groupby(["method", "alpha"])[["type_accuracy", "type_macro_f1"]].agg(["mean", "std"])
    ty.columns = [f"{m}_{s}" for m, s in ty.columns]
    write_results(ty, os.path.join(out, "type_head.csv"), index=True)

    pd.set_option("display.width", 250)
    view = agg.reset_index()
    for a in (0.001, 0.01):
        print(f"alpha = {a}")
        print(view[(view["alpha"] == a) & view["window_s"].isin([0, 60, 3600])][
            ["method", "key", "window_s", "detection_mean", "alert_reduction_ratio_mean", "false_alerts_per_day_mean",
             "false_incidents_per_day_mean", "incident_purity_mean", "incident_type_accuracy_mean",
             "incidents_per_episode_median_mean"]].round(4).to_string(index=False))
    print(ty.round(4).to_string())
    _figures(view, os.path.join(out, "figures"))


def _figures(v, out_dir, alpha=0.001):
    v = v[v["alpha"] == alpha]
    wins = sorted(v["window_s"].unique())
    for metric, name, ylabel in (("alert_reduction_ratio", "m6_alert_reduction", "Alert reduction ratio"),
                                 ("false_incidents_per_day", "m6_false_incidents", "False incidents per day")):
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for i, (m, k) in enumerate(SERIES_ORDER):
            r = v[(v["method"] == m) & (v["key"] == k)].set_index("window_s").reindex(wins)
            ax.errorbar(range(len(wins)), r[f"{metric}_mean"], yerr=r[f"{metric}_std"], color=SERIES[i],
                        marker=MARKERS[i], markersize=4, lw=1.4, capsize=2, label=f"{LABEL[m]}, key {LABEL[k]}")
        ax.set_xticks(range(len(wins)))
        ax.set_xticklabels(["none" if w == 0 else f"{w:g} s" for w in wins])
        ax.set_xlabel("Correlation window")
        ax.set_ylabel(ylabel)
        ax.set_title(f"alpha = {alpha:.1%} (headline)", loc="left")
        ax.legend(fontsize=6.5, loc="best")
        save(fig, out_dir, name)


if __name__ == "__main__":
    main(*sys.argv[1:])
