"""Milestone 7 across seeds: mean +/- std of every baseline metric. Writes results/m7_summary/baselines.csv."""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

METRICS = ["detection", "precision", "f1", "mcc", "fpr", "false_alarms_per_10k_benign", "false_alerts_per_day",
           "episode_detection", "ttd_flow_median_s", "ttd_flow_p90_s", "episode_ttd_median_s", "episode_ttd_max_s",
           "packets_mean", "packets_mean_attack", "exit_stage1_fraction", "cpu_us_per_flow_mean", "throughput_flows_per_s"]


def main(exp="cic2017_main"):
    frames = [read_results(p).assign(seed=int(p.split("seed")[1].split(os.sep)[0]))
              for p in sorted(glob.glob(os.path.join("results", exp, "seed*", "m7", "baselines.csv")))
              + [p[:-9] + ".csv" for p in sorted(glob.glob(os.path.join("results", exp, "seed*", "m7", "baselines.obj1.csv")))]
              if os.path.exists(p) or os.path.exists(p[:-4] + ".obj1.csv")]
    df = pd.concat(frames)
    if "day" not in df:
        df["day"] = "all"
    df = df.drop_duplicates(subset=["seed", "baseline", "variant", "alpha", "day"])
    df["alpha"] = df["alpha"].fillna(-1)          # heuristic cascades have no alpha
    keys = ["baseline", "variant", "alpha", "day"]
    agg = df.groupby(keys)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys)["seed"].nunique()
    agg["timing_status"] = df.groupby(keys)["timing_status"].first() if "timing_status" in df else "provisional_shared"
    # cic2017_main keeps results/m7_summary/; any other experiment gets results/m7_summary_<exp>/
    out = os.path.join("results", "m7_summary" if exp == "cic2017_main" else f"m7_summary_{exp}")
    write_results(agg, os.path.join(out, "baselines.csv"), index=True)
    pd.set_option("display.width", 250)
    v = agg.reset_index()
    print(v[v["alpha"].isin([0.001, -1]) & (v["day"] == "all")][["baseline", "variant", "alpha", "detection_mean", "precision_mean", "f1_mean",
                                          "mcc_mean", "false_alerts_per_day_mean", "ttd_flow_median_s_mean",
                                          "episode_ttd_median_s_mean", "packets_mean_mean", "cpu_us_per_flow_mean_mean",
                                          "n_seeds"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
