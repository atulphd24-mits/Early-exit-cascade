"""
Mean +/- std over seeds for the NetFlow stress test.

  python scripts/aggregate_netflow.py [experiment ...]   (default: every results/nf_*)
Reads results/<exp>/seed*/netflow/stress_summary.csv; writes results/netflow_summary/stress.csv.
"""

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

KEYS = ["experiment", "method", "setting", "alpha"]
METRICS = ["far_mean", "far_worst_period", "detection_mean"]


def main():
    exps = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob("results/nf_*"))
    frames = []
    for exp in exps:
        for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "netflow"))):
            seed = int(d.split("seed")[-1].split(os.sep)[0])
            frames.append(read_results(os.path.join(d, "stress_summary.csv")).assign(experiment=exp, seed=seed))
    df = pd.concat(frames)
    df["alpha"] = df["alpha"].fillna(-1)
    agg = df.groupby(KEYS)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(KEYS)["seed"].nunique()
    agg = agg.reset_index()
    agg["alpha"] = agg["alpha"].where(agg["alpha"] >= 0)
    write_results(agg, "results/netflow_summary/stress.csv")
    pd.set_option("display.width", 230, "display.max_rows", 500)
    pick = agg[(agg["alpha"].isin([0.001, 0.01])) & (agg["method"] != "heuristic threshold")]
    print(pick.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
