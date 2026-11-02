"""Side-by-side Stage 1 exit metrics for several experiments (e.g. main vs all-features).

  python scripts/compare_stage1.py cic2017_main cic2017_allfeat
Writes results/stage1_comparison.csv and prints a compact table.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

KS = [1, 2, 3, 5, 10, 20]
COLS = ["roc_auc", "pr_auc", "static_far", "rolling_far", "static_miss", "rolling_miss",
        "static_alert_attack", "static_dismiss_benign", "alpha_k", "lat_mean_us", "lat_p99_us"]


def main(names):
    rows = []
    for name in names:
        for mode in ("per_k", "single"):
            path = os.path.join("results", name, "stage1", f"exits_{mode}.csv")
            if os.path.exists(path) or os.path.exists(path[:-4] + ".obj1.csv"):
                r = read_results(path)
                r.insert(0, "mode", mode)
                r.insert(0, "experiment", name)
                rows.append(r)
    df = pd.concat(rows, ignore_index=True)
    write_results(df, os.path.join("results", "stage1_comparison.csv"))
    view = df[df["k"].isin(KS)].copy()
    view["far/alpha_static"] = view["static_far"] / view["alpha_k"]
    view["far/alpha_rolling"] = view["rolling_far"] / view["alpha_k"]
    pd.set_option("display.width", 250)
    print(view[["experiment", "mode", "k", "roc_auc", "pr_auc", "far/alpha_static", "far/alpha_rolling",
                "static_miss", "rolling_miss", "static_alert_attack", "static_dismiss_benign",
                "lat_mean_us", "lat_p99_us"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["cic2017_main", "cic2017_allfeat"])
