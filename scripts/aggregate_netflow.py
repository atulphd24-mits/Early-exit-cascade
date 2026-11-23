"""
Mean +/- std over seeds for the NetFlow stress test.

  python scripts/aggregate_netflow.py [experiment ...]   (default: every results/nf_*)
Reads results/<exp>/seed*/netflow/stress{,_summary}.csv; writes results/netflow_summary/stress.csv (FAR and
FAR / alpha, mean and worst test period, with the attack share of the worst period) and periods.csv (attack
share and benign count of every test period, so periods without benign flows are visible).
"""

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

KEYS = ["experiment", "method", "setting", "alpha"]
METRICS = ["far_mean", "far_worst_period", "far_mean_over_alpha", "far_worst_over_alpha", "detection_mean",
           "attack_share_worst_period", "n_periods_no_benign"]


def aci_role(row):
    """Paper role of each ACI variant: corrected denominator + skip guard, no bound, is the main method; the
    alpha_t bound is reported as an ablation (it fails on ToN-IoT original: alpha_t cannot fall below a/4)."""
    if row["method"] != "ACI":
        return "reference"
    s = row["setting"]
    bound, skip = "alpha_t in" in s, "skip if" in s
    if "corrected" in s and skip and not bound:
        return "main"
    if bound:
        return "ablation: bound" + (" + skip" if skip else "")
    if "benign denominator" in s:
        return "oracle (benign labels)"
    return "ablation: no skip" if "corrected" in s else "ablation: total denominator"


def main():
    exps = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob("results/nf_*"))
    frames, periods = [], []
    for exp in exps:
        for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "netflow"))):
            seed = int(d.split("seed")[-1].split(os.sep)[0])
            frames.append(read_results(os.path.join(d, "stress_summary.csv")).assign(experiment=exp, seed=seed))
            st = read_results(os.path.join(d, "stress.csv"))
            st = st[(st["method"] == "static conformal") & (st["period"] != "all")]
            periods.append(st.drop_duplicates("period")[["period", "attack_share", "n_flows"] +
                                                        [c for c in ("n_benign",) if c in st]]
                           .assign(experiment=exp, seed=seed))
    df = pd.concat(frames)
    df["far_mean_over_alpha"] = df["far_mean"] / df["alpha"]
    df["far_worst_over_alpha"] = df["far_worst_period"] / df["alpha"]
    df["alpha"] = df["alpha"].fillna(-1)
    agg = df.groupby(KEYS)[[m for m in METRICS if m in df]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(KEYS)["seed"].nunique()
    agg = agg.reset_index()
    agg["alpha"] = agg["alpha"].where(agg["alpha"] >= 0)
    agg.insert(3, "role", agg.apply(aci_role, axis=1))
    write_results(agg, "results/netflow_summary/stress.csv")
    per = pd.concat(periods).groupby(["experiment", "period"])[["attack_share", "n_flows"] +
                                                              (["n_benign"] if "n_benign" in periods[0] else [])].mean()
    write_results(per.reset_index(), "results/netflow_summary/periods.csv")
    pd.set_option("display.width", 250, "display.max_rows", 500)
    pick = agg[(agg["alpha"].isin([0.001, 0.01])) & (agg["method"] != "heuristic threshold")]
    cols = ["experiment", "method", "setting", "alpha", "n_seeds", "far_mean_over_alpha_mean",
            "far_worst_over_alpha_mean", "attack_share_worst_period_mean", "detection_mean_mean"]
    print(pick[[c for c in cols if c in pick]].round(3).to_string(index=False))
    print(per["attack_share"].unstack("period").round(3).to_string())


if __name__ == "__main__":
    main()
