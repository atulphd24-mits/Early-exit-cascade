"""
External baselines (Guida et al. RF on first k packets; TRIAGE full-flow) next to the cascade, mean +/- std over
seeds, on the same test flows (src/eval/external_baselines.py; cascade rows from each seed's m7/baselines.csv).

  python scripts/aggregate_external.py [experiment]      (default cic2017_main)

Writes results/external_baselines/summary.csv.
"""

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

KEYS = ["baseline", "variant", "alpha"]
METRICS = ["detection", "far", "far_over_alpha", "false_alerts_per_day", "precision", "f1", "mcc",
           "episode_detection", "episode_ttd_median_s", "episode_ttd_max_s", "ttd_flow_median_s",
           "packets_mean_attack", "escalated", "deferred_to_analyst", "stage1_test_risk"]


def main(exp="cic2017_main"):
    frames = []
    for d in sorted(glob.glob(f"results/{exp}/seed*/external")):
        seed = int(d.split("seed")[-1].split(os.sep)[0])
        frames.append(read_results(os.path.join(d, "external_baselines.csv")).assign(seed=seed))
        m7 = read_results(os.path.join(os.path.dirname(d), "m7", "baselines.csv"))
        m7 = m7[(m7["day"] == "all") & (m7["baseline"] == "cascade")].copy()
        m7["far"] = m7["fpr"]
        m7["far_over_alpha"] = m7["fpr"] / m7["alpha"]
        frames.append(m7.assign(seed=seed))
    df = pd.concat(frames, ignore_index=True)
    df["alpha"] = df["alpha"].fillna(-1)
    have = [m for m in METRICS if m in df]
    agg = df.groupby(KEYS)[have].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(KEYS)["seed"].nunique()
    agg = agg.reset_index()
    agg["alpha"] = agg["alpha"].where(agg["alpha"] >= 0)
    os.makedirs("results/external_baselines", exist_ok=True)
    write_results(agg, "results/external_baselines/summary.csv")
    pd.set_option("display.width", 250)
    pick = agg[agg["alpha"].isin([0.001, 0.01]) | agg["alpha"].isna()]
    print(pick[KEYS + [c for c in ("detection_mean", "far_over_alpha_mean", "far_mean", "false_alerts_per_day_mean",
                                   "episode_detection_mean", "episode_ttd_median_s_mean", "ttd_flow_median_s_mean",
                                   "packets_mean_attack_mean", "n_seeds") if c in pick]].round(4).to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(*sys.argv[1:])
