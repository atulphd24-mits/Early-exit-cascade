"""Paper 4 timing ablation: main vs timing-removed variants, mean +/- std over seeds.
Reads each variant's M7 baselines and M5 per-family tables; writes results/timing_ablation/.
Latency columns are left out on purpose: these runs share the server, so only traffic-time
response metrics (time-to-detect, packets) and detection are compared."""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

VARIANTS = ["cic2017_main", "cic2017_q1ms", "cic2017_q10ms", "cic2017_q100ms", "cic2017_notiming",
            # duplicate frames removed: its own flow table, so compare these three with each other
            "cic2017_dedup", "cic2017_dedup_q100ms", "cic2017_dedup_notiming"]
METRICS = ["detection", "episode_detection", "false_alerts_per_day", "f1", "ttd_flow_median_s", "ttd_flow_p90_s",
           "episode_ttd_median_s", "episode_ttd_max_s", "packets_mean", "packets_mean_attack", "exit_stage1_fraction"]


def seeds(exp, sub):
    return sorted(int(p.split("seed")[-1]) for p in glob.glob(f"results/{exp}/seed*")
                  if glob.glob(f"results/{exp}/seed{p.split('seed')[-1]}/{sub}"))


def main():
    frames = []
    for exp in VARIANTS:
        for s in seeds(exp, "m7/baselines*"):
            frames.append(read_results(f"results/{exp}/seed{s}/m7/baselines.csv").assign(experiment=exp, seed=s))
    df = pd.concat(frames)
    df = df[df["day"] == "all"].copy()
    df["alpha"] = df["alpha"].fillna(-1)
    keys = ["experiment", "baseline", "variant", "alpha"]
    agg = df.groupby(keys)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys)["seed"].nunique()
    write_results(agg, "results/timing_ablation/baselines.csv", index=True)

    v = agg.reset_index()
    pick = v[(v["alpha"].isin([0.001, 0.01])) & v["baseline"].isin(["cascade", "full_flow_lgbm"])
             & v["variant"].isin(["union", "crc_rolling", "-"])]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(pick[["experiment", "baseline", "variant", "alpha", "n_seeds", "detection_mean", "episode_detection_mean",
                "false_alerts_per_day_mean", "ttd_flow_median_s_mean", "ttd_flow_p90_s_mean",
                "episode_ttd_median_s_mean", "packets_mean_attack_mean", "exit_stage1_fraction_mean"]]
          .round(6).to_string(index=False))


if __name__ == "__main__":
    main()
