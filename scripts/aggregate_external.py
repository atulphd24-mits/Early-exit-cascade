"""
External baselines (Guida et al. RF on first k packets; TRIAGE full-flow) next to the cascade, mean +/- std over
seeds, on the same test flows (src/eval/external_baselines.py; cascade rows from each seed's m7/baselines.csv).

  python scripts/aggregate_external.py [experiment ...]   (default: cic2017_dedup_notiming_k2 cic2017_main)

The main model is cic2017_dedup_notiming_k2 (no timing at k <= 2); its Guida RF uses the same features. TRIAGE is
full-flow (k <= 2 timing does not apply) and runs on cic2017_main. Writes results/external_baselines/summary.csv
(split = test / val) and rtt_matched.csv (Guida k = 3 next to the cascade's RTT-matched rows, results/rtt_check).
"""

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.external_baselines import select_k  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402

KEYS = ["experiment", "split", "baseline", "variant", "alpha"]
METRICS = ["detection", "far", "far_over_alpha", "false_alerts_per_day", "precision", "f1", "mcc",
           "episode_detection", "episode_ttd_median_s", "episode_ttd_max_s", "ttd_flow_median_s",
           "packets_mean_attack", "packets_median_attack", "decided_k_le_2_attack", "decided_k_le_3_attack",
           "far_over_alpha_ci_lo", "far_over_alpha_ci_hi", "detection_ci_lo", "detection_ci_hi",
           "escalated", "deferred_to_analyst", "stage1_test_risk"]


def load(exp):
    frames = []
    for d in sorted(glob.glob(f"results/{exp}/seed*/external")):
        seed = int(d.split("seed")[-1].split(os.sep)[0])
        x = read_results(os.path.join(d, "external_baselines.csv"))
        if "split" not in x:
            x["split"] = "test"
        if "k" in x and (x["baseline"] == "guida_rf").any():   # recompute the k choice from the per-k rows
            x = x[~x["variant"].str.startswith(("k chosen", "oracle"))]
            x = pd.concat([x, select_k(x)], ignore_index=True)
        frames.append(x.assign(seed=seed, experiment=exp))
        m7p = os.path.join(os.path.dirname(d), "m7", "baselines.csv")
        if glob.glob(m7p.replace(".csv", "*.csv")):
            m7 = read_results(m7p)
            m7 = m7[(m7["day"] == "all") & (m7["baseline"] == "cascade")].copy()
            m7["far"], m7["far_over_alpha"] = m7["fpr"], m7["fpr"] / m7["alpha"]
            frames.append(m7.assign(seed=seed, experiment=exp, split="test"))
    return frames


def main(*exps):
    exps = exps or ("cic2017_dedup_notiming_k2", "cic2017_main")
    df = pd.concat([f for e in exps for f in load(e)], ignore_index=True)
    df["alpha"] = df["alpha"].fillna(-1)
    have = [m for m in METRICS if m in df]
    g = df.groupby(KEYS)
    agg = g[have].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = g["seed"].nunique()
    if "chosen_k" in df:
        agg["chosen_k_per_seed"] = g.apply(lambda x: " ".join(f"s{s}:{int(k)}" for s, k in zip(x["seed"], x["chosen_k"])
                                                              if pd.notna(k)))
    agg = agg.reset_index()
    agg["alpha"] = agg["alpha"].where(agg["alpha"] >= 0)
    os.makedirs("results/external_baselines", exist_ok=True)
    write_results(agg[~agg["split"].str.contains("RTT")], "results/external_baselines/summary.csv")
    rtt = agg[agg["split"].str.contains("RTT")]
    casc = [p for p in glob.glob("results/rtt_check/matched_eval*.csv") if ".obj" in p or p.endswith("matched_eval.csv")]
    if len(rtt) and casc:
        c = read_results("results/rtt_check/matched_eval.csv")
        c = c[c["experiment"].isin(exps) & c["variant"].str.contains("RTT-matched") & c["method"].isin(["crc", "crc_rolling"])]
        c = c.assign(baseline="cascade (" + c["method"] + ")", variant="-", split=c["variant"])
        rtt = pd.concat([rtt, c[[x for x in c.columns if x in rtt.columns]]], ignore_index=True)
    write_results(rtt, "results/external_baselines/rtt_matched.csv")
    pd.set_option("display.width", 260, "display.max_rows", 200)
    cols = ["experiment", "baseline", "variant", "alpha", "detection_mean", "far_over_alpha_mean",
            "episode_detection_mean", "episode_ttd_median_s_mean", "packets_mean_attack_mean", "n_seeds"]
    t = agg[(agg["split"] == "test") & (agg["alpha"].isin([0.001, 0.01]) | agg["alpha"].isna())]
    print(t[[c for c in cols + ["chosen_k_per_seed"] if c in t]].round(4).to_string(index=False))
    if len(rtt):
        print("\nRTT-matched (recalibrated on matched benign):")
        print(rtt[[c for c in ["experiment", "baseline", "variant", "alpha", "detection_mean", "far_over_alpha_mean",
                               "far_over_alpha_ci_lo_mean", "far_over_alpha_ci_hi_mean", "decided_k_le_3_attack_mean",
                               "episode_detection_mean"] if c in rtt]].round(4).to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(*sys.argv[1:])
