"""
Detection at matched OBSERVED false alarms: cascade vs the Guida et al. RF (k = 3 and the k chosen on validation),
from saved outputs only (no training, no rescoring).

  python scripts/matched_observed_far.py [experiment]      (default cic2017_dedup_notiming_k2)

For every point of the cascade's alpha grid (m5/far_curve.csv, method crc_rolling and crc_weighted) the Guida
model's threshold is set on the TEST benign scores so that its observed test FAR equals the cascade's exactly (ties
at the threshold split in expectation), and its test detection is read off. This removes any advantage either side
gets from its calibration landing above or below alpha. The validation-chosen k is the one chosen at the nearest
alpha of the m7 grid (both rules of src/eval/external_baselines.select_k). Writes
results/external_baselines/matched_observed_far.csv.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402
from src.eval.external_baselines import select_k  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402
from src.eval.stage2_eval import load_all  # noqa: E402

SEEDS = (42, 1, 2, 3, 4)
METHODS = ("crc_rolling", "crc_weighted")
HEADLINE = (0.001, 0.01)


def detection_at_far(score, y, far):
    """Expected detection when the threshold gives exactly `far` on the benign scores (ties split evenly)."""
    ben, att = np.sort(score[y == 0])[::-1], score[y == 1]
    m = far * len(ben)
    if m <= 0:
        return float((att > ben[0]).mean())
    if m >= len(ben):
        return 1.0
    t = ben[int(np.ceil(m)) - 1]
    above, at = (ben > t).sum(), (ben == t).sum()
    p = (m - above) / at                      # share of tied benign flows that alert
    return float((att > t).mean() + p * (att == t).mean())


def main(exp="cic2017_dedup_notiming_k2"):
    cfg = load_config(f"configs/{exp}.yaml")
    cfg["seed"], cfg["name"] = 42, f"{exp}/seed42"
    y = load_all(cfg)["test"]["y"].to_numpy()
    m7_alphas = np.array(cfg["m7"]["alphas"], float)
    rows = []
    for seed in SEEDS:
        base = f"results/{exp}/seed{seed}"
        curve = read_results(f"{base}/m5/far_curve.csv")
        ext = read_results(f"{base}/external/external_baselines.csv")
        ext = ext[~ext["variant"].str.startswith(("k chosen", "oracle"))]
        chosen = select_k(ext)
        scores = {}

        def score(k):
            if k not in scores:
                z = np.load(f"{base}/external/guida_scores_k{k}.npz")["test"]
                assert len(z) == len(y), "Guida scores must cover the test split"
                scores[k] = z
            return scores[k]

        for _, c in curve[curve["method"].isin(METHODS)].iterrows():
            a_near = float(m7_alphas[np.argmin(np.abs(np.log(m7_alphas / c["alpha"])))])
            ks = {"Guida k=3": 3}
            for rule in ("k chosen on validation: max detection",
                         "k chosen on validation: smallest k within 0.5 pt of best"):
                sel = chosen[(chosen["variant"] == rule) & np.isclose(chosen["alpha"], a_near)]
                if len(sel):
                    ks[f"Guida, {rule}"] = int(sel["chosen_k"].iloc[0])
            r = {"seed": seed, "method": c["method"], "alpha": c["alpha"], "cascade_far": c["far"],
                 "cascade_false_alerts_per_day": c["false_alerts_per_day"], "cascade_detection": c["detection"]}
            for name, k in ks.items():
                r[f"{name}: detection"] = detection_at_far(score(k), y, c["far"])
                r[f"{name}: k"] = k
            rows.append(r)
        print(f"[matched] {exp} s{seed} done", flush=True)
    df = pd.DataFrame(rows)
    write_results(df, "results/external_baselines/matched_observed_far.csv")
    det = [c for c in df.columns if c.endswith("detection")]
    head = df[df["alpha"].apply(lambda a: any(np.isclose(a, h) for h in HEADLINE))]
    pd.set_option("display.width", 250)
    print("\nAt the cascade's observed FAR for alpha = 0.1% and 1% (mean over seeds):")
    print(head.groupby(["method", "alpha"])[["cascade_far"] + det].mean().round(4).T.to_string())
    print("\nWhole grid, mean over seeds and alphas, crc_rolling:")
    print(df[df["method"] == "crc_rolling"].groupby("alpha")[["cascade_far"] + det].mean().round(4).to_string())


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(*sys.argv[1:])
