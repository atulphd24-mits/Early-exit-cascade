"""
Before/after comparison of the post-close grace period (option B):
  grace 0 (original, fragments kept) vs grace 1 / 5 (main) / 30 s (residual fragments excluded).

For each run: flow counts, residual fragments, label match, Stage 1 escalation rate, per-exit
FAR against alpha_k, Stage 2 FAR against alpha_S2, and an OFFLINE CASCADE PREVIEW: every test
flow exits at its first decisive Stage 1 exit, otherwise Stage 2 decides (static thresholds,
no tie handling). The streaming replay with timing is Milestone 5.

  python scripts/compare_grace.py
Writes results/grace_comparison/{summary,per_family}.csv and prints both.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cascade.offline import calibrate_exits, decision_matrix  # noqa: E402
from src.cascade.policy import STAGE2, early_exit, final_decision  # noqa: E402
from src.config import load_config  # noqa: E402
from src.conformal.split import ALERT, ClassConditionalConformal  # noqa: E402
from src.eval.stage2_eval import load_all  # noqa: E402
from src.models.stage1_lgbm import PrefixData, Stage1  # noqa: E402
from src.models.stage2_hybrid import Stage2, stage2_features  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402

RUNS = [("grace0", "cic2017_grace0"), ("grace1", "cic2017_grace1"), ("grace5 (main)", "cic2017_main"),
        ("grace30", "cic2017_grace30")]


def one(label, name):
    cfg = load_config(f"configs/{name}.yaml")
    res = os.path.join(cfg["paths"]["results"], name)
    k_max, fset = cfg["flows"]["k_max"], cfg["features"].get("set", "all")
    split = load_all(cfg)
    s1 = Stage1.load(os.path.join(res, "stage1", "models", "per_k"))
    s2 = Stage2.load(os.path.join(res, "stage2", "model"))
    pdat = {s: PrefixData(split[s], k_max, False, [], fset) for s in ("calib", "test")}
    exits, a_s2 = calibrate_exits(s1, pdat["calib"], cfg)
    dec, _ = decision_matrix(s1, pdat["test"], exits, k_max)
    r = early_exit(dec, split["test"]["n_pkts"].to_numpy(), k_max)
    fused = {s: s2.score(stage2_features(split[s], fset)) for s in ("calib", "test")}
    yc, yt = split["calib"]["y"].to_numpy(), split["test"]["y"].to_numpy()
    t2 = ClassConditionalConformal().fit(fused["calib"], yc, a_s2, 0.0).t_alert
    final = final_decision(r, fused["test"] > t2) == ALERT
    esc = r["stage"] == STAGE2

    exits_csv = read_results(os.path.join(res, "stage1", "exits_per_k.csv"))
    ratio = exits_csv["static_far"] / exits_csv["alpha_k"]
    m2 = read_results(os.path.join(res, "stage2", "metrics.csv"))
    s2all = m2[(m2["subset"] == "all_test") & (m2["score"] == "fused")].iloc[0]
    join = json.load(open(os.path.join(res, "sanity", "label_join.json")))
    frag_path = os.path.join(res, "sanity", "fragments_by_family_split.csv")
    frag = int(read_results(frag_path, index_col="family").loc["total", "total"]) if os.path.exists(frag_path) else np.nan

    summary = {
        "run": label, "grace_s": cfg["flows"]["post_close_grace_s"],
        "flows_parsed": join["n_flows"], "labelled_rate": join["match_rate"],
        "residual_fragments": frag, "fragments_excluded": cfg["fragments"]["drop"],
        "test_flows": len(yt), "test_attack_frac": yt.mean(),
        "escalation_rate": esc.mean(), "escalated_attack_frac": yt[esc].mean() if esc.any() else np.nan,
        "s1_exit_far_over_alpha_mean": ratio.mean(), "s1_exit_far_over_alpha_max": ratio.max(),
        "s2_alone_far": s2all["far"], "s2_alone_far_over_alpha": s2all["far"] / s2all["alpha"],
        "s2_alone_dr": s2all["detection_rate"],
        "cascade_far": final[yt == 0].mean(), "cascade_far_over_alpha": final[yt == 0].mean() / cfg["conformal"]["alpha"],
        "cascade_dr": final[yt == 1].mean(),
        "cascade_mean_packets_stage1": r["exit_k"][~esc].mean(),
    }
    fam = split["test"]["family"].to_numpy()
    pf = pd.DataFrame({"family": fam, "alert": final, "esc": esc}).groupby("family").agg(
        n=("alert", "size"), detection=("alert", "mean"), escalated=("esc", "mean"))
    pf.columns = pd.MultiIndex.from_product([[label], pf.columns])
    return summary, pf


def main():
    out = os.path.join("results", "grace_comparison")
    os.makedirs(out, exist_ok=True)
    rows, fams = [], []
    for label, name in RUNS:
        s, pf = one(label, name)
        rows.append(s)
        fams.append(pf)
        print(f"done {label}", flush=True)
    summary = pd.DataFrame(rows).set_index("run")
    per_family = pd.concat(fams, axis=1)
    per_family.columns = [f"{run}|{m}" for run, m in per_family.columns]   # flat "run|metric" columns
    write_results(summary, os.path.join(out, "summary.csv"), index=True)
    write_results(per_family, os.path.join(out, "per_family.csv"), index=True, index_label="family")
    pd.set_option("display.width", 250)
    print(summary.T.to_string(float_format=lambda v: f"{v:.4g}"))
    print(per_family[[c for c in per_family.columns if c.endswith(("|detection", "|n"))]].round(3).to_string())


if __name__ == "__main__":
    main()
