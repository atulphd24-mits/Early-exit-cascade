"""
Offline cascade evaluation (no timing; the streaming replay is Milestone 5).

Every test flow exits at its first decisive Stage 1 exit (alert / dismiss); flows still waiting
at k_max or at their last packet go to Stage 2, which alerts above its conformal threshold.
Thresholds: per-exit and Stage 2 class-conditional conformal, union-bound allocation, tie mode
from the config (conformal.ties). Reports end-to-end FAR / detection, escalation, per-family
detection, and per-family detection "by packet k" (alerted at an exit <= k).
"""

import numpy as np
import pandas as pd

from src.cascade.offline import calibrate_exits, decision_matrix
from src.cascade.policy import STAGE2, early_exit, final_decision
from src.conformal.split import ALERT, conformal_from_config
from src.models.stage1_lgbm import PrefixData
from src.models.stage2_hybrid import stage2_features


def evaluate_cascade(s1, s2, split, cfg):
    k_max, fc = cfg["flows"]["k_max"], cfg["features"]
    fset = fc.get("set", "all")
    pdat = {s: PrefixData(split[s], k_max, fc["use_dst_port"], fc.get("drop", []), fset) for s in ("calib", "test")}
    exits, a_s2 = calibrate_exits(s1, pdat["calib"], cfg)
    dec, _ = decision_matrix(s1, pdat["test"], exits, k_max)
    r = early_exit(dec, split["test"]["n_pkts"].to_numpy(), k_max)

    comp = {s: s2.components(stage2_features(split[s], fset)) for s in ("calib", "test")}
    fused = {s: s2.fuse(*comp[s]) for s in ("calib", "test")}
    yc, yt = split["calib"]["y"].to_numpy(), split["test"]["y"].to_numpy()
    conf2 = conformal_from_config(cfg, offset=999).fit(fused["calib"], yc, a_s2, 0.0, p2=comp["calib"][1])
    s2_alert = conf2.decide(fused["test"], comp["test"][1]) == ALERT
    final = final_decision(r, s2_alert) == ALERT
    esc = r["stage"] == STAGE2

    fam = split["test"]["family"].to_numpy()
    s1_alert_k = np.where((r["stage"] != STAGE2) & (r["decision"] == ALERT), r["exit_k"], np.inf)
    by_k = pd.DataFrame({k: pd.Series(s1_alert_k <= k).groupby(fam).mean() for k in range(1, k_max + 1)})
    by_k.columns.name = "k"
    per_family = pd.DataFrame({"family": fam, "detected": final, "escalated": esc,
                               "stage2_alone": s2_alert}).groupby("family").agg(
        n=("detected", "size"), detection=("detected", "mean"), escalated=("escalated", "mean"),
        stage2_alone=("stage2_alone", "mean"))
    summary = {
        "test_flows": len(yt), "test_attack_frac": yt.mean(),
        "cascade_far": final[yt == 0].mean(), "cascade_far_over_alpha": final[yt == 0].mean() / cfg["conformal"]["alpha"],
        "cascade_dr": final[yt == 1].mean(), "escalation_rate": esc.mean(),
        "stage1_mean_packets": r["exit_k"][~esc].mean(),
        "stage2_alone_far": s2_alert[yt == 0].mean(), "stage2_alone_dr": s2_alert[yt == 1].mean(),
    }
    return {"summary": summary, "per_family": per_family, "by_k": by_k, "final": final, "exit": r}
