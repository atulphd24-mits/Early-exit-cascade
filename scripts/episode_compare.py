"""
Per-episode comparison of the main cascade (no timing at k <= 2) with the Guida et al. random forest at k = 3, and
provisional dismissal.

  python scripts/episode_compare.py [experiment] [method]     (defaults: cic2017_dedup_notiming_k2 crc = static CRC, the Paper 4 headline)

For every test attack episode (one family, gaps <= 600 s), per seed and alpha: is it detected by the cascade, by
Guida k = 3 (same flows, alpha-matched conformal threshold; scores saved by the external stage) and by the cascade
with provisional dismissal. For each episode the cascade misses but Guida k = 3 catches, every flow is listed
with the packet and stage at which the cascade decided it and what provisional dismissal does with it.

Provisional dismissal: a Stage 1 dismissal is not final; the flow keeps being scored at later exits (up to
k_max) and by Stage 2 at flow end, and alerts if any of them alerts. Same alpha: the CRC lambda* of every
calibration / label-feedback flow is recomputed with no dismissals (src/conformal/crc.lambda_star with D = 0),
so the extra exits are paid for from the same false-alarm budget.

Writes results/episode_compare/{episodes,missed_flows,overall}.csv.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.simple import conformal_alert  # noqa: E402
from src.config import load_config  # noqa: E402
from src.conformal.crc import lambda_star  # noqa: E402
from src.data.splits import _episodes  # noqa: E402
from src.eval import m5_eval as m5  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402

ALPHAS = (0.001, 0.01)
GUIDA_K = 3
SEEDS = (42, 1, 2, 3, 4)
OUT = "results/episode_compare"


def provisional_context(ctx):
    """ctx with every dismissal made provisional (D = 0) and the CRC references recomputed accordingly."""
    cfg, calB, test = ctx["cfg"], ctx["calB"], ctx["test"]
    D_B, D_t = np.zeros_like(ctx["D_B"]), np.zeros_like(ctx["D_test"])
    w, w2 = ctx["w"], ctx["w2"]
    benB, ben_t = calB["y"] == 0, test["y"] == 0
    lam_B = lambda_star(ctx["P_B"][benB], D_B[benB], calB["n_reach"][benB], w, ctx["p2_B"][benB], w2)
    lam_t = lambda_star(ctx["P_A"][ben_t], D_t[ben_t], test["n_reach"][ben_t], w, ctx["p2_A"][ben_t], w2)
    delay = int(cfg["conformal"]["label_delay_s"] * 1e6)
    pool_lam = np.r_[lam_B, lam_t]
    pool_time = np.r_[calB["last"][benB], test["last"][ben_t]] + delay
    order = np.argsort(pool_time, kind="stable")
    return {**ctx, "D_B": D_B, "D_test": D_t, "lam_B": lam_B, "pool_lam": pool_lam[order],
            "pool_time": pool_time[order]}


def run_seed(exp, seed, method):
    cfg = load_config(f"configs/{exp}.yaml")
    cfg["seed"], cfg["name"] = seed, f"{exp}/seed{seed}"
    ctx = m5.build_context(cfg, log=lambda *_: None)
    pctx = provisional_context(ctx)
    test, cal = ctx["test"], ctx["cal"]
    y, fam = test["y"], test["family"]
    n_pk = ctx["split"]["test"]["n_pkts"].to_numpy()
    eps = _episodes(test["first"], fam, y, int(cfg["splits"]["episode_gap_s"] * 1e6))
    z = np.load(os.path.join(cfg["paths"]["results"], cfg["name"], "external", f"guida_scores_k{GUIDA_K}.npz"))
    assert len(z["test"]) == len(y) and len(z["calib"]) == len(cal["y"]), "Guida scores must cover the same flows"
    ep_rows, flow_rows, overall = [], [], []
    for alpha in ALPHAS:
        lam, _ = m5.lambdas(ctx, alpha)
        alert, stage, exit_k, t_dec = m5.decide(ctx, method, lam[method])
        plam, _ = m5.lambdas(pctx, alpha)
        p_alert, p_stage, p_exit, p_t = m5.decide(pctx, method, plam[method])
        g_alert = conformal_alert(z["calib"], cal["y"], z["test"], alpha, seed * 1000 + 810 + GUIDA_K)
        for name, a, st, ek in (("cascade", alert, stage, exit_k), ("cascade, provisional dismissal", p_alert,
                                                                     p_stage, p_exit)):
            ben, att = y == 0, y == 1
            hits = [a[e].any() for _, e in eps]
            overall.append({"seed": seed, "alpha": alpha, "method": method, "variant": name,
                            "detection": a[att].mean(), "far": a[ben].mean(), "far_over_alpha": a[ben].mean() / alpha,
                            "episode_detection": float(np.mean(hits)),
                            "packets_mean_attack": float(np.where(st == 1, ek, n_pk)[att].mean()),
                            "stage2_fraction": float((st == 2).mean())})
        for i, (_, e) in enumerate(eps):
            c_hit, g_hit, p_hit = bool(alert[e].any()), bool(g_alert[e].any()), bool(p_alert[e].any())
            start = test["first"][e].min()
            ep_rows.append({"seed": seed, "alpha": alpha, "method": method, "episode": i, "family": fam[e[0]],
                            "n_flows": len(e), "duration_s": (test["first"][e].max() - start) / 1e6,
                            "cascade_detected": c_hit, "guida_k3_detected": g_hit,
                            "provisional_detected": p_hit,
                            "provisional_ttd_s": (p_t[e][p_alert[e]].min() - start) / 1e6 if p_hit else np.nan})
            if c_hit or not g_hit:
                continue
            for j in e:
                dismissed = stage[j] == 1 and not alert[j]
                flow_rows.append({
                    "seed": seed, "alpha": alpha, "method": method, "episode": i, "family": fam[j], "flow": int(j),
                    "n_pkts": int(n_pk[j]),
                    "cascade_decision": ("dismissed at packet %d" % exit_k[j]) if dismissed else
                                        ("alert" if alert[j] else "escalated, Stage 2 no alert"),
                    "cascade_stage": int(stage[j]), "cascade_exit_k": int(exit_k[j]),
                    "stage1_score_at_exit": float(test["S"][j, exit_k[j] - 1]) if exit_k[j] >= 1 else np.nan,
                    "guida_k3_score": float(z["test"][j]), "guida_k3_alert": bool(g_alert[j]),
                    "provisional_alert": bool(p_alert[j]), "provisional_stage": int(p_stage[j]),
                    "provisional_exit_k": int(p_exit[j])})
    return ep_rows, flow_rows, overall


def main(exp="cic2017_dedup_notiming_k2", method="crc"):
    eps, flows, overall = [], [], []
    for seed in SEEDS:
        a, b, c = run_seed(exp, seed, method)
        eps += a
        flows += b
        overall += c
        print(f"[episodes] {exp} s{seed} done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    E, F, O = pd.DataFrame(eps), pd.DataFrame(flows), pd.DataFrame(overall)
    write_results(E, f"{OUT}/episodes.csv")
    write_results(F, f"{OUT}/missed_flows.csv")
    write_results(O, f"{OUT}/overall.csv")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    miss = E[~E["cascade_detected"] & E["guida_k3_detected"]]
    print("\nEpisodes missed by the cascade but caught by Guida k = 3 (count of seeds):")
    print(miss.groupby(["alpha", "family", "n_flows"]).agg(seeds=("seed", "nunique"),
                                                            provisional_recovers=("provisional_detected", "sum"))
          .to_string())
    if len(F):
        print("\nCascade decisions on their flows:")
        print(F.groupby(["alpha", "family", "cascade_decision"]).size().rename("flows").to_string())
    print("\nOverall (mean over seeds):")
    print(O.groupby(["alpha", "variant"])[["detection", "far_over_alpha", "episode_detection",
                                           "packets_mean_attack", "stage2_fraction"]].mean().round(4).to_string())


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(*sys.argv[1:])
