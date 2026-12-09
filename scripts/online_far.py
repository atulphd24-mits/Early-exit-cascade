"""
Milestone 8, items 1c + 6: long-run and per-day realised FAR vs alpha for
  static CRC, rolling CRC, weighted CRC (labels on every benign flow, 5-min delay: an optimistic
  reference), label-free rolling / weighted CRC (calibrate on all recent flows, benign ~ total),
  ACI and conformal PID (feedback from triaged alerts only, analyst delay 1 h and 6 h,
  denominator = total flows seen; the benign-denominator oracle is reported alongside).
For every method the realised FAR uses the TRUE benign denominator; for the controllers the FAR
they perceive with the total-flow denominator is reported too, with the per-day attack share.
Writes results/m8_summary/online_far*.csv (obj1) and a per-day figure.

  python scripts/online_far.py [experiment]     (default cic2017_main; other experiments write
                                                  results/m8_summary_<experiment>/)
Every experiment also gets the final NetFlow ACI variant: corrected denominator (total minus triaged attack
alerts) + skip guard (no update when triaged-attack alerts exceed netflow.aci_skip_attack_share of the slice),
gamma = online.gamma, updates every m5.refit_s, triage delays netflow.aci_delay_s (300 s, 3600 s).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402
from src.conformal.crc import crc_lambda, lambda_star, weighted_crc_lambda  # noqa: E402
from src.conformal.online import online_lambda  # noqa: E402
from src.eval.m5_eval import build_context, decide, lambdas  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402
from src.eval.plots import MARKERS, SERIES, plt, save  # noqa: E402

ALPHAS = [0.001, 0.005, 0.01, 0.02, 0.05]
DELAYS_H = [1, 6]


def unlabelled_lambdas(ctx, lam_all_t, alpha, window, half_life_us):
    """Rolling / weighted CRC whose pool is benign calibration-B flows plus ALL test flows seen so
    far (no labels: attacks are treated as benign), available as soon as they are decided."""
    calB, test = ctx["calB"], ctx["test"]
    benB = calB["y"] == 0
    lam_B = lambda_star(ctx["P_B"], ctx["D_B"], calB["n_reach"], ctx["w"], ctx["p2_B"], ctx["w2"])[benB]
    pool = np.r_[lam_B, lam_all_t]
    ptime = np.r_[calB["last"][benB], test["first"]]
    o = np.argsort(ptime, kind="stable")
    pool, ptime = pool[o], ptime[o]
    roll, wtd = np.empty(len(test["y"])), np.empty(len(test["y"]))
    for wi, t0 in zip(np.unique(ctx["win"]), ctx["win_start"]):
        n_av = np.searchsorted(ptime, t0, side="right")
        l_r = crc_lambda(pool[max(0, n_av - window):n_av], alpha)
        l_w = weighted_crc_lambda(pool[:n_av], np.exp2(-(t0 - ptime[:n_av]) / half_life_us), alpha)
        if not np.isfinite(l_w):
            l_w = l_r
        sel = ctx["win"] == wi
        roll[sel], wtd[sel] = l_r, l_w
    return roll, wtd


def run(seed, exp="cic2017_main", log=print):
    cfg = load_config(f"configs/{exp}.yaml")
    cfg["seed"], cfg["name"] = seed, f"{exp}/seed{seed}"
    oc = cfg.get("online", {})
    ctx = build_context(cfg, lambda *_: None)
    test = ctx["test"]
    y = test["y"]
    tz = int(cfg["splits"].get("tz_offset_h", -4) * 3600e6)
    day = pd.to_datetime(test["first"] + tz, unit="us").strftime("%m-%d %a").to_numpy()
    lam_t = lambda_star(ctx["P_A"], ctx["D_test"], test["n_reach"], ctx["w"], ctx["p2_A"], ctx["w2"])
    step = int(cfg["m5"]["refit_s"] * 1e6)
    rows, traces = [], []

    def record(method, alpha, lam, extra=None):
        alert = lam_t <= lam
        for d in ["all", *sorted(np.unique(day))]:
            m = np.ones(len(y), bool) if d == "all" else day == d
            b = m & (y == 0)
            fp = int((alert & b).sum())
            rows.append({"seed": seed, "method": method, "alpha": alpha, "day": d,
                         "far": fp / max(b.sum(), 1), "far_over_alpha": fp / max(b.sum(), 1) / alpha,
                         "far_total_denominator": fp / max(m.sum(), 1),
                         "far_denominator_ratio": (fp / max(m.sum(), 1)) / (fp / b.sum()) if fp else np.nan,
                         "attack_share": float((y[m] == 1).mean()),
                         "detection": float(alert[m & (y == 1)].mean()) if (m & (y == 1)).any() else np.nan,
                         "false_alerts_per_day": fp / (5 if d == "all" else 1), **(extra or {})})

    for alpha in ALPHAS:
        lam_by, _ = lambdas(ctx, alpha)
        lam0 = lam_by["crc"]
        record("static CRC", alpha, np.full(len(y), lam0))
        record("rolling CRC (all benign labelled)", alpha, lam_by["crc_rolling"])
        record("weighted CRC (all benign labelled)", alpha, lam_by["crc_weighted"])
        r_u, w_u = unlabelled_lambdas(ctx, lam_t, alpha, cfg["m5"]["window"], cfg["m5"]["half_life_s"] * 1e6)
        record("rolling CRC (label-free)", alpha, r_u)
        record("weighted CRC (label-free)", alpha, w_u)
        _, _, _, t_dec = decide(ctx, "crc", lam0)
        for ctrl in ("aci", "pid"):
            for dh in DELAYS_H:
                for den in ("total", "benign"):
                    lam, tr = online_lambda(lam_t, y, test["first"], t_dec, lam0, alpha, ctrl, int(dh * 3600e6), step,
                                            den, oc.get("gamma", 0.1), oc.get("kp", 0.2), oc.get("ki", 0.05),
                                            oc.get("i_max", 20.0))
                    name = f"{ctrl.upper()} (triaged alerts, {dh} h delay, {den} denominator)"
                    record(name, alpha, lam, {"controller": ctrl, "delay_h": dh, "denominator": den})
                    traces += [{"seed": seed, "method": name, "alpha": alpha, **t} for t in tr]
        nc = cfg["netflow"]
        for ds in nc["aci_delay_s"]:
            lam, tr = online_lambda(lam_t, y, test["first"], t_dec, lam0, alpha, "aci", int(ds * 1e6), step,
                                    "corrected", oc.get("gamma", 0.1),
                                    skip_attack_share=nc["aci_skip_attack_share"])
            name = f"ACI (triaged alerts, {ds} s delay, corrected denominator, skip guard)"
            record(name, alpha, lam, {"controller": "aci", "delay_h": ds / 3600, "denominator": "corrected+skip"})
            traces += [{"seed": seed, "method": name, "alpha": alpha, **t} for t in tr]
    log(f"[online] seed {seed} done")
    return pd.DataFrame(rows), pd.DataFrame(traces)


FIG_METHODS = ["static CRC", "weighted CRC (all benign labelled)", "weighted CRC (label-free)",
               "ACI (triaged alerts, 1 h delay, total denominator)", "PID (triaged alerts, 1 h delay, total denominator)"]
FIG_LABEL = {"static CRC": "static CRC", "weighted CRC (all benign labelled)": "weighted CRC (oracle labels)",
             "weighted CRC (label-free)": "weighted CRC (label-free)",
             "ACI (triaged alerts, 1 h delay, total denominator)": "ACI, 1 h triage delay",
             "PID (triaged alerts, 1 h delay, total denominator)": "PID, 1 h triage delay"}


def figure(agg_day, out_dir):
    days = sorted(d for d in agg_day["day"].unique() if d != "all")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, a in zip(axes, (0.001, 0.01)):
        for i, m in enumerate(FIG_METHODS):
            r = agg_day[(agg_day["method"] == m) & np.isclose(agg_day["alpha"], a)].set_index("day").reindex(days)
            ax.errorbar(range(len(days)), r["far_over_alpha_mean"], yerr=r["far_over_alpha_std"], color=SERIES[i],
                        marker=MARKERS[i], markersize=4, lw=1.3, capsize=2, label=FIG_LABEL[m])
        ax.axhline(1.0, color="#5f5e5a", lw=1, ls="--")
        ax.set_xticks(range(len(days)))
        ax.set_xticklabels([d.split()[-1] for d in days])
        ax.set_yscale("log")
        ax.set_title(f"alpha = {a:.1%}", loc="left")
    axes[0].set_ylabel("Realised FAR / alpha (5 seeds)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out_dir, "m8_online_far_by_day")


def main(exp="cic2017_main"):
    parts = [run(s, exp) for s in (42, 1, 2, 3, 4)]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    tr = pd.concat([p[1] for p in parts], ignore_index=True)
    out = os.path.join("results", "m8_summary" if exp == "cic2017_main" else f"m8_summary_{exp}")
    write_results(df, os.path.join(out, "online_far_runs.csv"))
    write_results(tr, os.path.join(out, "online_far_lambda_trace.csv"))
    num = ["far", "far_over_alpha", "far_total_denominator", "far_denominator_ratio", "attack_share", "detection",
           "false_alerts_per_day"]
    agg = df.groupby(["method", "alpha", "day"])[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    write_results(agg, os.path.join(out, "online_far.csv"))
    worst = df[df["day"] != "all"].groupby(["method", "alpha", "seed"])["far_over_alpha"].max().groupby(
        ["method", "alpha"]).agg(["mean", "std"]).add_prefix("worst_day_far_over_alpha_").reset_index()
    write_results(worst, os.path.join(out, "online_far_worst_day.csv"))
    figure(agg, os.path.join(out, "figures"))
    pd.set_option("display.width", 250)
    v = agg[(agg["day"] == "all") & agg["alpha"].isin([0.001, 0.01])].merge(worst, on=["method", "alpha"])
    print(v[["method", "alpha", "far_over_alpha_mean", "far_over_alpha_std", "worst_day_far_over_alpha_mean",
             "detection_mean", "far_denominator_ratio_mean"]].round(3).to_string(index=False))
    print(agg[(agg["day"] != "all") & (agg["method"] == "static CRC") & np.isclose(agg["alpha"], 0.01)][
        ["day", "attack_share_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
