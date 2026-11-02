"""
Milestone 8 (CIC-IDS2017 part): statistics and figures from the saved per-seed results.

  python scripts/m8_report.py [experiment] [--dataset-tag cic2017]

1. (paired comparisons: scripts/block_bootstrap.py, block-bootstrap CIs; Wilcoxon tests removed)
2. heuristic_per_day.csv     false alerts/day per capture day: heuristic 0.99/0.01 vs CRC / union (obj1)
   heuristic_sweep.csv       realised FAR per day for every heuristic threshold (obj1)
   heuristic_targets.csv     can any heuristic setting hold a target FAR on every day? vs CRC (obj1)
3. matched_far.csv           detection at equal observed false alerts/day (from m5_summary, obj1)
4. loao_stage2_components.csv  held-out family: hybrid vs LightGBM-only vs autoencoder-only (obj1)
5. frontier.csv + figure     time-to-detect vs observed false alerts/day across alpha (obj2)
Every metric is mean +/- std over seeds.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402
from src.eval.plots import MARKERS, SERIES, plt, save  # noqa: E402
from src.eval.stats import bootstrap_ci, holm, wilcoxon_p  # noqa: E402

REF = ("cascade", "crc_weighted", 0.001)
COMPARATORS = [("full_flow_lgbm", "-", 0.001), ("stage2_alone", "-", 0.001),
               ("heuristic_cascade", "alert>=0.99 dismiss<=0.01", -1.0), ("cascade", "union", 0.001)]
TEST_METRICS = ["detection", "precision", "f1", "mcc", "false_alerts_per_day", "ttd_flow_median_s",
                "episode_ttd_median_s", "packets_mean"]
NOTE = ("5-unit Wilcoxon tests cannot reach p < 0.05 (min two-sided p = 0.0625); seed x day pairs are "
        "not independent (all seeds share the same 5 test days)")


def load_m7(exp):
    frames = []
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "m7"))):
        seed = int(d.split("seed")[1].split(os.sep)[0])
        frames.append(read_results(os.path.join(d, "baselines.csv")).assign(seed=seed))
    df = pd.concat(frames)
    df["alpha"] = df["alpha"].fillna(-1.0)
    if "day" not in df:
        df["day"] = "all"
    return df


def _sel(df, spec):
    b, v, a = spec
    return df[(df["baseline"] == b) & (df["variant"] == v) & np.isclose(df["alpha"], a)]


def paired_tests(m7):
    rows = []
    for scheme in ("seed_x_day", "seed", "day"):
        for metric in TEST_METRICS:
            block = []
            for comp in COMPARATORS:
                r, c = _sel(m7, REF), _sel(m7, comp)
                if scheme == "seed_x_day":
                    r, c = r[r["day"] != "all"], c[c["day"] != "all"]
                    key = ["seed", "day"]
                elif scheme == "seed":
                    r, c = r[r["day"] == "all"], c[c["day"] == "all"]
                    key = ["seed"]
                else:
                    r = r[r["day"] != "all"].groupby("day", as_index=False)[metric].mean()
                    c = c[c["day"] != "all"].groupby("day", as_index=False)[metric].mean()
                    key = ["day"]
                m = r[key + [metric]].merge(c[key + [metric]], on=key, suffixes=("_ref", "_cmp")).dropna()
                diff = (m[f"{metric}_ref"] - m[f"{metric}_cmp"]).to_numpy()
                lo, hi = bootstrap_ci(diff)
                block.append({"metric": metric, "pairing": scheme, "reference": "cascade crc_weighted a=0.1%",
                              "comparator": f"{comp[0]} {comp[1]} a={comp[2]:g}".replace("a=-1", "no alpha"),
                              "n_pairs": len(diff), "ref_mean": m[f"{metric}_ref"].mean(),
                              "cmp_mean": m[f"{metric}_cmp"].mean(), "diff_mean": diff.mean() if len(diff) else np.nan,
                              "diff_ci_low": lo, "diff_ci_high": hi, "wilcoxon_p": wilcoxon_p(diff)})
            adj = holm([b["wilcoxon_p"] for b in block])
            for b, p in zip(block, adj):
                b["holm_p"] = p
                b["note"] = NOTE
            rows += block
    return pd.DataFrame(rows)


def heuristic_stress(m7, targets=(0.001, 0.005, 0.01)):
    days = m7[m7["day"] != "all"]
    per_day_specs = [("heuristic_cascade", "alert>=0.99 dismiss<=0.01", -1.0)] + [
        ("cascade", m, a) for a in (0.001, 0.01) for m in ("crc_rolling", "crc_weighted", "union")]
    pd_rows = []
    for spec in per_day_specs:
        s = _sel(days, spec)
        g = s.groupby("day")["false_alerts_per_day"].agg(["mean", "std"])
        for d, r in g.iterrows():
            pd_rows.append({"method": f"{spec[0]} {spec[1]}", "alpha": spec[2], "day": d,
                            "false_alerts_per_day_mean": r["mean"], "false_alerts_per_day_std": r["std"]})
    heur = days[days["baseline"] == "heuristic_cascade"]
    sweep = heur.groupby(["variant", "day"])["fpr"].agg(["mean", "std", "max"]).rename(
        columns={"mean": "far_mean", "std": "far_std", "max": "far_max_over_seeds"}).reset_index()
    t_rows = []
    for a in targets:
        for v, g in heur.groupby("variant"):
            t_rows.append({"target_alpha": a, "method": f"heuristic {v}", "far_overall_mean": g["fpr"].mean(),
                           "far_worst_seed_day": g["fpr"].max(), "far_best_seed_day": g["fpr"].min(),
                           "worst_over_target": g["fpr"].max() / a, "holds_target_every_seed_day": bool((g["fpr"] <= a).all())})
        for m in ("crc_rolling", "crc_weighted", "union"):
            g = _sel(days, ("cascade", m, a))
            if len(g):
                t_rows.append({"target_alpha": a, "method": f"cascade {m} (alpha = target)", "far_overall_mean": g["fpr"].mean(),
                               "far_worst_seed_day": g["fpr"].max(), "far_best_seed_day": g["fpr"].min(),
                               "worst_over_target": g["fpr"].max() / a,
                               "holds_target_every_seed_day": bool((g["fpr"] <= a).all())})
    return pd.DataFrame(pd_rows), sweep, pd.DataFrame(t_rows)


def loao_components(exp):
    p = os.path.join("results", exp, "seed42", "loao", "stage2_components.csv")
    try:
        df = read_results(p)
    except FileNotFoundError:
        return None
    wide = df.pivot_table(index=["held_out", "n_held_out", "alpha"], columns="score",
                          values=["detection_held_out", "roc_auc_held_out_vs_benign", "far"]).reset_index()
    wide.columns = ["_".join(c for c in col if c) for col in wide.columns]
    for m in ("detection_held_out", "roc_auc_held_out_vs_benign"):
        wide[f"{m}_gain_hybrid_vs_lgbm"] = wide[f"{m}_hybrid"] - wide[f"{m}_lgbm_only"]
    return wide


FRONTIER = [("cascade", "crc_weighted", "cascade, CRC weighted"), ("cascade", "union", "cascade, union bound"),
            ("heuristic_cascade", None, "heuristic cascade (sweep)"), ("fixed_k", "k=3", "fixed k = 3"),
            ("fixed_k", "k=10", "fixed k = 10"), ("full_flow_lgbm", "-", "full-flow LightGBM")]


def frontier(m7):
    a = m7[m7["day"] == "all"]
    rows = []
    for b, v, label in FRONTIER + [("stage2_alone", "-", "Stage 2 alone"), ("fixed_k", "k=5", "fixed k = 5"),
                                   ("cascade", "crc_rolling", "cascade, CRC rolling")]:
        s = a[(a["baseline"] == b) & ((a["variant"] == v) if v else True)]
        g = s.groupby(["variant", "alpha"])[["false_alerts_per_day", "ttd_flow_median_s", "ttd_flow_p90_s",
                                             "episode_ttd_median_s", "detection", "packets_mean"]].agg(["mean", "std"])
        g.columns = [f"{x}_{y}" for x, y in g.columns]
        for (var, al), r in g.iterrows():
            rows.append({"method": label, "variant": var, "alpha": al, **r.to_dict()})
    return pd.DataFrame(rows)


def frontier_figure(fr, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharex=True)
    for ax, ycol, title in ((axes[0], "ttd_flow_median_s_mean", "per attack flow (median)"),
                            (axes[1], "episode_ttd_median_s_mean", "per attack episode (median)")):
        for i, (_, _, label) in enumerate(FRONTIER):
            r = fr[fr["method"] == label].sort_values("false_alerts_per_day_mean")
            if r.empty:
                continue
            y = r[ycol].clip(lower=1e-6)
            ax.plot(r["false_alerts_per_day_mean"], y, color=SERIES[i], marker=MARKERS[i], markersize=4, lw=1.4, label=label)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Observed false alerts per day (test)")
        ax.set_title(f"Time to detect, {title}", loc="left")
    axes[0].set_ylabel("Seconds after the first packet")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out_dir, "m8_delay_far_frontier")


def heuristic_figure(sweep, m7, out_dir):
    days = sorted(sweep["day"].unique())
    variants = sorted(sweep["variant"].unique(), key=lambda v: float(v.split(">=")[1].split()[0]))
    ramp = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b", "#0a2a52"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for i, v in enumerate(variants):
        r = sweep[sweep["variant"] == v].set_index("day").reindex(days)
        axes[0].plot(range(len(days)), r["far_mean"].clip(lower=1e-6), color=ramp[min(i, len(ramp) - 1)],
                     marker="o", markersize=3, lw=1.2, label=v.replace("alert>=", "p>=").split(" dismiss")[0])
    axes[0].set_title("Heuristic cascade: realised FAR per day", loc="left")
    d = m7[(m7["day"] != "all") & (m7["baseline"] == "cascade")]
    for i, (m, a) in enumerate([("crc_weighted", 0.001), ("crc_weighted", 0.01), ("union", 0.001)]):
        r = d[(d["variant"] == m) & np.isclose(d["alpha"], a)].groupby("day")["fpr"].mean().reindex(days)
        axes[1].plot(range(len(days)), r.clip(lower=1e-6), color=SERIES[i + 1], marker=MARKERS[i + 1], markersize=4,
                     lw=1.4, label=f"{m}, alpha = {a:.1%}")
        axes[1].axhline(a, color=SERIES[i + 1], lw=0.8, ls=":")
    axes[1].set_title("Conformal cascade (dotted: target alpha)", loc="left")
    for ax in axes:
        ax.set_xticks(range(len(days)))
        ax.set_xticklabels([x.split()[-1] for x in days])
        ax.set_yscale("log")
        ax.legend(fontsize=6, loc="best")
    axes[0].set_ylabel("Observed false-alarm rate (test benign flows)")
    save(fig, out_dir, "m8_heuristic_far_by_day")


def main(exp="cic2017_main"):
    out = os.path.join("results", "m8_summary")
    fig_dir = os.path.join(out, "figures")
    os.makedirs(out, exist_ok=True)
    m7 = load_m7(exp)
    # paired Wilcoxon tests were replaced by block-bootstrap CIs (scripts/block_bootstrap.py)
    old = os.path.join(out, "paired_tests.csv")
    if os.path.exists(old):
        os.remove(old)
    per_day, sweep, targets = heuristic_stress(m7)
    write_results(per_day, os.path.join(out, "heuristic_per_day.csv"))
    write_results(sweep, os.path.join(out, "heuristic_sweep.csv"))
    write_results(targets, os.path.join(out, "heuristic_targets.csv"))
    try:
        mf = read_results(os.path.join("results", "m5_summary", "matched_far.csv"))
        write_results(mf, os.path.join(out, "matched_far.csv"))
    except FileNotFoundError:
        mf = None
    lo = loao_components(exp)
    if lo is not None:
        write_results(lo, os.path.join(out, "loao_stage2_components.csv"))
    fr = frontier(m7)
    write_results(fr, os.path.join(out, "frontier.csv"))
    frontier_figure(fr, fig_dir)
    heuristic_figure(sweep, m7, fig_dir)

    pd.set_option("display.width", 250)
    print(targets.round(5).to_string(index=False))
    print(per_day.pivot_table(index=["method", "alpha"], columns="day", values="false_alerts_per_day_mean").round(1).to_string())
    if lo is not None:
        print(lo[lo["alpha"] == 0.001].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
