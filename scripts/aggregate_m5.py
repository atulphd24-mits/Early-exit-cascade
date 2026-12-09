"""
Milestone 5 across seeds: observed cascade FAR against alpha (overall and per day), detection,
time-to-detect, for union bound / CRC / drift-aware CRC. Writes results/m5_summary/*.csv + figures.

  python scripts/aggregate_m5.py [experiment]
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.plots import MARKERS, SERIES, plt, save  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402

METHODS = ["union", "crc", "crc_rolling", "crc_weighted"]
NAMES = {"union": "union bound", "crc": "CRC static", "crc_rolling": "CRC rolling", "crc_weighted": "CRC recency-weighted"}


OPERATING_POINT = {0.001: "headline (Paper 4)", 0.01: "guarantee check"}
FIXED_TARGETS = [10, 25, 50, 100, 200, 500]   # false alerts per day
CURVE_METHODS = ["union", "crc", "crc_rolling", "crc_weighted"]


def _interp_detection(curve, target):
    """Detection at an observed false-alerts/day level, interpolated in log(FA/day) along the method's
    alpha curve (made monotone); NaN outside the range the curve covers."""
    c = curve[curve["false_alerts_per_day"] > 0].sort_values("false_alerts_per_day")
    if len(c) < 2:
        return np.nan
    x = np.log(c["false_alerts_per_day"].to_numpy())
    det = np.maximum.accumulate(c["detection"].to_numpy())
    lt = np.log(target)
    return float(np.interp(lt, x, det)) if x[0] <= lt <= x[-1] else np.nan


def matched_far(exp, grid):
    rows = []
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "m5"))):
        seed = int(d.split("seed")[1].split(os.sep)[0])
        cur = read_results(os.path.join(d, "far_curve.csv"))
        g = grid[(grid["seed"] == seed) & (grid["day"] == "all") & (grid["method"] == "union")]
        targets = [(f"union at alpha={a:g}", fa) for a, fa in zip(g["alpha"], g["false_alerts_per_day"])]
        targets += [(f"fixed {t:g}/day", t) for t in FIXED_TARGETS]
        for src, t in targets:
            for m in CURVE_METHODS:
                rows.append({"seed": seed, "target_source": src, "target_false_alerts_per_day": t, "method": m,
                             "matched_detection": _interp_detection(cur[cur["method"] == m], t)})
    df = pd.DataFrame(rows)
    df["target_false_alerts_per_day"] = df.groupby(["seed", "target_source"])["target_false_alerts_per_day"].transform("first")
    gain = df.pivot_table(index=["seed", "target_source"], columns="method", values="matched_detection")
    for m in ("crc", "crc_rolling", "crc_weighted"):
        gain[f"matched_detection_gain_{m}_vs_union"] = gain[m] - gain["union"]
    summ = df.groupby(["target_source", "method"]).agg(
        target_false_alerts_per_day=("target_false_alerts_per_day", "mean"),
        matched_detection_mean=("matched_detection", "mean"), matched_detection_std=("matched_detection", "std"),
        n_seeds=("matched_detection", lambda s: s.notna().sum()))
    gains = gain.filter(like="gain").groupby("target_source").agg(["mean", "std"])
    gains.columns = [f"{a}_{b}" for a, b in gains.columns]
    return df, summ, gains


def load(exp):
    g, e, f = [], [], []
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "m5"))):
        seed = int(d.split("seed")[1].split(os.sep)[0])
        g.append(read_results(os.path.join(d, "grid.csv")).assign(seed=seed))
        e.append(read_results(os.path.join(d, "episodes.csv")).assign(seed=seed))
        f.append(read_results(os.path.join(d, "per_family.csv")).assign(seed=seed))
    return pd.concat(g), pd.concat(e), pd.concat(f)


def ms(df, keys, col):
    g = df.groupby(keys)[col]
    return g.mean().rename(col + "_mean").to_frame().join(g.std().rename(col + "_std")).join(g.size().rename("n_seeds"))


def main(exp="cic2017_main"):
    # cic2017_main keeps results/m5_summary/; any other experiment gets results/m5_summary_<exp>/
    out = os.path.join("results", "m5_summary" if exp == "cic2017_main" else f"m5_summary_{exp}")
    grid, ep, fam = load(exp)
    overall = grid[grid["day"] == "all"]
    tab = ms(overall, ["method", "alpha"], "far_over_alpha").join(ms(overall, ["method", "alpha"], "detection").drop(columns="n_seeds")) \
        .join(ms(overall, ["method", "alpha"], "false_alerts_per_day").drop(columns="n_seeds")) \
        .join(ms(overall, ["method", "alpha"], "weighted_fallback_windows_per_day").drop(columns="n_seeds")) \
        .join(ms(overall, ["method", "alpha"], "far").drop(columns="n_seeds")) \
        .join(ms(overall, ["method", "alpha"], "stage1_mean_packets").drop(columns="n_seeds")) \
        .join(ms(overall, ["method", "alpha"], "escalation").drop(columns="n_seeds"))
    os.makedirs(out, exist_ok=True)
    tab["operating_point"] = [OPERATING_POINT.get(a, "sweep") for _, a in tab.index]
    write_results(tab, os.path.join(out, "overall.csv"), index=True)
    mf_runs, mf, mf_gain = matched_far(exp, grid)
    write_results(mf_runs, os.path.join(out, "matched_far_runs.csv"))
    write_results(mf, os.path.join(out, "matched_far.csv"), index=True)
    write_results(mf_gain, os.path.join(out, "matched_far_gain.csv"), index=True)
    per_day = ms(grid[grid["day"] != "all"], ["method", "alpha", "day"], "far_over_alpha")
    write_results(per_day, os.path.join(out, "per_day.csv"), index=True)
    worst = grid[grid["day"] != "all"].groupby(["method", "alpha", "seed"])["far_over_alpha"].max()
    worst_ms = worst.groupby(["method", "alpha"]).agg(["mean", "std"]).add_prefix("worst_day_far_over_alpha_")
    write_results(worst_ms, os.path.join(out, "worst_day.csv"), index=True)
    epi = ep.groupby(["method", "alpha"]).agg(
        episodes=("ttd_s", "size"), detected=("ttd_s", lambda s: s.notna().mean()),
        ttd_median_s=("ttd_s", "median"), ttd_p90_s=("ttd_s", lambda s: s.quantile(0.9)),
        ttd_max_s=("ttd_s", "max"))
    epi["episodes"] = epi["episodes"] / ep["seed"].nunique()
    write_results(epi, os.path.join(out, "episode_ttd.csv"), index=True)
    famt = fam.groupby(["method", "alpha", "family"])["detection"].agg(["mean", "std"])
    write_results(famt, os.path.join(out, "per_family.csv"), index=True)

    pd.set_option("display.width", 250)
    v = tab[["far_over_alpha_mean", "far_over_alpha_std", "detection_mean", "detection_std", "stage1_mean_packets_mean",
             "escalation_mean", "n_seeds"]]
    print(v.round(4).to_string())
    print(worst_ms.round(3).to_string())
    print(epi.round(4).to_string())
    print(per_day.reset_index().query("alpha in [0.001, 0.01]").pivot_table(
        index=["alpha", "method"], columns="day", values="far_over_alpha_mean").round(2).to_string())
    print(mf.round(4).to_string())
    print(mf_gain.round(4).to_string())
    _figures(tab, per_day, os.path.join(out, "figures"))
    _matched_figure(exp, os.path.join(out, "figures"))


def _figures(tab, per_day, out_dir):
    t = tab.reset_index()
    alphas = sorted(t["alpha"].unique())
    # 1. observed cascade FAR vs target alpha
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    ax.plot(alphas, alphas, color="#5f5e5a", lw=1, ls="--", label="target (FAR = alpha)")
    for i, m in enumerate(METHODS):
        r = t[t["method"] == m].sort_values("alpha")
        ax.errorbar(r["alpha"], r["far_mean"], yerr=r["far_std"], color=SERIES[i], marker=MARKERS[i],
                    markersize=4, lw=1.4, capsize=2, label=NAMES[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Target false-alarm rate alpha")
    ax.set_ylabel("Observed cascade FAR (test)")
    ax.legend(fontsize=7)
    save(fig, out_dir, "m5_far_vs_alpha")

    # 2. per-day FAR / alpha at alpha = 0.1% and 1%
    pdy = per_day.reset_index()
    days = sorted(pdy["day"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, a in zip(axes, (0.001, 0.01)):
        for i, m in enumerate(METHODS):
            r = pdy[(pdy["method"] == m) & (pdy["alpha"] == a)].set_index("day").reindex(days)
            ax.errorbar(range(len(days)), r["far_over_alpha_mean"], yerr=r["far_over_alpha_std"], color=SERIES[i],
                        marker=MARKERS[i], markersize=4, lw=1.4, capsize=2, label=NAMES[m])
        ax.axhline(1.0, color="#5f5e5a", lw=1, ls="--", label="budget")
        ax.set_xticks(range(len(days)))
        ax.set_xticklabels([d.split()[-1] for d in days])
        ax.set_yscale("log")
        ax.set_title(f"alpha = {a:.1%}", loc="left")
    axes[0].set_ylabel("Observed FAR / alpha (5 seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out_dir, "m5_far_by_day")

    # 3. detection vs alpha
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    for i, m in enumerate(METHODS):
        r = t[t["method"] == m].sort_values("alpha")
        ax.errorbar(r["alpha"], r["detection_mean"], yerr=r["detection_std"], color=SERIES[i], marker=MARKERS[i],
                    markersize=4, lw=1.4, capsize=2, label=NAMES[m])
    ax.set_xscale("log")
    ax.set_xlabel("Target false-alarm rate alpha")
    ax.set_ylabel("Cascade detection rate")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, out_dir, "m5_detection_vs_alpha")


def _matched_figure(exp, out_dir):
    """Detection vs observed false alerts per day (mean over seeds), one curve per method."""
    grid_fa = np.geomspace(3, 3000, 40)
    curves = {m: [] for m in CURVE_METHODS}
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "m5"))):
        cur = read_results(os.path.join(d, "far_curve.csv"))
        for m in CURVE_METHODS:
            curves[m].append([_interp_detection(cur[cur["method"] == m], t) for t in grid_fa])
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    for i, m in enumerate(CURVE_METHODS):
        arr = np.array(curves[m], dtype=float)
        mean = np.nanmean(arr, 0) if len(arr) else np.full(len(grid_fa), np.nan)
        j = METHODS.index(m)
        ax.plot(grid_fa, mean, color=SERIES[j], marker=MARKERS[j], markevery=6, markersize=4, lw=1.5, label=NAMES[m])
    ax.set_xscale("log")
    ax.set_xlabel("Observed false alerts per day (test)")
    ax.set_ylabel("Cascade detection rate")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, out_dir, "m5_matched_far")


if __name__ == "__main__":
    main(*sys.argv[1:])
