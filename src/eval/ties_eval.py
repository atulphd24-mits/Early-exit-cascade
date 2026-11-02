"""
Observed test false-alarm rate against its conformal budget, overall and per capture day,
for each tie-handling mode (src/conformal/split.py):

  Stage 1 exits : none, random       (no second score exists for one-packet exits, so "lex"
                                       cannot break ties between identical feature vectors)
  Stage 2       : none, lex (fused score, then autoencoder error), random

Stage 1 per-day numbers pool the exits: sum_k alerts_k / sum_k (alpha_k * benign flows reaching k).
Monday is the drift case: it is all benign, so its calibration block is one contiguous hour
directly before the test block, and Monday-afternoon traffic scores higher than that hour.
"""

import os

import numpy as np
import pandas as pd

from src.conformal.allocation import allocate
from src.conformal.split import ALERT, ClassConditionalConformal
from src.eval.calib_diagnostics import _day
from src.eval.plots import MARKERS, SERIES, plt, save
from src.eval.stage1_eval import load_splits
from src.models.stage1_lgbm import Stage1
from src.models.stage2_hybrid import Stage2, stage2_features
from src.eval.stage2_eval import load_all
from src.eval.objectives import read_results, write_results

MODE_STYLE = {"none": 0, "lex": 1, "random": 2}  # fixed palette slot per mode, both panels


def _far_rows(stage, k, mode, alpha, alert, day):
    rows = [{"stage": stage, "k": k, "mode": mode, "day": "all", "alpha": alpha,
             "n_benign": len(alert), "alerts": int(alert.sum())}]
    for d in np.unique(day):
        m = day == d
        rows.append({"stage": stage, "k": k, "mode": mode, "day": d, "alpha": alpha,
                     "n_benign": int(m.sum()), "alerts": int(alert[m].sum())})
    return rows


def run_ties(cfg, log=print):
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "ties")
    os.makedirs(out, exist_ok=True)
    tz = cfg["splits"].get("tz_offset_h", -4)
    k_max, cc = cfg["flows"]["k_max"], cfg["conformal"]
    a_k, a_s2 = allocate(cc["alpha"], k_max, cc["allocation"], cc["alpha_stage2_share"])
    d_k, _ = allocate(cc["delta"], k_max, cc["allocation"], 0.0)
    seed = cfg["seed"]
    rows = []

    # Stage 1 exits
    data = load_splits(cfg)
    s1 = Stage1.load(os.path.join(cfg["paths"]["results"], cfg["name"], "stage1", "models",
                                  cfg["stage2"]["stage1_mode"]))
    for k in range(1, k_max + 1):
        Xc, ic = data["calib"].at(k)
        Xt, it = data["test"].at(k)
        pc, pt = s1.predict(k, Xc), s1.predict(k, Xt)
        yc, yt = data["calib"].df["y"].to_numpy()[ic], data["test"].df["y"].to_numpy()[it]
        day = _day(data["test"].df["first_ts_us"].to_numpy()[it][yt == 0], tz)
        for mode in ("none", "random"):
            dec = ClassConditionalConformal(mode, seed + k).fit(pc, yc, a_k[k], d_k[k]).decide(pt)
            rows += _far_rows("stage1", k, mode, a_k[k], dec[yt == 0] == ALERT, day)

    # Stage 2 (all test flows: the escalated subset is too small after the grace fix)
    split = load_all(cfg)
    s2 = Stage2.load(os.path.join(cfg["paths"]["results"], cfg["name"], "stage2", "model"))
    fset = cfg["features"].get("set", "all")
    comp = {s: s2.components(stage2_features(split[s], fset)) for s in ("calib", "test")}
    fused = {s: s2.fuse(*comp[s]) for s in ("calib", "test")}
    yc, yt = split["calib"]["y"].to_numpy(), split["test"]["y"].to_numpy()
    day = _day(split["test"]["first_ts_us"].to_numpy()[yt == 0], tz)
    ties_at_t = {}
    for mode in ("none", "lex", "random"):
        conf = ClassConditionalConformal(mode, seed).fit(fused["calib"], yc, a_s2, 0.0, p2=comp["calib"][1])
        dec = conf.decide(fused["test"], comp["test"][1])
        rows += _far_rows("stage2", 0, mode, a_s2, dec[yt == 0] == ALERT, day)
        ties_at_t[mode] = float((fused["calib"][yc == 0] == conf.t_alert).mean())

    df = pd.DataFrame(rows)
    df["far"] = df["alerts"] / df["n_benign"].clip(lower=1)
    df["far_over_alpha"] = df["far"] / df["alpha"]
    write_results(df, os.path.join(out, "far_by_mode_day.csv"))

    # pooled summaries: Stage 1 over exits, Stage 2 as is
    def pooled(g):
        expected = (g["alpha"] * g["n_benign"]).sum()
        return pd.Series({"n_benign": g["n_benign"].sum(), "alerts": g["alerts"].sum(),
                          "far_over_alpha": g["alerts"].sum() / expected if expected else np.nan})
    summary = df.groupby(["stage", "mode", "day"]).apply(pooled, include_groups=False).reset_index()
    write_results(summary, os.path.join(out, "far_pooled.csv"))
    overall = df[df["day"] == "all"].pivot_table(index=["stage", "k"], columns="mode", values="far_over_alpha")
    write_results(overall, os.path.join(out, "far_over_alpha_overall.csv"), index=True)
    pd.set_option("display.width", 200)
    log("FAR / alpha, all test days:\n" + overall.round(3).to_string())
    log("pooled FAR / alpha by day:\n" + summary.pivot_table(index=["stage", "mode"], columns="day",
                                                             values="far_over_alpha").round(3).to_string())
    log(f"stage 2 calib benign tie mass at the threshold: {ties_at_t}")
    _plot(summary, os.path.join(out, "figures"))
    return summary


def replot(results_dir):
    """Redraw the per-day figure from far_pooled.csv (no recomputation)."""
    summary = read_results(os.path.join(results_dir, "ties", "far_pooled.csv"))
    _plot(summary, os.path.join(results_dir, "ties", "figures"))


def _plot(summary, out_dir):
    s = summary[summary["day"] != "all"]
    days = sorted(s["day"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, stage, title in ((axes[0], "stage1", "Stage 1 exits (pooled over k)"), (axes[1], "stage2", "Stage 2")):
        g = s[s["stage"] == stage]
        for mode in [m for m in MODE_STYLE if m in g["mode"].unique()]:
            gm = g[g["mode"] == mode].set_index("day").reindex(days)
            i = MODE_STYLE[mode]
            ax.plot(range(len(days)), gm["far_over_alpha"].clip(lower=1e-3), color=SERIES[i], marker=MARKERS[i],
                    markersize=4, lw=1.5, label=f"ties: {mode}")
        ax.axhline(1.0, color="#5f5e5a", lw=1, ls="--", label="budget (FAR = alpha)")
        ax.set_xticks(range(len(days)))
        ax.set_xticklabels([d.split()[-1] for d in days])
        ax.set_xlim(-0.3, len(days) - 0.7)
        ax.set_title(title, loc="left")
        ax.set_yscale("log")
        if "Mon" in days[0]:
            worst = g[g["day"] == days[0]]["far_over_alpha"].max()
            ax.annotate("Mon: contiguous calib\nwindow (drift case)", (0, worst), xytext=(0.12, 0.06),
                        textcoords="axes fraction", fontsize=7, color="#5f5e5a",
                        arrowprops={"arrowstyle": "-", "color": "#5f5e5a", "lw": 0.6})
        ax.legend(fontsize=7, loc="best")
    axes[0].set_ylabel("Observed test FAR / budget")
    save(fig, out_dir, "far_vs_alpha_by_day")
