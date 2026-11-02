"""
Why is Stage 2's observed false-alarm rate far below its conformal budget?

Class-conditional conformal guarantees P(score > t | benign) <= alpha for test benign flows
exchangeable with the calibration benign flows. Observed FAR << alpha can come from
  (1) ties: many benign flows share one score (e.g. identical tiny flows); t lands on a tied
      value and the strict ">" excludes the whole tie block, so even in-sample exceedance < alpha;
  (2) shift: calibration benign flows are harder (higher scores) than test benign flows, e.g.
      because the calibration window covers different days / times of day or more benign
      traffic overlapping attack episodes (possibly mislabelled attack traffic);
  (3) composition: attack contamination of the window (does not enter the benign threshold,
      but shows how attack-heavy the calibration period is).
This module measures each of them for one set of calibration / test scores.
"""

import numpy as np
import pandas as pd

from src.conformal.split import conformal_quantile
from src.data.splits import _episodes


def _day(ts_us, tz_h):
    return pd.to_datetime(np.asarray(ts_us) + int(tz_h * 3600e6), unit="us").strftime("%m-%d %a")


def in_attack_window(df, gap_s=600):
    """Benign flows whose start lies inside a same-day attack episode's time span."""
    ts = df["first_ts_us"].to_numpy(np.int64)
    y, fam = df["y"].to_numpy(), df["family"].to_numpy()
    inside = np.zeros(len(df), dtype=bool)
    for _, ep in _episodes(ts, fam, y, int(gap_s * 1e6)):
        lo, hi = ts[ep].min(), ts[ep].max()
        inside |= (ts >= lo) & (ts <= hi)
    return inside & (y == 0)


def calibration_diagnostics(cal_df, test_df, s_cal, s_test, alpha, tz_h=-4, label="fused"):
    yc, yt = cal_df["y"].to_numpy(), test_df["y"].to_numpy()
    bc, bt = s_cal[yc == 0], s_test[yt == 0]
    t = conformal_quantile(bc, 1 - alpha)
    summary = {
        "score": label, "alpha": alpha, "threshold": t,
        "n_calib": len(yc), "calib_attack_frac": yc.mean(), "n_test": len(yt), "test_attack_frac": yt.mean(),
        "n_calib_benign": len(bc),
        "calib_benign_exceed_in_sample": (bc > t).mean(),         # < alpha  => ties at t
        "calib_benign_at_threshold": (bc == t).mean(),            # tie block size
        "calib_benign_ge_threshold": (bc >= t).mean(),
        "test_benign_exceed": (bt > t).mean(),                     # the observed FAR
        "distinct_scores_top1pct_calib_benign": int(len(np.unique(np.sort(bc)[-max(1, len(bc) // 100):]))),
        "calib_benign_q99": np.quantile(bc, 0.99), "test_benign_q99": np.quantile(bt, 0.99),
        "calib_benign_q999": np.quantile(bc, 0.999), "test_benign_q999": np.quantile(bt, 0.999),
        "calib_benign_in_attack_window": in_attack_window(cal_df).sum() / max(len(bc), 1),
        "test_benign_in_attack_window": in_attack_window(test_df).sum() / max(len(bt), 1),
    }
    # per capture day: time range, attack share, benign exceedance against the same threshold
    rows = []
    for name, df, s in (("calib", cal_df, s_cal), ("test", test_df, s_test)):
        d = _day(df["first_ts_us"], tz_h)
        ts = pd.to_datetime(df["first_ts_us"].to_numpy() + int(tz_h * 3600e6), unit="us")
        g = pd.DataFrame({"day": d, "ts": ts, "y": df["y"].to_numpy(), "s": s})
        for day, gg in g.groupby("day"):
            b = gg[gg["y"] == 0]
            rows.append({"set": name, "day": day, "n": len(gg), "attack_frac": gg["y"].mean(),
                         "first": gg["ts"].min().strftime("%H:%M"), "last": gg["ts"].max().strftime("%H:%M"),
                         "n_benign": len(b), "benign_exceed_t": (b["s"] > t).mean() if len(b) else np.nan,
                         "benign_q999": b["s"].quantile(0.999) if len(b) else np.nan})
    per_day = pd.DataFrame(rows).sort_values(["day", "set"])
    return summary, per_day


def to_markdown(summary, per_day, title):
    s = summary
    lines = [f"### {title}", "",
             f"- threshold t = {s['threshold']:.6g} (alpha = {s['alpha']}), from {s['n_calib_benign']:,} calib benign flows",
             f"- observed test FAR = {s['test_benign_exceed']:.5f}; calib in-sample exceedance = "
             f"{s['calib_benign_exceed_in_sample']:.5f}; calib benign exactly at t = {s['calib_benign_at_threshold']:.5f} "
             f"(>= t: {s['calib_benign_ge_threshold']:.5f}); distinct scores in the top 1% of calib benign: "
             f"{s['distinct_scores_top1pct_calib_benign']}",
             f"- benign 99.9% quantile: calib {s['calib_benign_q999']:.4g} vs test {s['test_benign_q999']:.4g}; "
             f"99%: calib {s['calib_benign_q99']:.4g} vs test {s['test_benign_q99']:.4g}",
             f"- attack contamination of the calibration window: {s['calib_attack_frac']:.3f} "
             f"(test {s['test_attack_frac']:.3f}); benign flows inside attack episodes: calib "
             f"{s['calib_benign_in_attack_window']:.3f} vs test {s['test_benign_in_attack_window']:.3f}", "",
             per_day.round(5).to_markdown(index=False), ""]
    return "\n".join(lines)
