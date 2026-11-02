"""
Why does static CRC exceed alpha on average (alpha = 0.1%: realised 0.133%)?  (Milestone 8, item 1)

 a. drift: realised test FAR by time distance to the nearest calibration flow, and per day, next to
    the risk-set (calibration B) in-sample FAR on the same day: if test >> calibration on the same day
    the cause is drift within the day; if both move together it is day-to-day heterogeneity.
 b. correlated flows: CRC assumes exchangeable calibration flows, but benign flows come in bursts
    from the same host pair. Re-calibrate with the risk set de-duplicated to one flow per
    (src, dst) episode (gap <= 600 s) and report flow- and episode-level realised FAR, plus how
    concentrated the false alerts are.
Writes results/m8_summary/crc_diag_*.csv (obj1).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402
from src.conformal.crc import crc_lambda, lambda_star  # noqa: E402
from src.eval.m5_eval import build_context  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402

BUCKETS = [0, 60, 600, 3600, 3 * 3600, 1e12]
LABELS = ["<1 min", "1-10 min", "10-60 min", "1-3 h", ">3 h"]


def pair_episodes(df, gap_s=600):
    """Episode id per flow: same (src, dst) with gaps <= gap_s."""
    d = pd.DataFrame({"k": df["src_ip"].astype(str) + "|" + df["dst_ip"].astype(str), "t": df["first_ts_us"].to_numpy()})
    d = d.sort_values(["k", "t"])
    new = (d["k"] != d["k"].shift()) | (d["t"].diff() > gap_s * 1e6)
    d["ep"] = new.cumsum()
    return d["ep"].reindex(df.index).to_numpy()


def run(seed, alphas, log=print):
    cfg = load_config("configs/cic2017_main.yaml")
    cfg["seed"], cfg["name"] = seed, f"cic2017_main/seed{seed}"
    ctx = build_context(cfg, lambda *_: None)
    test, calB, split = ctx["test"], ctx["calB"], ctx["split"]
    w, w2 = ctx["w"], ctx["w2"]
    tz = int(cfg["splits"].get("tz_offset_h", -4) * 3600e6)
    cdf = split["calib"].reset_index(drop=True)[~ctx["in_A"]].reset_index(drop=True)
    tdf = split["test"].reset_index(drop=True)
    benB, bent = calB["y"] == 0, test["y"] == 0
    lam_B = lambda_star(ctx["P_B"], ctx["D_B"], calB["n_reach"], w, ctx["p2_B"], w2)
    lam_t = lambda_star(ctx["P_A"], ctx["D_test"], test["n_reach"], w, ctx["p2_A"], w2)
    cal_t = np.sort(split["calib"]["first_ts_us"].to_numpy())
    pos = np.searchsorted(cal_t, test["first"])
    near = np.minimum(np.abs(test["first"] - cal_t[np.clip(pos - 1, 0, len(cal_t) - 1)]),
                      np.abs(cal_t[np.clip(pos, 0, len(cal_t) - 1)] - test["first"])) / 1e6
    tday = pd.to_datetime(test["first"] + tz, unit="us").strftime("%m-%d %a").to_numpy()
    cday = pd.to_datetime(calB["first"] + tz, unit="us").strftime("%m-%d %a").to_numpy()
    ep_B = pair_episodes(cdf)
    ep_t = pair_episodes(tdf)
    rng = np.random.default_rng(seed)
    drift_rows, day_rows, dedup_rows = [], [], []
    for a in alphas:
        lam = crc_lambda(lam_B[benB], a)
        alert_t = lam_t <= lam
        bucket = pd.cut(near[bent], BUCKETS, labels=LABELS, right=False)
        g = pd.DataFrame({"b": bucket, "fa": alert_t[bent]}).groupby("b", observed=False)["fa"].agg(["mean", "size"])
        for b, r in g.iterrows():
            drift_rows.append({"seed": seed, "alpha": a, "distance_to_calibration": b, "n_benign": int(r["size"]),
                               "far": r["mean"], "far_over_alpha": r["mean"] / a})
        cal_in = lam_B <= lam
        for d in sorted(set(tday)):
            mt, mc = (tday == d) & bent, (cday == d) & benB
            day_rows.append({"seed": seed, "alpha": a, "day": d, "test_far": alert_t[mt].mean(),
                             "calib_in_sample_far": cal_in[mc].mean() if mc.any() else np.nan,
                             "test_far_over_alpha": alert_t[mt].mean() / a,
                             "median_distance_to_calibration_min": np.median(near[mt]) / 60,
                             "n_test_benign": int(mt.sum()), "n_calib_benign": int(mc.sum())})
        # de-duplicated calibration: one random flow per benign (src, dst) episode
        b_idx = np.flatnonzero(benB)
        pick = pd.Series(b_idx).groupby(ep_B[b_idx]).apply(lambda s: rng.choice(s.to_numpy())).to_numpy()
        lam_dd = crc_lambda(lam_B[pick], a)
        alert_dd = lam_t <= lam_dd
        fa_ep = pd.Series(alert_t[bent]).groupby(ep_t[bent]).any()
        fa_ep_dd = pd.Series(alert_dd[bent]).groupby(ep_t[bent]).any()
        fp_pairs = pd.Series(tdf.loc[bent & alert_t, "src_ip"].astype(str) + "|" + tdf.loc[bent & alert_t, "dst_ip"].astype(str))
        top = fp_pairs.value_counts()
        dedup_rows.append({"seed": seed, "alpha": a, "n_calib_benign_flows": int(benB.sum()),
                           "n_calib_benign_episodes": len(pick), "far_flow": alert_t[bent].mean(),
                           "far_flow_dedup_calibration": alert_dd[bent].mean(),
                           "far_over_alpha_flow": alert_t[bent].mean() / a,
                           "far_over_alpha_flow_dedup_calibration": alert_dd[bent].mean() / a,
                           "far_episode": fa_ep.mean(), "far_episode_dedup_calibration": fa_ep_dd.mean(),
                           "far_over_alpha_episode_dedup_calibration": fa_ep_dd.mean() / a,
                           "false_alert_share_top10_pairs": top.head(10).sum() / max(top.sum(), 1),
                           "n_pairs_with_false_alerts": len(top)})
    return pd.DataFrame(drift_rows), pd.DataFrame(day_rows), pd.DataFrame(dedup_rows)


def main():
    alphas = [0.001, 0.005, 0.01]
    parts = [run(s, alphas) for s in (42, 1, 2, 3, 4)]
    out = os.path.join("results", "m8_summary")
    names = ("crc_diag_drift", "crc_diag_by_day", "crc_diag_dedup")
    for i, name in enumerate(names):
        df = pd.concat([p[i] for p in parts], ignore_index=True)
        write_results(df, os.path.join(out, f"{name}.csv"))
        keys = {"crc_diag_drift": ["alpha", "distance_to_calibration"], "crc_diag_by_day": ["alpha", "day"],
                "crc_diag_dedup": ["alpha"]}[name]
        num = [c for c in df.columns if c not in keys + ["seed"]]
        agg = df.groupby(keys, observed=False)[num].mean()
        pd.set_option("display.width", 250)
        print(f"== {name} (mean over 5 seeds)"); print(agg.round(5).to_string())


if __name__ == "__main__":
    main()
