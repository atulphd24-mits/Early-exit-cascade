"""
Milestone 5: cascade-wide false-alarm control, union bound vs CRC vs drift-aware CRC.

All methods share one decision rule (src/conformal/crc.py): alert at Stage 1 exit k if
p_k <= lambda * w_k, at Stage 2 if p_2 <= lambda * w_2; dismiss at k by the fixed delta_k rule.
p-values are smoothed conformal p-values against benign reference scores (seeded).

  union         lambda = alpha; reference = all calibration flows
  crc           calibration split at random into a reference half A (p-values) and a risk half B;
                lambda = CRC quantile of lam* over benign B flows
  crc_rolling   lambda refit every refit_s from the `window` most recent benign flows whose labels
                have arrived (B flows + test flows, label time = flow end + label_delay)
  crc_weighted  same pool, weights halve every half_life_s (weighted CRC); if the decayed weight
                mass is too small for the bound (after an overnight gap), it falls back to the
                crc_rolling lambda for that window instead of never alerting

Decision times use traffic time: the packet at which Stage 1 exits, or for escalated flows the
moment their end is detected (FIN/RST + post-close grace, last packet + idle timeout). CPU time per
decision is measured separately by the timed replay (src/cascade/replay.py) and is microseconds.
"""

import os

import numpy as np
import pandas as pd

from src.conformal.allocation import allocate
from src.conformal.crc import cascade_decide, crc_lambda, lambda_star, weighted_crc_lambda
from src.conformal.split import DISMISS, ClassConditionalConformal, _smoothed_pvalue
from src.data.splits import _episodes
from src.eval.stage2_eval import load_all
from src.models.stage1_lgbm import PrefixData, Stage1
from src.models.stage2_hybrid import Stage2, stage2_features
from src.eval.objectives import write_results

METHODS = ("union", "crc", "crc_rolling", "crc_weighted")


def build_scores(cfg, s1, s2, split):
    """Stage 1 score matrix, Stage 2 fused score and flow metadata for calib and test."""
    k_max, fc = cfg["flows"]["k_max"], cfg["features"]
    fset = fc.get("set", "all")
    out = {}
    for s in ("calib", "test"):
        df = split[s]
        pdat = PrefixData(df, k_max, fc["use_dst_port"], fc.get("drop", []), fset)
        S = np.full((len(df), k_max), np.nan)
        for k in range(1, k_max + 1):
            X, idx = pdat.at(k)
            S[idx, k - 1] = s1.predict(k, X)
        out[s] = {"S": S, "fused": s2.score(stage2_features(df, fset)), "y": df["y"].to_numpy(),
                  "family": df["family"].to_numpy(), "first": df["first_ts_us"].to_numpy(np.int64),
                  "last": df["last_ts_us"].to_numpy(np.int64), "end": df["end_reason"].to_numpy(),
                  "t": pdat.arrays["t"], "n_reach": np.minimum(df["n_pkts"].to_numpy(), k_max)}
    return out


def dismiss_matrix(cfg, cal, test_like, seed):
    """Fixed dismiss rule per exit (attack-side conformal at delta_k), fitted on all calib flows."""
    k_max, cc = cfg["flows"]["k_max"], cfg["conformal"]
    d_k, _ = allocate(cc["delta"], k_max, cc["allocation"], 0.0)
    D = np.zeros(test_like["S"].shape, bool)
    for k in range(k_max):
        mc, mt = ~np.isnan(cal["S"][:, k]), ~np.isnan(test_like["S"][:, k])
        conf = ClassConditionalConformal("random", seed + k).fit(cal["S"][mc, k], cal["y"][mc], 0.0, d_k[k + 1])
        D[mt, k] = conf.decide(test_like["S"][mt, k]) == DISMISS
    return D


def pvalues(ref, ref_mask, target, seed):
    """Alert-side smoothed p-values of target scores against benign reference flows (per exit + Stage 2)."""
    rng = np.random.default_rng(seed)
    ben = ref_mask & (ref["y"] == 0)
    K = target["S"].shape[1]
    P = np.full(target["S"].shape, np.nan)
    for k in range(K):
        r = np.sort(ref["S"][ben & ~np.isnan(ref["S"][:, k]), k])
        m = ~np.isnan(target["S"][:, k])
        P[m, k] = _smoothed_pvalue(r, target["S"][m, k], rng)
    p2 = _smoothed_pvalue(np.sort(ref["fused"][ben]), target["fused"], rng)
    return P, p2


def _subset(d, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v) for k, v in d.items()}


def decision_times(d, stage, exit_k, grace_s, idle_s):
    """Traffic time of each flow's decision (us)."""
    rows = np.arange(len(stage))
    t_exit = d["first"] + d["t"][rows, np.clip(exit_k - 1, 0, d["t"].shape[1] - 1)].astype(np.int64)
    end_delay = np.select([np.isin(d["end"], ["fin", "rst"]), d["end"] == "idle"],
                          [int(grace_s * 1e6), int(idle_s * 1e6)], 0)
    return np.where(stage == 1, t_exit, d["last"] + end_delay)


def episode_ttd(d, alert, t_dec, gap_s=600):
    """Per attack episode (one family, gaps <= gap_s): first decision time of an alerted flow minus the
    first packet of the episode. Undetected episodes get NaN."""
    att = d["y"] == 1
    rows = []
    for _, ep in _episodes(d["first"], d["family"], d["y"], int(gap_s * 1e6)):
        start = d["first"][ep].min()
        hit = ep[alert[ep]]
        rows.append({"family": d["family"][ep[0]], "n_flows": len(ep),
                     "ttd_s": (t_dec[hit].min() - start) / 1e6 if len(hit) else np.nan})
    return pd.DataFrame(rows)


def build_context(cfg, log=print):
    """Everything the decision rule needs for one experiment / seed: scores, p-values against the
    union-bound and CRC references, the fixed dismiss rule, and the lam* pool for drift-aware CRC."""
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    m5, cc, fc = cfg["m5"], cfg["conformal"], cfg["flows"]
    k_max, seed = fc["k_max"], cfg["seed"]
    share = cc["alpha_stage2_share"]
    split = load_all(cfg)
    s1 = Stage1.load(os.path.join(res, "stage1", "models", "per_k"))
    s2 = Stage2.load(os.path.join(res, "stage2", "model"), score=cfg["stage2"].get("score", "fused"))
    sc = build_scores(cfg, s1, s2, split)
    cal, test = sc["calib"], sc["test"]
    log(f"[m5] scores built: calib {len(cal['y']):,}, test {len(test['y']):,}")

    D_test = dismiss_matrix(cfg, cal, test, seed * 1000 + 100)
    rng = np.random.default_rng(seed * 1000 + 7)
    in_A = rng.random(len(cal["y"])) < m5["ref_fraction"]
    calB = _subset(cal, ~in_A)
    D_B = dismiss_matrix(cfg, cal, calB, seed * 1000 + 200)
    P_full, p2_full = pvalues(cal, np.ones(len(cal["y"]), bool), test, seed * 1000 + 300)
    P_A, p2_A = pvalues(cal, in_A, test, seed * 1000 + 400)
    P_B, p2_B = pvalues(cal, in_A, calB, seed * 1000 + 500)

    w, w2 = np.full(k_max, (1 - share) / k_max), share
    benB = calB["y"] == 0
    lam_B = lambda_star(P_B[benB], D_B[benB], calB["n_reach"][benB], w, p2_B[benB], w2)
    ben_t = test["y"] == 0
    lam_t = lambda_star(P_A[ben_t], D_test[ben_t], test["n_reach"][ben_t], w, p2_A[ben_t], w2)
    delay = int(cc["label_delay_s"] * 1e6)
    pool_lam = np.r_[lam_B, lam_t]
    pool_time = np.r_[calB["last"][benB], test["last"][ben_t]] + delay
    order = np.argsort(pool_time, kind="stable")
    step = int(m5["refit_s"] * 1e6)
    win = (test["first"] - test["first"].min()) // step
    return {"cfg": cfg, "split": split, "s1": s1, "s2": s2, "cal": cal, "test": test, "D_test": D_test,
            "P_full": P_full, "p2_full": p2_full, "P_A": P_A, "p2_A": p2_A, "lam_B": lam_B, "in_A": in_A,
            "P_B": P_B, "p2_B": p2_B, "D_B": D_B, "calB": calB,
            "pool_lam": pool_lam[order], "pool_time": pool_time[order], "w": w, "w2": w2,
            "win": win, "win_start": test["first"].min() + np.unique(win) * step}


def lambdas(ctx, alpha):
    """lambda per test flow for every method at this alpha, plus the drift-aware refit trace."""
    m5 = ctx["cfg"]["m5"]
    n = len(ctx["test"]["y"])
    half_life = m5["half_life_s"] * 1e6
    roll, wtd, trace = np.empty(n), np.empty(n), []
    for wi, t0 in zip(np.unique(ctx["win"]), ctx["win_start"]):
        n_av = np.searchsorted(ctx["pool_time"], t0, side="right")
        lo = max(0, n_av - m5["window"])
        l_roll = crc_lambda(ctx["pool_lam"][lo:n_av], alpha)
        ages = (t0 - ctx["pool_time"][:n_av]) / half_life
        l_w = weighted_crc_lambda(ctx["pool_lam"][:n_av], np.exp2(-ages), alpha)
        # After a long traffic gap (e.g. overnight) every label is old, the decayed weight mass is too
        # small for the bound and weighted CRC returns -inf (no alerts at all). Fall back to the
        # rolling window (most recent labels, unweighted) in that case; the trace records it.
        fallback = not np.isfinite(l_w) and np.isfinite(l_roll)
        if fallback:
            l_w = l_roll
        sel = ctx["win"] == wi
        roll[sel], wtd[sel] = l_roll, l_w
        trace.append({"alpha": alpha, "window_start_us": int(t0), "crc_rolling": l_roll, "crc_weighted": l_w,
                      "weighted_fallback": bool(fallback), "n_available": int(n_av)})
    lam = {"union": alpha, "crc": crc_lambda(ctx["lam_B"], alpha), "crc_rolling": roll, "crc_weighted": wtd}
    return lam, trace


def decide(ctx, method, lam):
    """(alert, stage, exit_k, decision time in us) for every test flow."""
    fc, test = ctx["cfg"]["flows"], ctx["test"]
    P, p2 = (ctx["P_full"], ctx["p2_full"]) if method == "union" else (ctx["P_A"], ctx["p2_A"])
    alert, stage, exit_k = cascade_decide(P, ctx["D_test"], test["n_reach"], ctx["w"], lam, p2, ctx["w2"])
    t_dec = decision_times(test, stage, exit_k, fc["post_close_grace_s"], fc["idle_timeout_s"])
    return alert, stage, exit_k, t_dec


def _finite(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)] if np.isfinite(x).any() else np.array([np.nan])


def matched_far_curve(ctx, n_days, alphas, methods=("union", "crc", "crc_rolling", "crc_weighted")):
    """Observed false alerts / day and detection over a fine alpha grid, so methods can be compared
    at equal OBSERVED false alerts per day rather than at equal alpha (Milestone 6 review)."""
    y = ctx["test"]["y"]
    rows = []
    for a in alphas:
        lam_by, _ = lambdas(ctx, float(a))
        for method in methods:
            alert, _, _, _ = decide(ctx, method, lam_by[method])
            rows.append({"method": method, "alpha": float(a), "far": alert[y == 0].mean(),
                         "false_alerts_per_day": alert[y == 0].sum() / n_days, "detection": alert[y == 1].mean()})
    return pd.DataFrame(rows)


def run_m5(cfg, log=print):
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    out = os.path.join(res, "m5")
    os.makedirs(out, exist_ok=True)
    m5 = cfg["m5"]
    tz = int(cfg["splits"].get("tz_offset_h", -4) * 3600e6)
    ctx = build_context(cfg, log)
    test = ctx["test"]
    day = pd.to_datetime(test["first"] + tz, unit="us").strftime("%m-%d %a").to_numpy()

    n_days = len(np.unique(day))
    win_day = pd.to_datetime(ctx["win_start"] + tz, unit="us").strftime("%m-%d %a").to_numpy()

    rows, fam_rows, ep_rows, lam_trace = [], [], [], []
    for alpha in m5["alphas"]:
        lam_by, trace = lambdas(ctx, alpha)
        lam_trace += trace
        fb = np.array([t["weighted_fallback"] for t in trace])   # one entry per refit window
        for method in METHODS:
            lam = lam_by[method]
            alert, stage, exit_k, t_dec = decide(ctx, method, lam)
            y = test["y"]
            ttd = (t_dec - test["first"])[(y == 1) & alert] / 1e6
            base = {"method": method, "alpha": alpha}
            for d_name in ["all", *sorted(np.unique(day))]:
                m = np.ones(len(y), bool) if d_name == "all" else day == d_name
                b, a = m & (y == 0), m & (y == 1)
                fallback = (np.nan if method != "crc_weighted" else
                            fb.sum() / n_days if d_name == "all" else float(fb[win_day == d_name].sum()))
                rows.append({**base, "day": d_name, "n_benign": int(b.sum()), "false_alarms": int(alert[b].sum()),
                             "false_alerts_per_day": alert[b].sum() / (n_days if d_name == "all" else 1),
                             "weighted_fallback_windows_per_day": fallback,
                             "far": alert[b].mean() if b.any() else np.nan,
                             "detection": alert[a].mean() if a.any() else np.nan,
                             "escalation": (stage[m] == 2).mean(),
                             "stage1_mean_packets": exit_k[m & (stage == 1)].mean(),
                             "ttd_flow_median_s": np.median(ttd) if d_name == "all" and len(ttd) else np.nan,
                             "ttd_flow_p90_s": np.percentile(ttd, 90) if d_name == "all" and len(ttd) else np.nan,
                             "lambda_mean": float(np.mean(_finite(np.broadcast_to(lam, y.shape)[m])))})
            pf = pd.Series(alert[y == 1]).groupby(test["family"][y == 1]).mean()
            fam_rows += [{**base, "family": f, "detection": v} for f, v in pf.items()]
            ep = episode_ttd(test, alert, t_dec)
            ep_rows += [{**base, **r} for r in ep.to_dict("records")]
        log(f"[m5] alpha={alpha}: " + ", ".join(
            f"{r['method']} FAR/a={r['far'] / alpha:.3f} DR={r['detection']:.4f}"
            for r in rows if r["alpha"] == alpha and r["day"] == "all"))

    far_curve = matched_far_curve(ctx, n_days, m5.get("curve_alphas", np.geomspace(1e-4, 0.1, 31)))
    write_results(far_curve, os.path.join(out, "far_curve.csv"))

    grid = pd.DataFrame(rows)
    grid["far_over_alpha"] = grid["far"] / grid["alpha"]
    write_results(grid, os.path.join(out, "grid.csv"))
    write_results(pd.DataFrame(fam_rows), os.path.join(out, "per_family.csv"))
    write_results(pd.DataFrame(ep_rows), os.path.join(out, "episodes.csv"))
    write_results(pd.DataFrame(lam_trace), os.path.join(out, "lambda_trace.csv"))
    pd.set_option("display.width", 220)
    log(grid[grid["day"] == "all"][["method", "alpha", "far", "far_over_alpha", "detection", "escalation",
                                    "stage1_mean_packets", "ttd_flow_median_s"]].round(5).to_string(index=False))
    return grid
