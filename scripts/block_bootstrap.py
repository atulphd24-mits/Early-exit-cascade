"""
Milestone 8, item 2: paired block-bootstrap 95% CIs (replaces the Wilcoxon tests).

Reference: cascade, CRC weighted, alpha = 0.1% (headline). Comparators: full-flow LightGBM and
Stage 2 alone (alpha = 0.1%), heuristic cascade 0.99/0.01, cascade union bound (alpha = 0.1%).
Resampling units: attack episodes (attack flows of one family, gaps <= 600 s) and 1-hour blocks of
benign test traffic, each drawn with replacement (2000 resamples). The same draws are applied to
every method and every seed (paired), and each metric is averaged over the 5 seeds inside a draw.
Metrics come from per-block sufficient statistics (TP/FN per episode, FP/TN per hour block, sums of
time-to-detect and packets), so the CI covers sampling of episodes and hours, not of seeds.
Note: the test split has only ~19 attack episodes, so detection-side CIs are coarse.
Writes results/m8_summary/paired_block_bootstrap.csv (one row per metric x comparator).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.simple import full_flow, heuristic_cascade  # noqa: E402
from src.config import load_config  # noqa: E402
from src.eval.m5_eval import build_context, decide, lambdas  # noqa: E402
from src.eval.m6_eval import episode_ids  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402
from src.models.stage2_hybrid import stage2_features  # noqa: E402

ALPHA = 0.001
METHODS = ["cascade crc_weighted", "full_flow_lgbm", "stage2_alone", "heuristic 0.99/0.01", "cascade union"]
REF = METHODS[0]
N_BOOT, N_DAYS = 2000, 5


def decisions(seed):
    cfg = load_config("configs/cic2017_main.yaml")
    cfg["seed"], cfg["name"] = seed, f"cic2017_main/seed{seed}"
    fc = cfg["flows"]
    grace, idle = fc["post_close_grace_s"], fc["idle_timeout_s"]
    ctx = build_context(cfg, lambda *_: None)
    cal, test, split, s2 = ctx["cal"], ctx["test"], ctx["split"], ctx["s2"]
    n_pk = split["test"]["n_pkts"].to_numpy()
    fset = cfg["features"].get("set", "all")
    lam_by, _ = lambdas(ctx, ALPHA)
    out = {}
    for name, method in (("cascade crc_weighted", "crc_weighted"), ("cascade union", "union")):
        a, st, ek, t = decide(ctx, method, lam_by[method])
        out[name] = (a, t, np.where(st == 1, ek, n_pk))
    lc = s2.components(stage2_features(split["calib"], fset))[0]
    lt = s2.components(stage2_features(split["test"], fset))[0]
    out["full_flow_lgbm"] = full_flow(lc, cal["y"], lt, test, ALPHA, seed * 1000 + 701, grace, idle, n_pk)
    out["stage2_alone"] = full_flow(cal["fused"], cal["y"], test["fused"], test, ALPHA, seed * 1000 + 702, grace, idle, n_pk)
    a, t, ek, st = heuristic_cascade(test, 0.99, 0.01, cfg["m7"]["heuristic_stage2"], test["fused"], grace, idle)
    out["heuristic 0.99/0.01"] = (a, t, np.where(st == 1, ek, n_pk))
    return test, out


def block_stats(test, dec):
    """Per-block sufficient statistics: attack blocks = episodes, benign blocks = 1-hour slots."""
    y, first = test["y"], test["first"]
    ep = episode_ids(test)
    hour = (first // 3_600_000_000).astype(np.int64)
    blk = np.where(y == 1, ep, -1 - (hour - hour.min()))            # episodes >= 0, hours < 0
    ids, inv = np.unique(blk, return_inverse=True)
    is_att_block = ids >= 0
    stats = {}
    for name, (alert, t_dec, pk) in dec.items():
        alert = np.asarray(alert, bool)
        ttd = np.where(alert & (y == 1), (t_dec - first) / 1e6, 0.0)
        df = pd.DataFrame({"b": inv, "tp": alert & (y == 1), "fn": ~alert & (y == 1), "fp": alert & (y == 0),
                           "tn": ~alert & (y == 0), "ttd": ttd, "pk": pk, "n": 1})
        g = df.groupby("b").sum()
        # episode time-to-detect: first alert time - episode start (NaN if never detected)
        e = pd.DataFrame({"b": inv, "first": first, "t": np.where(alert & (y == 1), t_dec, np.iinfo(np.int64).max)})
        eg = e.groupby("b").agg(start=("first", "min"), t=("t", "min"))
        ep_ttd = np.where(eg["t"] < np.iinfo(np.int64).max, (eg["t"] - eg["start"]) / 1e6, np.nan)
        stats[name] = {k: g[k].to_numpy(float) for k in ("tp", "fn", "fp", "tn", "ttd", "pk", "n")}
        stats[name]["ep_ttd"] = np.where(is_att_block, ep_ttd, np.nan)
    return stats, is_att_block


def metrics(s, w):
    """Metrics from block sums weighted by bootstrap counts w (shape: resamples x blocks)."""
    tp, fn, fp, tn = (w @ s[k] for k in ("tp", "fn", "fp", "tn"))
    det = tp / np.maximum(tp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    f1 = 2 * prec * det / np.maximum(prec + det, 1e-12)
    den = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    out = {"detection": det, "precision": prec, "f1": f1, "mcc": (tp * tn - fp * fn) / den,
           "false_alerts_per_day": fp / N_DAYS, "ttd_flow_mean_s": (w @ s["ttd"]) / np.maximum(tp, 1),
           "packets_mean": (w @ s["pk"]) / np.maximum(w @ s["n"], 1)}
    ep = s["ep_ttd"]
    med = []
    for row in w:
        v = np.repeat(ep, row.astype(int))
        v = v[~np.isnan(v)]
        med.append(np.median(v) if len(v) else np.nan)
    out["episode_ttd_median_s"] = np.array(med)
    return out


def main():
    rng = np.random.default_rng(0)
    seeds = (42, 1, 2, 3, 4)
    per_seed = []
    test = None
    for s in seeds:
        test, dec = decisions(s)
        per_seed.append(dec)
        print(f"[bootstrap] decisions for seed {s}", flush=True)
    stats = [block_stats(test, d) for d in per_seed]
    is_att = stats[0][1]
    att_idx, ben_idx = np.flatnonzero(is_att), np.flatnonzero(~is_att)
    W = np.zeros((N_BOOT + 1, len(is_att)))
    W[0] = 1.0                                                        # row 0 = the observed data
    for b in range(1, N_BOOT + 1):
        W[b, att_idx] = np.bincount(rng.integers(0, len(att_idx), len(att_idx)), minlength=len(att_idx))
        W[b, ben_idx] = np.bincount(rng.integers(0, len(ben_idx), len(ben_idx)), minlength=len(ben_idx))
    m = {name: {} for name in METHODS}
    for name in METHODS:
        runs = [metrics(st[0][name], W) for st in stats]
        for k in runs[0]:
            m[name][k] = np.nanmean(np.vstack([r[k] for r in runs]), axis=0)   # seed mean inside each draw
    rows = []
    for k in m[REF]:
        for comp in METHODS[1:]:
            diff = m[REF][k] - m[comp][k]
            lo, hi = np.nanpercentile(diff[1:], [2.5, 97.5])
            rows.append({"metric": k, "reference": f"{REF} alpha=0.1%", "comparator": comp,
                         "ref_value": m[REF][k][0], "cmp_value": m[comp][k][0], "diff": diff[0],
                         "ci95_low": lo, "ci95_high": hi, "ci_excludes_zero": bool(lo > 0 or hi < 0),
                         "n_attack_episodes": len(att_idx), "n_benign_hour_blocks": len(ben_idx),
                         "n_resamples": N_BOOT})
    df = pd.DataFrame(rows)
    write_results(df, os.path.join("results", "m8_summary", "paired_block_bootstrap.csv"))
    pd.set_option("display.width", 250)
    print(df.drop(columns=["reference", "n_resamples"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
