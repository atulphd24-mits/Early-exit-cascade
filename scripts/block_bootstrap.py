"""
Paired block-bootstrap 95% CIs (replaces the Wilcoxon tests).

  python scripts/block_bootstrap.py [experiment]     (default cic2017_main; main model: cic2017_dedup_notiming_k2)

Methods, at alpha = 0.1% and 1% where they have an alpha:
  cascade crc (static CRC: reference, the Paper 4 headline), cascade crc_rolling (full label feedback, upper bound),
  cascade crc_weighted (secondary), cascade
  union bound, full-flow LightGBM and Stage 2
  alone (alpha-matched), heuristic cascade 0.99/0.01 (no alpha);
  Guida et al. RF (if results/<exp>/seed*/external holds its scores): k = 3, k chosen on validation (max detection;
  smallest k within 0.5 pt), oracle k on test (upper bound), at the alpha-matched threshold on the calibration flows
  (the per-flow scores and conformal seeds of src/eval/external_baselines, so the decisions are the stored ones);
  TRIAGE (refitted per seed on cic2017_main, its full-flow setting; deterministic from the seed and checked against
  the stored external-baseline rows), at its own operating points delta = 0.01 and 5e-4, with / without analyst.
Resampling units: attack episodes (attack flows of one family, gaps <= 600 s) and 1-hour blocks of benign test
traffic, each drawn with replacement (2000 resamples). The same draws are applied to every method and every seed
(paired), and each metric is averaged over the 5 seeds inside a draw. Metrics come from per-block sufficient
statistics (TP/FN per episode, FP/TN per hour block, sums of time-to-detect and packets), so the CI covers sampling
of episodes and hours, not of seeds. The test split has ~19 attack episodes: detection-side CIs are coarse.
Writes results/m8_summary[_<exp>]/paired_block_bootstrap.csv (difference reference - comparator, per alpha) and
block_bootstrap_values.csv (every method's own value and CI).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.simple import conformal_alert, full_flow, heuristic_cascade  # noqa: E402
from src.config import load_config  # noqa: E402
from src.eval.external_baselines import _decision_times, select_k, triage  # noqa: E402
from src.eval.m5_eval import build_context, decide, lambdas  # noqa: E402
from src.eval.m6_eval import episode_ids  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402
from src.eval.stage2_eval import load_all  # noqa: E402
from src.models.stage2_hybrid import stage2_features  # noqa: E402

ALPHAS = (0.001, 0.01)
SEEDS = (42, 1, 2, 3, 4)
REF = "cascade crc"                  # Paper 4 headline: static CRC; crc_rolling = full label feedback (upper bound)
N_BOOT, N_DAYS = 2000, 5
TRIAGE_EXP = "cic2017_main"
GUIDA_RULES = {"k chosen on validation: max detection": "Guida, k on validation (max detection)",
               "k chosen on validation: smallest k within 0.5 pt of best": "Guida, k on validation (smallest k within 0.5 pt)",
               "oracle k on test (upper bound)": "Guida, oracle k on test (upper bound)"}


def _cfg(exp, seed):
    cfg = load_config(f"configs/{exp}.yaml")
    cfg["seed"], cfg["name"] = seed, f"{exp}/seed{seed}"
    return cfg


def decisions(exp, seed, log=print):
    """{(method, alpha or nan): (alert, decision time us, packets)} for every test flow; alpha = nan if none."""
    cfg = _cfg(exp, seed)
    fc = cfg["flows"]
    grace, idle = fc["post_close_grace_s"], fc["idle_timeout_s"]
    ctx = build_context(cfg, lambda *_: None)
    cal, test, split, s2 = ctx["cal"], ctx["test"], ctx["split"], ctx["s2"]
    n_pk = split["test"]["n_pkts"].to_numpy()
    fset = cfg["features"].get("set", "all")
    lc = s2.components(stage2_features(split["calib"], fset))[0]
    lt = s2.components(stage2_features(split["test"], fset))[0]
    out = {}
    for a in ALPHAS:
        lam_by, _ = lambdas(ctx, a)
        for name, method in ((REF, "crc"), ("cascade crc_rolling", "crc_rolling"), ("cascade crc_weighted", "crc_weighted"),
                             ("cascade union", "union")):
            al, st, ek, t = decide(ctx, method, lam_by[method])
            out[(name, a)] = (al, t, np.where(st == 1, ek, n_pk))
        out[("full_flow_lgbm", a)] = full_flow(lc, cal["y"], lt, test, a, seed * 1000 + 701, grace, idle, n_pk)
        out[("stage2_alone", a)] = full_flow(cal["fused"], cal["y"], test["fused"], test, a, seed * 1000 + 702,
                                             grace, idle, n_pk)
    al, t, ek, st = heuristic_cascade(test, 0.99, 0.01, cfg["m7"]["heuristic_stage2"], test["fused"], grace, idle)
    out[("heuristic 0.99/0.01", np.nan)] = (al, t, np.where(st == 1, ek, n_pk))

    # Guida et al.: stored per-flow scores, alpha-matched conformal threshold with the stored seeds
    base = os.path.join(cfg["paths"]["results"], cfg["name"], "external")
    if os.path.exists(os.path.join(base, "guida_scores_k3.npz")):
        ext = read_results(os.path.join(base, "external_baselines.csv"))
        ext = ext[ext["baseline"] == "guida_rf"]
        chosen = select_k(ext[~ext["variant"].astype(str).str.startswith(("k chosen", "oracle"))])
        d = {"n_pkts": n_pk, "first": test["first"], "last": test["last"], "end": test["end"], "t": test["t"]}
        for a in ALPHAS:
            ks = {"Guida k=3": 3}
            for rule, name in GUIDA_RULES.items():
                ks[name] = int(chosen[(chosen["variant"] == rule) & np.isclose(chosen["alpha"], a)]["chosen_k"].iloc[0])
            for name, k in ks.items():
                z = np.load(os.path.join(base, f"guida_scores_k{k}.npz"))
                assert len(z["test"]) == len(test["y"]) and len(z["calib"]) == len(cal["y"])
                al = conformal_alert(z["calib"], cal["y"], z["test"], a, seed * 1000 + 810 + k)
                out[(name, a)] = (al, _decision_times(d, k, fc["k_max"], grace, idle), np.minimum(k, n_pk))
                ref = ext[(ext["split"] == "test") & (ext["variant"] == f"k={k}") & np.isclose(ext["alpha"], a)]
                assert np.isclose(al[test["y"] == 1].mean(), ref["detection"].iloc[0]), f"Guida k={k} not reproduced"

    # TRIAGE: refit on its own experiment (full-flow), same test flows required
    tcfg = _cfg(TRIAGE_EXP, seed)
    tsplit = load_all(tcfg)
    tt = tsplit["test"]
    assert len(tt) == len(test["y"]) and np.array_equal(tt["y"].to_numpy(), test["y"]) and \
        np.array_equal(tt["first_ts_us"].to_numpy(np.int64), test["first"]), "TRIAGE test flows differ"
    rows, dec = triage(tsplit, tcfg, log=lambda *_: None, return_decisions=True)
    stored = read_results(os.path.join(tcfg["paths"]["results"], tcfg["name"], "external", "external_baselines.csv"))
    stored = stored[stored["baseline"] == "triage"].set_index("variant")
    for r in rows:
        assert np.isclose(r["detection"], stored.loc[r["variant"], "detection"]) and \
            np.isclose(r["far"], stored.loc[r["variant"], "far"]), f"TRIAGE {r['variant']} not reproduced"
    for name, v in dec.items():
        out[(name, np.nan)] = v
    log(f"[bootstrap] {exp} seed {seed}: {len(out)} method / alpha decisions (Guida and TRIAGE reproduced)")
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
    for key, (alert, t_dec, pk) in dec.items():
        alert = np.asarray(alert, bool)
        ttd = np.where(alert & (y == 1), (t_dec - first) / 1e6, 0.0)
        df = pd.DataFrame({"b": inv, "tp": alert & (y == 1), "fn": ~alert & (y == 1), "fp": alert & (y == 0),
                           "tn": ~alert & (y == 0), "ttd": ttd, "pk": pk, "n": 1})
        g = df.groupby("b").sum()
        e = pd.DataFrame({"b": inv, "first": first, "t": np.where(alert & (y == 1), t_dec, np.iinfo(np.int64).max)})
        eg = e.groupby("b").agg(start=("first", "min"), t=("t", "min"))
        ep_ttd = np.where(eg["t"] < np.iinfo(np.int64).max, (eg["t"] - eg["start"]) / 1e6, np.nan)
        stats[key] = {k: g[k].to_numpy(float) for k in ("tp", "fn", "fp", "tn", "ttd", "pk", "n")}
        stats[key]["ep_ttd"] = np.where(is_att_block, ep_ttd, np.nan)
        stats[key]["ep_hit"] = (is_att_block & (g["tp"].to_numpy() > 0)).astype(float)
    return stats, is_att_block


def metrics(s, w, alpha, is_att):
    """Metrics from block sums weighted by bootstrap counts w (shape: resamples x blocks)."""
    tp, fn, fp, tn = (w @ s[k] for k in ("tp", "fn", "fp", "tn"))
    det = tp / np.maximum(tp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    far = fp / np.maximum(fp + tn, 1)
    f1 = 2 * prec * det / np.maximum(prec + det, 1e-12)
    den = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    out = {"detection": det, "far": far, "far_over_alpha": far / alpha if np.isfinite(alpha) else far * np.nan,
           "precision": prec, "f1": f1, "mcc": (tp * tn - fp * fn) / den,
           "false_alerts_per_day": fp / N_DAYS, "ttd_flow_mean_s": (w @ s["ttd"]) / np.maximum(tp, 1),
           "packets_mean": (w @ s["pk"]) / np.maximum(w @ s["n"], 1),
           "episode_detection": (w @ s["ep_hit"]) / np.maximum(w @ is_att.astype(float), 1)}
    ep = s["ep_ttd"]
    med = []
    for row in w:
        v = np.repeat(ep, row.astype(int))
        v = v[~np.isnan(v)]
        med.append(np.median(v) if len(v) else np.nan)
    out["episode_ttd_median_s"] = np.array(med)
    return out


def main(exp="cic2017_main"):
    rng = np.random.default_rng(0)
    per_seed, test = [], None
    for s in SEEDS:
        test, dec = decisions(exp, s)
        per_seed.append(dec)
    stats = [block_stats(test, d) for d in per_seed]
    is_att = stats[0][1]
    att_idx, ben_idx = np.flatnonzero(is_att), np.flatnonzero(~is_att)
    W = np.zeros((N_BOOT + 1, len(is_att)))
    W[0] = 1.0                                                        # row 0 = the observed data
    for b in range(1, N_BOOT + 1):
        W[b, att_idx] = np.bincount(rng.integers(0, len(att_idx), len(att_idx)), minlength=len(att_idx))
        W[b, ben_idx] = np.bincount(rng.integers(0, len(ben_idx), len(ben_idx)), minlength=len(ben_idx))
    keys = list(per_seed[0])
    m = {}
    for key in keys:
        runs = [metrics(st[0][key], W, key[1], is_att) for st in stats]
        m[key] = {k: np.nanmean(np.vstack([r[k] for r in runs]), axis=0) for k in runs[0]}   # seed mean per draw
        print(f"[bootstrap] {key[0]} alpha={key[1]} done", flush=True)
    common = {"n_attack_episodes": len(att_idx), "n_benign_hour_blocks": len(ben_idx), "n_resamples": N_BOOT}
    vals, rows = [], []
    for key in keys:
        for k, v in m[key].items():
            lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
            vals.append({"method": key[0], "alpha": key[1], "metric": k, "value": v[0], "ci95_low": lo, "ci95_high": hi,
                         **common})
    for a in ALPHAS:
        ref = m[(REF, a)]
        for key in keys:
            if key[0] == REF or not (np.isnan(key[1]) or np.isclose(key[1], a)):
                continue
            for k in ref:
                diff = ref[k] - m[key][k]
                lo, hi = np.nanpercentile(diff[1:], [2.5, 97.5])
                rows.append({"metric": k, "reference": f"{REF} alpha={a:g}", "alpha": a, "comparator": key[0],
                             "comparator_alpha": key[1], "ref_value": ref[k][0], "cmp_value": m[key][k][0],
                             "diff": diff[0], "ci95_low": lo, "ci95_high": hi,
                             "ci_excludes_zero": bool(lo > 0 or hi < 0), **common})
    out = os.path.join("results", "m8_summary" if exp == "cic2017_main" else f"m8_summary_{exp}")
    write_results(pd.DataFrame(rows), os.path.join(out, "paired_block_bootstrap.csv"))
    write_results(pd.DataFrame(vals), os.path.join(out, "block_bootstrap_values.csv"))
    pd.set_option("display.width", 250)
    v = pd.DataFrame(vals)
    print(v[v["metric"].isin(["detection", "far_over_alpha", "false_alerts_per_day", "episode_detection",
                              "episode_ttd_median_s"])].round(4).to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(*sys.argv[1:])
