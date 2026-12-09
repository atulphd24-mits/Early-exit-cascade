"""
Milestone 7: baselines and ablations on the same test flows, metrics and decision-time rules as the
cascade. Thresholded baselines get a conformal threshold at the same alpha (randomised ties).

  ours        cascade with union bound / CRC rolling / CRC weighted (src/eval/m5_eval.py)
  full_flow   full-flow LightGBM (Stage 2's LightGBM alone) and Stage 2 alone (fused hybrid), at flow end
  fixed_k     Stage 1 model at packet k = 3, 5, 10 (shorter flows at their last packet)
  heuristic   cascade with confidence thresholds (alert p >= hi, dismiss p <= lo), no conformal control
  deep        GPU baselines from src/baselines/deep (skipped unless implemented and a GPU is present)
(The "cascade without correlation" ablation is Milestone 6's window = 0 row.)

obj1: detection, precision, F1, MCC, FPR, false alarms per 10k benign / per day, episode detection.
obj2: time-to-detect (flow, episode), packets used, CPU per flow on one thread, throughput.
CPU per flow is built from micro-benchmarked parts (one thread): incremental feature update per
packet, feature read-out + Stage 1 model call + conformal decision per scored packet, Stage 2 call.
Every method pays the per-packet update for each packet it observes: the cascade until it exits,
fixed-k until packet k, full-flow detectors for the whole flow.
"""

import os
import time

import numpy as np
import pandas as pd

from src.baselines import deep
from src.baselines.simple import end_time, fixed_k, full_flow, heuristic_cascade
from src.cascade.incremental import FlowFeatures
from src.conformal.split import _smoothed_pvalue
from src.eval.m5_eval import build_context, decide, lambdas
from src.eval.m6_eval import episode_ids
from src.eval.objectives import write_results
from src.eval.timing_env import provisional_columns
from src.models.stage1_lgbm import PrefixData
from src.models.stage2_hybrid import stage2_features


def classification_metrics(alert, y):
    tp = int((alert & (y == 1)).sum()); fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum()); tn = int((~alert & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "detection": rec, "precision": prec, "f1": f1, "mcc": mcc,
            "fpr": fpr, "false_alarms_per_10k_benign": 1e4 * fpr}


def response_metrics(alert, y, t_dec, first, packets, ep):
    hit = alert & (y == 1)
    ttd = (t_dec - first)[hit] / 1e6
    e = pd.DataFrame({"ep": ep, "hit": hit, "t": np.where(hit, t_dec, np.iinfo(np.int64).max), "first": first})
    e = e[e["ep"] >= 0].groupby("ep").agg(start=("first", "min"), t=("t", "min"), hit=("hit", "any"))
    ep_ttd = (e.loc[e["hit"], "t"] - e.loc[e["hit"], "start"]) / 1e6
    return {"ttd_flow_median_s": float(np.median(ttd)) if len(ttd) else np.nan,
            "ttd_flow_p90_s": float(np.percentile(ttd, 90)) if len(ttd) else np.nan,
            "episode_detection": float(e["hit"].mean()), "episode_ttd_median_s": float(ep_ttd.median()),
            "episode_ttd_max_s": float(ep_ttd.max()), "packets_mean": float(np.mean(packets)),
            "packets_mean_attack": float(np.mean(packets[y == 1]))}


def micro_costs(ctx, cfg, n=1500, seed=0):
    """One-thread costs (us): per-packet feature update, per-scored-packet read-out + model + decision,
    Stage 2 calls. Medians over sampled flows to resist scheduler noise."""
    s1, s2, split = ctx["s1"], ctx["s2"], ctx["split"]
    df = split["test"]
    k_max = cfg["flows"]["k_max"]
    arr = PrefixData(df, k_max, cfg["features"]["use_dst_port"], cfg["features"].get("drop", []),
                     cfg["features"].get("set", "all")).arrays
    cols = {k: s1.booster(k).feature_name() for k in range(1, k_max + 1)}   # per k: sets may differ by k
    proto = df["proto"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(df), size=min(n, len(df)), replace=False)
    add_t, score_t = [], {k: [] for k in range(1, k_max + 1)}
    ref = np.sort(ctx["cal"]["S"][ctx["cal"]["y"] == 0, 0])
    u = rng.random(1)
    fields = ("t", "size", "pay", "dir", "flags", "hdr", "win")
    n_pk = df["n_pkts"].to_numpy()
    for i in rows:
        st = FlowFeatures(cols, proto[i], k_max)
        for k in range(1, min(n_pk[i], k_max) + 1):
            t0 = time.perf_counter_ns()
            st.add(*(arr[f][i, k - 1] for f in fields))
            t1 = time.perf_counter_ns()
            x = st.vector()[None, :]
            s = s1.predict(k, x, num_threads=1)[0]
            _smoothed_pvalue(ref, np.array([s]), np.random.default_rng(int(u[0] * 1e6)))
            t2 = time.perf_counter_ns()
            add_t.append(t1 - t0)
            score_t[k].append(t2 - t1)
    X2 = stage2_features(df.iloc[rows], cfg["features"].get("set", "all")).to_numpy(np.float32)
    lgbm_t, s2_t = [], []
    for j in range(len(rows)):
        t0 = time.perf_counter_ns()
        s2.lgbm.predict(X2[j:j + 1], num_iteration=s2.lgbm.best_iteration, num_threads=1)
        t1 = time.perf_counter_ns()
        s2.score(X2[j:j + 1], num_threads=1)
        t2 = time.perf_counter_ns()
        lgbm_t.append(t1 - t0)
        s2_t.append(t2 - t1)
    med = lambda v: float(np.median(v)) / 1e3 if len(v) else np.nan
    score_k = np.array([med(score_t[k]) if score_t[k] else np.nan for k in range(1, k_max + 1)])
    score_k = pd.Series(score_k).ffill().bfill().to_numpy()
    return {"add_us": med(add_t), "score_us_by_k": score_k, "full_flow_lgbm_us": med(lgbm_t), "stage2_us": med(s2_t)}


def cascade_cpu(cost, stage, exit_k):
    """CPU (us) per flow of the cascade: per-packet feature updates + a scored exit per packet + Stage 2."""
    cum = np.r_[0, np.cumsum(cost["score_us_by_k"])]
    return exit_k * cost["add_us"] + cum[exit_k] + np.where(stage == 2, cost["stage2_us"], 0.0)


def full_flow_cpu(cost, n_pkts, model_us):
    """A full-flow detector also updates its flow statistics on every packet of the flow (the flow
    meter's work, same per-packet cost as the cascade's), then makes one model call at flow end."""
    return np.asarray(n_pkts) * cost["add_us"] + model_us


def fixed_k_cpu(cost, kk):
    return kk * cost["add_us"] + cost["score_us_by_k"][kk - 1]


def run_m7(cfg, log=print):
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    out = os.path.join(res, "m7")
    os.makedirs(out, exist_ok=True)
    m7, fc = cfg["m7"], cfg["flows"]
    grace, idle = fc["post_close_grace_s"], fc["idle_timeout_s"]
    ctx = build_context(cfg, log)
    cal, test, split, s2 = ctx["cal"], ctx["test"], ctx["split"], ctx["s2"]
    y, n_pk = test["y"], split["test"]["n_pkts"].to_numpy()
    ep = episode_ids(test)
    fset = cfg["features"].get("set", "all")
    lgbm_cal = s2.components(stage2_features(split["calib"], fset))[0]
    lgbm_test = s2.components(stage2_features(split["test"], fset))[0]
    cost = micro_costs(ctx, cfg, seed=cfg["seed"])
    log(f"[m7] costs (us): add {cost['add_us']:.1f}, score k=1 {cost['score_us_by_k'][0]:.1f}, "
        f"full-flow LightGBM {cost['full_flow_lgbm_us']:.1f}, Stage 2 {cost['stage2_us']:.1f}")

    rows = []
    tz = int(cfg["splits"].get("tz_offset_h", -4) * 3600e6)
    day = pd.to_datetime(test["first"] + tz, unit="us").strftime("%m-%d %a").to_numpy()
    days = sorted(np.unique(day))

    def record(name, variant, alpha, alert, t_dec, packets, cpu_us, stage=None):
        """One row for all test days plus one per capture day (for paired tests and per-day FAR)."""
        cpu_us = np.broadcast_to(np.asarray(cpu_us, dtype=float), y.shape)
        for d in ["all", *days]:
            m = np.ones(len(y), bool) if d == "all" else day == d
            r = {"baseline": name, "variant": variant, "alpha": alpha, "day": d,
                 **classification_metrics(alert[m], y[m]),
                 **response_metrics(alert[m], y[m], t_dec[m], test["first"][m], np.asarray(packets)[m], ep[m]),
                 "false_alerts_per_day": int((alert[m] & (y[m] == 0)).sum()) / (m7["test_days"] if d == "all" else 1),
                 "cpu_us_per_flow_mean": float(np.mean(cpu_us[m])),
                 "throughput_flows_per_s": 1e6 / float(np.mean(cpu_us[m])),
                 "exit_stage1_fraction": float((stage[m] == 1).mean()) if stage is not None else np.nan}
            rows.append(r)

    for alpha in m7["alphas"]:
        lam_by, _ = lambdas(ctx, alpha)
        for method in ("union", "crc", "crc_rolling", "crc_weighted"):
            alert, stage, exit_k, t_dec = decide(ctx, method, lam_by[method])
            packets = np.where(stage == 1, exit_k, n_pk)
            record("cascade", method, alpha, alert, t_dec, packets, cascade_cpu(cost, stage, exit_k), stage)
        a, t, p = full_flow(lgbm_cal, cal["y"], lgbm_test, test, alpha, cfg["seed"] * 1000 + 701, grace, idle, n_pk)
        record("full_flow_lgbm", "-", alpha, a, t, p, full_flow_cpu(cost, n_pk, cost["full_flow_lgbm_us"]))
        a, t, p = full_flow(cal["fused"], cal["y"], test["fused"], test, alpha, cfg["seed"] * 1000 + 702, grace, idle, n_pk)
        record("stage2_alone", "-", alpha, a, t, p, full_flow_cpu(cost, n_pk, cost["stage2_us"]))
        for k in m7["fixed_k"]:
            a, t, kk = fixed_k(cal, test, k, alpha, cfg["seed"] * 1000 + 710 + k, grace, idle)
            record("fixed_k", f"k={k}", alpha, a, t, kk, fixed_k_cpu(cost, kk))
    heur = [tuple(h) for h in m7["heuristic"]] + [(h, round(1 - h, 6)) for h in m7.get("heuristic_sweep", [])]
    for hi, lo in sorted(set(heur)):
        a, t, exit_k, stage = heuristic_cascade(test, hi, lo, m7["heuristic_stage2"], test["fused"], grace, idle)
        packets = np.where(stage == 1, exit_k, n_pk)
        record("heuristic_cascade", f"alert>={hi:g} dismiss<={lo:g}", np.nan, a, t, packets,
               cascade_cpu(cost, stage, exit_k), stage)
    for name in m7.get("deep", []):
        cls = deep.REGISTRY.get(name)
        if cls is None or not deep.implemented(cls) or not cls.available():
            log(f"[m7] deep baseline {name}: skipped (not implemented or no GPU)")

    df = pd.DataFrame(rows)
    for c, v in provisional_columns().items():   # CPU columns from a shared-server run: provisional
        df[c] = v
    write_results(df, os.path.join(out, "baselines.csv"))
    pd.set_option("display.width", 250)
    log(df[(df["day"] == "all") & (df["alpha"].isin([0.001, 0.01]) | df["alpha"].isna())][
        ["baseline", "variant", "alpha", "detection", "precision", "f1", "mcc", "false_alerts_per_day",
         "ttd_flow_median_s", "episode_ttd_median_s", "packets_mean", "cpu_us_per_flow_mean"]].round(5).to_string(index=False))
    return df
