"""
Timed streaming replay (Milestone 5).

The test flows are replayed packet by packet in global timestamp order (a heap holds each active
flow's next event). At every packet one thread updates that flow's running features
(src/cascade/incremental.py, O(1) per packet), scores them with LightGBM (num_threads=1, NumPy
input), computes the conformal p-values and decides; each part is timed with perf_counter_ns.
A flow still waiting at k_max or at its last packet gets a Stage 2 event when its end is detected
(FIN/RST + grace, or last packet + idle timeout); the flow meter's full-flow statistics are then
available, and Stage 2's model + autoencoder + fusion time is measured.

Randomised tie-breaking uses pre-drawn uniforms shared with the vectorised evaluation, so the
replay must reproduce its decisions exactly; the agreement rate is reported as a check.
Timings are this Python implementation's (feature code included), an upper bound for a compiled
deployment; the model-only time is reported separately.
"""

import heapq
import os
import time

import numpy as np
import pandas as pd

from src.conformal.allocation import allocate
from src.cascade.incremental import FlowFeatures
from src.conformal.crc import cascade_decide
from src.eval.m5_eval import build_scores, decision_times
from src.eval.stage2_eval import load_all
from src.models.stage1_lgbm import PrefixData, Stage1
from src.models.stage2_hybrid import Stage2, stage2_features
from src.eval.objectives import write_results
from src.eval.timing_env import provisional_columns


def _pval(ref_sorted, s, u):
    n = len(ref_sorted)
    if n == 0:
        return np.ones_like(s, dtype=float)
    lo = np.searchsorted(ref_sorted, s, side="left")
    hi = np.searchsorted(ref_sorted, s, side="right")
    return ((n - hi) + u * (hi - lo + 1)) / (n + 1)


def run_replay(cfg, alpha=0.01, max_flows=None, log=print, write=True):
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    out = os.path.join(res, "m5")
    os.makedirs(out, exist_ok=True)
    fc, cc, seed = cfg["flows"], cfg["conformal"], cfg["seed"]
    k_max, share = fc["k_max"], cc["alpha_stage2_share"]
    w, w2 = np.full(k_max, (1 - share) / k_max), share
    d_k, _ = allocate(cc["delta"], k_max, cc["allocation"], 0.0)
    fset = cfg["features"].get("set", "all")

    split = load_all(cfg)
    if max_flows:
        split["test"] = split["test"].iloc[:max_flows].reset_index(drop=True)
    s1 = Stage1.load(os.path.join(res, "stage1", "models", "per_k"))
    s2 = Stage2.load(os.path.join(res, "stage2", "model"), score=cfg["stage2"].get("score", "fused"))
    sc = build_scores(cfg, s1, s2, split)   # batch scores: references + the check
    cal, test = sc["calib"], sc["test"]

    # references (union bound: all calibration flows), pre-drawn uniforms
    ben, att = cal["y"] == 0, cal["y"] == 1
    ref_b = [np.sort(cal["S"][ben & ~np.isnan(cal["S"][:, k]), k]) for k in range(k_max)]
    ref_a = [np.sort(1 - cal["S"][att & ~np.isnan(cal["S"][:, k]), k]) for k in range(k_max)]
    ref2 = np.sort(cal["fused"][ben])
    n = len(test["y"])
    rng = np.random.default_rng(seed * 1000 + 900)
    U, Ua, U2 = rng.random((n, k_max)), rng.random((n, k_max)), rng.random(n)

    # vectorised decisions with the same uniforms (the check)
    P = np.full((n, k_max), np.nan)
    Dm = np.zeros((n, k_max), bool)
    for k in range(k_max):
        m = ~np.isnan(test["S"][:, k])
        P[m, k] = _pval(ref_b[k], test["S"][m, k], U[m, k])
        Dm[m, k] = _pval(ref_a[k], 1 - test["S"][m, k], Ua[m, k]) <= d_k[k + 1]
    p2 = _pval(ref2, test["fused"], U2)
    v_alert, v_stage, v_exit = cascade_decide(P, Dm, test["n_reach"], w, alpha, p2, w2)

    # streaming replay
    df = split["test"]
    arr = PrefixData(df, k_max, cfg["features"]["use_dst_port"], cfg["features"].get("drop", []), fset).arrays
    cols = {k: s1.booster(k).feature_name() for k in range(1, k_max + 1)}   # per k: sets may differ by k
    proto = df["proto"].to_numpy()
    X2 = stage2_features(df, fset).to_numpy(np.float32)   # the flow meter's full-flow stats at flow end
    end_delay = np.select([np.isin(test["end"], ["fin", "rst"]), test["end"] == "idle"],
                          [int(fc["post_close_grace_s"] * 1e6), int(fc["idle_timeout_s"] * 1e6)], 0)
    heap = [(int(test["first"][i]), 0, i, 1) for i in range(n)]   # (time, kind 0=packet/1=stage2, flow, k)
    heapq.heapify(heap)
    state = {}
    alert = np.zeros(n, bool)
    stage = np.zeros(n, np.int8)
    exit_k = np.zeros(n, np.int16)
    t_dec = np.zeros(n, np.int64)
    ev = {"feat": [], "model": [], "decide": [], "total": []}
    ev2 = []
    fields = ("t", "size", "pay", "dir", "flags", "hdr", "win")
    t_start = time.perf_counter()
    while heap:
        t_us, kind, i, k = heapq.heappop(heap)
        if kind == 0:
            t0 = time.perf_counter_ns()
            st = state.get(i)
            if st is None:
                st = state[i] = FlowFeatures(cols, proto[i], k_max)
            st.add(*(arr[f][i, k - 1] for f in fields))
            x = st.vector()[None, :]
            t1 = time.perf_counter_ns()
            s = s1.predict(k, x, num_threads=1)[0]
            t2 = time.perf_counter_ns()
            p = _pval(ref_b[k - 1], np.array([s]), U[i:i + 1, k - 1])[0]
            dis = _pval(ref_a[k - 1], np.array([1 - s]), Ua[i:i + 1, k - 1])[0] <= d_k[k]
            if p <= alpha * w[k - 1]:
                decided, al = True, True
            elif dis:
                decided, al = True, False
            else:
                decided, al = False, False
            t3 = time.perf_counter_ns()
            ev["feat"].append(t1 - t0); ev["model"].append(t2 - t1)
            ev["decide"].append(t3 - t2); ev["total"].append(t3 - t0)
            if decided:
                alert[i], stage[i], exit_k[i], t_dec[i] = al, 1, k, t_us
                state.pop(i, None)
            elif k < test["n_reach"][i]:
                heapq.heappush(heap, (int(test["first"][i] + test["t"][i, k]), 0, i, k + 1))
            else:
                heapq.heappush(heap, (int(test["last"][i] + end_delay[i]), 1, i, k))
        else:
            state.pop(i, None)
            t0 = time.perf_counter_ns()
            sc2 = s2.score(X2[i:i + 1], num_threads=1)[0]
            al = _pval(ref2, np.array([sc2]), U2[i:i + 1])[0] <= alpha * w2
            ev2.append(time.perf_counter_ns() - t0)
            alert[i], stage[i], exit_k[i], t_dec[i] = al, 2, k, t_us
    wall = time.perf_counter() - t_start

    agree = float(np.mean((alert == v_alert) & (stage == v_stage)))
    us = {k: np.array(v) / 1e3 for k, v in ev.items()}
    s2us = np.array(ev2) / 1e3
    cpu_s = (sum(ev["total"]) + sum(ev2)) / 1e9
    y = test["y"]
    summary = {
        "alpha": alpha, "flows": n, "stage1_events": len(ev["total"]), "stage2_events": len(ev2),
        "agreement_with_vectorised": agree,
        "stage1_event_mean_us": us["total"].mean(), "stage1_event_p99_us": np.percentile(us["total"], 99),
        "stage1_features_mean_us": us["feat"].mean(), "stage1_model_mean_us": us["model"].mean(),
        "stage1_model_p99_us": np.percentile(us["model"], 99), "stage1_decide_mean_us": us["decide"].mean(),
        "stage2_event_mean_us": s2us.mean() if len(s2us) else np.nan,
        "stage2_event_p99_us": np.percentile(s2us, 99) if len(s2us) else np.nan,
        "cpu_seconds": cpu_s, "throughput_flows_per_s": n / cpu_s, "wall_seconds": wall,
        "far": alert[y == 0].mean(), "detection": alert[y == 1].mean(),
        "ttd_flow_median_s": float(np.median((t_dec - test["first"])[(y == 1) & alert]) / 1e6),
        "load_avg_1min_at_end": os.getloadavg()[0],
        "max_active_flows_note": "features are O(1) per packet; state is dropped when a flow decides",
    }
    if write:   # standalone runs are not load-monitored: provisional
        summary.update(provisional_columns())
        write_results(pd.Series(summary).rename("value").to_frame(), os.path.join(out, "replay_timing.csv"),
                      index=True, index_label="metric")
    log(pd.Series(summary).to_string())
    return summary
