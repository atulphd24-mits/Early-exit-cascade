"""
Milestone 7 baselines, all expressed on the same per-flow arrays as the cascade (see
src/eval/m5_eval.build_scores): Stage 1 score matrix S (NaN beyond the flow's reach), Stage 2 scores,
packet times, flow ends. Each returns (alert bool, decision time us, packets used).

  full_flow       one score per flow at its end (full-flow LightGBM, or Stage 2 alone)
  fixed_k         the Stage 1 model at packet k; flows shorter than k are scored at their last packet
  heuristic       the cascade with fixed confidence thresholds instead of conformal sets
Thresholded baselines use a class-conditional conformal threshold at alpha on benign calibration
flows (randomised ties), so they are compared at the same nominal false-alarm budget.
"""

import numpy as np

from src.conformal.crc import cascade_decide
from src.conformal.split import ALERT, ClassConditionalConformal


def end_time(d, grace_s, idle_s):
    delay = np.select([np.isin(d["end"], ["fin", "rst"]), d["end"] == "idle"],
                      [int(grace_s * 1e6), int(idle_s * 1e6)], 0)
    return d["last"] + delay


def conformal_alert(score_cal, y_cal, score_test, alpha, seed):
    conf = ClassConditionalConformal("random", seed).fit(score_cal, y_cal, alpha, 0.0)
    return conf.decide(score_test) == ALERT


def fixed_k_scores(d, k):
    """Score at packet k (or at the last packet of shorter flows) and the packet index used."""
    kk = np.minimum(k, d["n_reach"])
    rows = np.arange(len(kk))
    return d["S"][rows, kk - 1], kk


def fixed_k(cal, test, k, alpha, seed, grace_s, idle_s):
    sc, _ = fixed_k_scores(cal, k)
    st, kk = fixed_k_scores(test, k)
    alert = conformal_alert(sc, cal["y"], st, alpha, seed)
    rows = np.arange(len(kk))
    reached = test["n_reach"] >= k
    t_dec = np.where(reached, test["first"] + test["t"][rows, kk - 1].astype(np.int64), end_time(test, grace_s, idle_s))
    return alert, t_dec, kk


def full_flow(score_cal, y_cal, score_test, test, alpha, seed, grace_s, idle_s, n_pkts):
    alert = conformal_alert(score_cal, y_cal, score_test, alpha, seed)
    return alert, end_time(test, grace_s, idle_s), n_pkts


def heuristic_cascade(test, hi, lo, stage2_threshold, fused, grace_s, idle_s):
    """Alert at the first exit with p >= hi, dismiss at the first with p <= lo, else wait; still waiting
    at k_max / flow end -> Stage 2 alerts if fused >= stage2_threshold. No false-alarm control."""
    S = test["S"]
    K = S.shape[1]
    P = np.where(np.isnan(S), np.nan, 1 - S)          # alert iff 1 - S <= 1 - hi
    D = ~np.isnan(S) & (S <= lo)
    lam = 1 - hi
    w = np.ones(K)
    w2 = (1 - stage2_threshold) / lam if lam > 0 else np.inf   # lam * w2 = 1 - stage2_threshold
    alert, stage, exit_k = cascade_decide(P, D, test["n_reach"], w, lam, 1 - fused, w2)
    rows = np.arange(len(stage))
    t_exit = test["first"] + test["t"][rows, np.clip(exit_k - 1, 0, K - 1)].astype(np.int64)
    t_dec = np.where(stage == 1, t_exit, end_time(test, grace_s, idle_s))
    return alert, t_dec, exit_k, stage
