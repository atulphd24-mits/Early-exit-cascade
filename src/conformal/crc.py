"""
Cascade-wide false-alarm control with one knob lambda (Milestone 5).

Every exit gets a smoothed conformal p-value against benign reference scores; a flow alerts at
Stage 1 exit k if p_k <= lambda * w_k and at Stage 2 if p_2 <= lambda * w_2 (dismissals keep their
fixed delta_k rule). The weights w (summing to 1) set how the budget is shared across exits.

  union bound : lambda = alpha. P(alert | benign) <= sum_k alpha*w_k = alpha (loose).
  CRC         : conformal risk control (Angelopoulos et al., 2022). The loss of a benign flow,
                L_i(lambda) = 1{flow i alerts anywhere in the cascade}, is non-decreasing in lambda,
                so L_i(lambda) = 1{lambda >= lam*_i}, where lam*_i is the smallest lambda that makes
                flow i alert. CRC picks the largest lambda with
                    (sum_i L_i(lambda) + 1) / (n + 1) <= alpha,
                i.e. lambda just below the m-th smallest lam*, m = floor(alpha * (n + 1)):
                exactly a split-conformal quantile of lam* over benign calibration flows.
  weighted    : the same with weights on the calibration flows (Barber et al., 2023, conformal
                prediction beyond exchangeability); recency weights give the drift-aware variants
                (rolling window = 0/1 weights, exponential decay = recency-weighted).
"""

import math

import numpy as np


def lambda_star(P, D, n_reach, w, p2=None, w2=None):
    """
    Smallest lambda at which each flow would alert anywhere in the cascade.

    P: (n, K) Stage 1 alert-side p-values (NaN beyond the flow's reach);
    D: (n, K) bool, the fixed dismiss rule fires at that exit (lambda-independent);
    n_reach: (n,) exits the flow reaches = min(n_pkts, K); w: (K,) exit weights;
    p2, w2: Stage 2 p-values and weight, used for flows never dismissed (they get escalated).
    At an exit where the dismiss rule fires, alert still has priority (empty prediction set),
    so the dismissal exit itself can alert; later exits are never reached.
    """
    n, K = P.shape
    reach = np.arange(1, K + 1)[None, :] <= np.asarray(n_reach)[:, None]
    dis = D & reach
    first_dis = np.where(dis.any(1), dis.argmax(1), K)          # exit index of the dismissal (K = none)
    usable = reach & (np.arange(K)[None, :] <= first_dis[:, None])
    ratio = np.where(usable, P / np.asarray(w)[None, :], np.inf)
    lam = np.nanmin(np.where(np.isnan(ratio), np.inf, ratio), axis=1)
    if p2 is not None:
        escalated = first_dis == K
        lam = np.where(escalated, np.minimum(lam, np.asarray(p2) / w2), lam)
    return lam


def _just_below(x):
    """A lambda strictly below cut x that survives lambda * w in floating point. nextafter() is not
    enough: for x = 0 it gives -5e-324, and -5e-324 * w underflows to -0.0, which p = 0 satisfies."""
    return -np.inf if x <= 0 else float(x * (1 - 1e-9))


def crc_lambda(lam_cal, alpha):
    """Largest lambda with (#{lam*_i <= lambda} + 1) / (n + 1) <= alpha (exchangeable calibration)."""
    s = np.sort(np.asarray(lam_cal, dtype=float))
    m = math.floor(alpha * (len(s) + 1))
    if m < 1:
        return -np.inf  # too few calibration flows for this alpha: never alert
    if m > len(s):
        return np.inf
    return _just_below(s[m - 1])


def weighted_crc_lambda(lam_cal, weights, alpha):
    """Weighted CRC: largest lambda with sum_i p_i 1{lam*_i <= lambda} + p_test <= alpha,
    p_i = w_i / (sum w + 1), p_test = 1 / (sum w + 1) (the test point gets the top weight 1)."""
    lam = np.asarray(lam_cal, dtype=float)
    wts = np.asarray(weights, dtype=float)
    keep = wts > 0
    lam, wts = lam[keep], wts[keep]
    total = wts.sum() + 1.0
    p_test = 1.0 / total
    if p_test > alpha:
        return -np.inf
    order = np.argsort(lam, kind="stable")
    lam, cum = lam[order], np.cumsum(wts[order]) / total
    ok = np.flatnonzero(cum + p_test <= alpha)  # prefixes whose mass fits the budget
    j = ok[-1] + 1 if len(ok) else 0              # number of calibration points allowed below lambda
    if j >= len(lam):
        return np.inf
    return _just_below(lam[j])


def cascade_decide(P, D, n_reach, w, lam, p2=None, w2=None):
    """
    Vectorised cascade decision for per-flow lambda (array or scalar).
    Returns (alert bool, stage 1/2, exit_k) where exit_k is the Stage 1 exit used (1-based).
    """
    n, K = P.shape
    lam = np.broadcast_to(np.asarray(lam, dtype=float), (n,))
    reach = np.arange(1, K + 1)[None, :] <= np.asarray(n_reach)[:, None]
    alert_k = reach & ~np.isnan(P) & (P <= lam[:, None] * np.asarray(w)[None, :])
    dis_k = reach & D
    decisive = alert_k | dis_k
    has = decisive.any(1)
    first = np.where(has, decisive.argmax(1), 0)
    rows = np.arange(n)
    alert = has & alert_k[rows, first]
    stage = np.where(has, 1, 2)
    exit_k = np.where(has, first + 1, np.asarray(n_reach))
    if p2 is not None:
        alert = np.where(has, alert, np.asarray(p2) <= lam * w2)
    return alert, stage, exit_k
