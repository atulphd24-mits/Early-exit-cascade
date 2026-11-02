"""
Class-conditional (Mondrian) split conformal sets for a binary attack score p in [0, 1].

The prediction set after packet k contains
  benign  unless p > t_alert   (t_alert: conformal (1 - alpha_k) quantile of p on benign calib flows)
  attack  unless p < t_dismiss (t_dismiss: 1 - conformal (1 - delta_k) quantile of 1 - p on attack calib)
and maps to a decision: {attack} -> ALERT, {benign} -> DISMISS, {benign, attack} -> WAIT.

Guarantees, for test flows exchangeable with the calibration flows of the same class:
  P(ALERT | benign) <= alpha_k     and     P(DISMISS | attack) <= delta_k.
The empty set (both classes excluded) maps to ALERT: alerts stay a subset of "benign excluded"
and dismissals of "attack excluded", so both bounds still hold.
With fewer than 1/alpha - 1 calibration flows no finite threshold has the guarantee, so the
threshold is +inf (that exit never fires) instead of silently breaking the bound.
"""

import math

import numpy as np

DISMISS, ALERT, WAIT = 0, 1, 2


def conformal_quantile(scores, level):
    """Smallest s such that a new exchangeable score exceeds s with probability <= 1 - level.
    The ceil((n + 1) * level)-th smallest calibration score; +inf if that exceeds n.
    (Same rule as DCRAS ConformalShield.)"""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * level)
    return float(s[k - 1]) if 1 <= k <= n else float("inf")


class ClassConditionalConformal:
    """
    ties: how calibration scores tied with the threshold are handled.
      none   - strict comparison with the conformal quantile. Valid, but conservative when many
               calibration scores share the threshold value (the whole tie block is excluded).
      lex    - lexicographic: ties on the primary score are broken by a second score p2 (Stage 2:
               the autoencoder error). Valid for the composite score; exact unless (p, p2) ties too.
      random - smoothed conformal p-value with uniform U (fixed seed):
               p_val = (#{cal > s} + U * (#{cal == s} + 1)) / (n + 1), reject if p_val <= level.
               Exact level under exchangeability; the price is that tied flows alert at random.
    """

    def __init__(self, ties="none", seed=0):
        assert ties in ("none", "lex", "random")
        self.ties, self.seed = ties, seed

    def fit(self, p, y, alpha, delta, p2=None):
        p, y = np.asarray(p, dtype=float), np.asarray(y)
        self.alpha, self.delta = alpha, delta
        self.n_benign, self.n_attack = int((y == 0).sum()), int((y == 1).sum())
        self.t_alert = conformal_quantile(p[y == 0], 1 - alpha)
        self.t_dismiss = 1 - conformal_quantile(1 - p[y == 1], 1 - delta) if delta > 0 else -np.inf
        if self.ties == "lex":
            assert p2 is not None, "lexicographic ties need a second score"
            p2 = np.asarray(p2, dtype=float)
            self.lex_alert = _lex_quantile(p[y == 0], p2[y == 0], 1 - alpha)
            self.lex_dismiss = (_lex_quantile(1 - p[y == 1], -p2[y == 1], 1 - delta) if delta > 0
                                else (np.inf, np.inf))
        elif self.ties == "random":
            self._ben = np.sort(p[y == 0])
            self._att = np.sort(1 - p[y == 1])
            self._rng = np.random.default_rng(self.seed)
        return self

    def decide(self, p, p2=None):
        p = np.asarray(p, dtype=float)
        if self.ties == "none":
            benign_out = p > self.t_alert
            attack_out = p < self.t_dismiss
        elif self.ties == "lex":
            p2 = np.asarray(p2, dtype=float)
            benign_out = _lex_gt(p, p2, self.lex_alert)
            attack_out = _lex_gt(1 - p, -p2, self.lex_dismiss)
        else:
            benign_out = _smoothed_pvalue(self._ben, p, self._rng) <= self.alpha
            attack_out = (_smoothed_pvalue(self._att, 1 - p, self._rng) <= self.delta) if self.delta > 0 \
                else np.zeros(p.shape, bool)
        out = np.full(p.shape, WAIT, dtype=np.int8)
        out[attack_out] = DISMISS
        out[benign_out] = ALERT  # also covers the empty set
        return out


def _lex_quantile(s, s2, level):
    """Conformal quantile of the composite score (s, s2) in lexicographic order."""
    n = len(s)
    k = math.ceil((n + 1) * level)
    if not 1 <= k <= n:
        return (np.inf, np.inf)
    order = np.lexsort((s2, s))  # sorts by s, then s2
    return (float(s[order[k - 1]]), float(s2[order[k - 1]]))


def _lex_gt(s, s2, t):
    return (s > t[0]) | ((s == t[0]) & (s2 > t[1]))


def _smoothed_pvalue(cal_sorted, s, rng):
    """Smoothed conformal p-value of each test score against sorted calibration scores."""
    n = len(cal_sorted)
    if n == 0:
        return np.ones(len(s))  # no calibration data: never reject
    lo = np.searchsorted(cal_sorted, s, side="left")
    hi = np.searchsorted(cal_sorted, s, side="right")
    return ((n - hi) + rng.random(len(s)) * (hi - lo + 1)) / (n + 1)


def conformal_from_config(cfg, offset=0):
    """ClassConditionalConformal with the configured tie mode; the random draws are seeded from
    the experiment seed (+ offset per exit) so each seed gives a reproducible run."""
    return ClassConditionalConformal(cfg["conformal"].get("ties", "none"), seed=cfg["seed"] * 1000 + offset)


class PerExitConformal:
    """One ClassConditionalConformal per exit k, each calibrated on the flows that reach k."""

    def fit(self, p_by_k, y_by_k, alpha_by_k, delta_by_k):
        self.exits = {k: ClassConditionalConformal().fit(p_by_k[k], y_by_k[k], alpha_by_k[k], delta_by_k[k])
                      for k in p_by_k}
        return self

    def decide(self, k, p):
        return self.exits[k].decide(p)
