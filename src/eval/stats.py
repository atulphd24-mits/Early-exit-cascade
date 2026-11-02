"""
Paired comparisons for Milestone 8 (adapted from SOC-Threat-Detection/src/stats/protocol.py):
two-sided Wilcoxon signed-rank test on paired differences, percentile bootstrap CI of the mean
difference, Holm-Bonferroni adjustment within a family of tests.

Pairing units here are seeds, capture days, or seed x day cells. With 5 units the smallest possible
two-sided Wilcoxon p is 0.0625, so 5-unit tests can never reach 0.05; seed x day pairs (25) are not
independent (all seeds share the same five test days) - both caveats are written to the output.
"""

import numpy as np
from scipy.stats import wilcoxon


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok) == 0:
        return adjusted
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def bootstrap_ci(differences, n_resamples=10_000, level=0.95, seed=0):
    d = np.asarray(differences, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_resamples, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def wilcoxon_p(differences):
    d = np.asarray(differences, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 5 or not np.any(d != 0):
        return np.nan
    return float(wilcoxon(d).pvalue)
