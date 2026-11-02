import numpy as np

from src.eval.stats import bootstrap_ci, holm, wilcoxon_p


def test_holm_and_wilcoxon():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.isnan(wilcoxon_p([0.1, 0.2, 0.3]))                     # fewer than 5 pairs
    assert wilcoxon_p(np.arange(1, 26) / 100) < 0.001
    lo, hi = bootstrap_ci(np.full(20, 0.5) + np.random.default_rng(0).normal(0, 0.01, 20))
    assert lo < 0.5 < hi
