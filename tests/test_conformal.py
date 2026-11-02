"""Coverage tests: averaged over many calibration draws, the error rates must respect the bounds."""

import numpy as np

from src.conformal.allocation import allocate
from src.conformal.rolling import RollingConformal
from src.conformal.split import ALERT, DISMISS, WAIT, ClassConditionalConformal, conformal_quantile

TRIALS = 400


def test_quantile_marginal_coverage():
    rng = np.random.default_rng(0)
    n, alpha = 200, 0.05
    exceed = [(rng.normal(size=2000) > conformal_quantile(rng.normal(size=n), 1 - alpha)).mean()
              for _ in range(TRIALS)]
    m = np.mean(exceed)
    # finite-sample conformal: alpha - 1/(n+1) <= P(exceed) <= alpha (continuous scores)
    assert alpha - 1 / (n + 1) - 0.005 <= m <= alpha + 0.005, m


def test_too_few_points_never_fires():
    assert conformal_quantile(np.arange(50), 1 - 0.01) == float("inf")


def _scores(rng, n, attack_frac=0.2):
    y = (rng.random(n) < attack_frac).astype(int)
    p = np.where(y == 1, rng.beta(5, 2, n), rng.beta(2, 5, n))
    return p, y


def test_class_conditional_far_and_miss_bounds():
    rng = np.random.default_rng(1)
    alpha, delta = 0.02, 0.05
    far, miss = [], []
    for _ in range(TRIALS):
        cc = ClassConditionalConformal().fit(*_scores(rng, 3000), alpha, delta)
        p, y = _scores(rng, 5000)
        d = cc.decide(p)
        far.append((d[y == 0] == ALERT).mean())
        miss.append((d[y == 1] == DISMISS).mean())
    assert np.mean(far) <= alpha + 0.002, np.mean(far)
    assert np.mean(miss) <= delta + 0.003, np.mean(miss)


def test_decisions_and_empty_set():
    cc = ClassConditionalConformal()
    cc.t_alert, cc.t_dismiss = 0.8, 0.3
    assert list(cc.decide([0.1, 0.5, 0.9])) == [DISMISS, WAIT, ALERT]
    cc.t_alert, cc.t_dismiss = 0.4, 0.6  # crossed thresholds: 0.5 excludes both classes
    assert cc.decide([0.5])[0] == ALERT


def test_allocation_sums_and_shapes():
    for scheme in ("uniform", "front", "back"):
        a, a2 = allocate(0.01, 20, scheme, stage2_share=0.3)
        assert np.isclose(sum(a.values()) + a2, 0.01)
        assert len(a) == 20 and min(a) == 1
    front, _ = allocate(0.01, 20, "front")
    assert front[1] > front[20]


def test_union_bound_over_exits():
    """A benign flow alerts if it alerts at ANY exit; with alpha split across exits the
    cascade-wide false-alarm rate stays <= alpha even with correlated per-exit scores."""
    rng = np.random.default_rng(2)
    alpha, K = 0.02, 10
    a, _ = allocate(alpha, K, "uniform", stage2_share=0.0)
    rates = []
    for _ in range(100):
        def benign(n):  # scores drift with k and are strongly correlated across exits
            base = rng.normal(size=(n, 1))
            return 1 / (1 + np.exp(-(base + 0.3 * rng.normal(size=(n, K)) - 2)))
        cal, test = benign(4000), benign(4000)
        alert = np.zeros(len(test), dtype=bool)
        for k in range(K):
            t = conformal_quantile(cal[:, k], 1 - a[k + 1])
            alert |= test[:, k] > t
        rates.append(alert.mean())
    assert np.mean(rates) <= alpha + 0.002, np.mean(rates)


def test_rolling_respects_label_delay():
    rc = RollingConformal(alpha=0.1, delta=0.1, window=100, label_delay_us=1000)
    for t in range(50):
        rc.observe(t, 0.1, 0)
    rc.decide(now_us=500, p=[0.5])
    assert rc.n_available == (0, 0)            # nothing labelled yet
    rc.decide(now_us=1030, p=[0.5])
    assert rc.n_available == (31, 0)           # flows ending at t <= 30
    for t in range(50, 400):
        rc.observe(t, 0.1, 0)
    rc.decide(now_us=10_000, p=[0.5])
    assert rc.n_available == (100, 0)          # window caps the buffer


def test_rolling_decisions_match_static_when_no_labels_arrive():
    from src.conformal.rolling import rolling_decisions
    rng = np.random.default_rng(5)
    pc, yc = _scores(rng, 3000)
    pt, yt = _scores(rng, 2000)
    td = np.sort(rng.integers(0, 3_600_000_000, len(pt)))
    static = ClassConditionalConformal().fit(pc, yc, 0.05, 0.05).decide(pt)
    roll = rolling_decisions(pt, yt, td, td, pc, yc, np.zeros(len(pc), np.int64), 0.05, 0.05,
                             window=10**9, label_delay_us=10**15)
    assert (static == roll).all()
    # with labels arriving and a small window, later thresholds come from recent test flows
    roll2 = rolling_decisions(pt, yt, td, td, pc, yc, np.zeros(len(pc), np.int64), 0.05, 0.05,
                              window=500, label_delay_us=0)
    assert roll2.shape == pt.shape and (roll2 != static).any()


def _tied_scores(rng, n, attack_frac=0.2):
    """Heavily discretised scores (like a one-packet exit): few distinct values, big tie blocks."""
    p, y = _scores(rng, n, attack_frac)
    return np.round(p * 8) / 8, y, rng.normal(size=n) + 2 * y   # second score: informative


def test_tie_modes_far_against_alpha():
    rng = np.random.default_rng(7)
    alpha, delta = 0.2, 0.05
    far = {m: [] for m in ("none", "lex", "random")}
    for trial in range(200):
        pc, yc, sc = _tied_scores(rng, 2000)
        pt, yt, st = _tied_scores(rng, 4000)
        for m in far:
            cc = ClassConditionalConformal(ties=m, seed=trial).fit(pc, yc, alpha, delta, p2=sc)
            far[m].append((cc.decide(pt, st)[yt == 0] == ALERT).mean())
    f = {m: np.mean(v) for m, v in far.items()}
    assert f["none"] < alpha - 0.015                  # tie block excluded: conservative
    assert alpha - 0.01 < f["random"] <= alpha + 0.005 # exact
    assert alpha - 0.01 < f["lex"] <= alpha + 0.005    # informative second key breaks the ties


def test_tie_modes_agree_without_ties():
    rng = np.random.default_rng(8)
    pc, yc = _scores(rng, 3000)
    pt, _ = _scores(rng, 3000)
    s2c, s2t = rng.normal(size=3000), rng.normal(size=3000)
    a = ClassConditionalConformal("none").fit(pc, yc, 0.05, 0.05).decide(pt)
    b = ClassConditionalConformal("lex").fit(pc, yc, 0.05, 0.05, p2=s2c).decide(pt, s2t)
    assert (a == b).all()


def test_random_mode_respects_tiny_calibration():
    cc = ClassConditionalConformal("random", seed=1).fit(np.array([0.5]), np.array([1]), 0.01, 0.0)
    assert (cc.decide(np.full(1000, 0.99)) != ALERT).all()  # no benign calibration -> never alert
