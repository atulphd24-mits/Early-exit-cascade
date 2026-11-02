import numpy as np

from src.conformal.crc import cascade_decide, crc_lambda, lambda_star, weighted_crc_lambda

K = 4
W = np.array([0.125, 0.125, 0.125, 0.125])
W2 = 0.5


def _random_cascade(rng, n):
    P = rng.random((n, K))
    D = rng.random((n, K)) < 0.3
    n_reach = rng.integers(1, K + 3, n).clip(max=K)
    P[np.arange(K)[None, :] >= n_reach[:, None]] = np.nan
    return P, D, n_reach, rng.random(n)


def test_lambda_star_is_the_alert_threshold():
    """alert(lambda) == (lambda >= lam*) for every flow and many lambdas."""
    rng = np.random.default_rng(0)
    P, D, nr, p2 = _random_cascade(rng, 3000)
    lam = lambda_star(P, D, nr, W, p2, W2)
    for l in (0.0, 0.01, 0.1, 0.3, 1.0, 5.0):
        alert, _, _ = cascade_decide(P, D, nr, W, l, p2, W2)
        assert np.array_equal(alert, lam <= l), l


def test_union_bound_equals_lambda_alpha():
    rng = np.random.default_rng(1)
    P, D, nr, p2 = _random_cascade(rng, 1000)
    a, _, _ = cascade_decide(P, D, nr, W, 0.02, p2, W2)
    manual = []
    for i in range(1000):
        out = None
        for k in range(nr[i]):
            if P[i, k] <= 0.02 * W[k]:
                out = True
                break
            if D[i, k]:
                out = False
                break
        manual.append(out if out is not None else p2[i] <= 0.02 * W2)
    assert np.array_equal(a, np.array(manual))


def test_crc_controls_cascade_far():
    """Averaged over calibration draws, the cascade FAR of new benign flows is <= alpha, and CRC is
    much less conservative than the union bound when exits are correlated."""
    rng = np.random.default_rng(2)
    alpha, far_crc, far_union = 0.05, [], []
    for _ in range(300):
        def benign(n):  # continuous p-values (as with smoothed conformal), strongly correlated exits
            base = rng.normal(size=(n, 1))
            sig = lambda z: 1 / (1 + np.exp(-z))
            P = sig(base + 0.2 * rng.normal(size=(n, K)))
            D = np.zeros((n, K), bool)
            return P, D, np.full(n, K), sig(base[:, 0] + 0.2 * rng.normal(size=n))
        Pc, Dc, nc, p2c = benign(2000)
        Pt, Dt, nt, p2t = benign(4000)
        lam = crc_lambda(lambda_star(Pc, Dc, nc, W, p2c, W2), alpha)
        far_crc.append(cascade_decide(Pt, Dt, nt, W, lam, p2t, W2)[0].mean())
        far_union.append(cascade_decide(Pt, Dt, nt, W, alpha, p2t, W2)[0].mean())
    assert np.mean(far_crc) <= alpha + 0.002
    assert np.mean(far_crc) > alpha - 0.005
    assert np.mean(far_union) < 0.5 * alpha


def test_weighted_crc_reduces_to_crc_with_equal_weights():
    rng = np.random.default_rng(3)
    lam = rng.random(5000)
    for alpha in (0.001, 0.01, 0.1):
        assert np.isclose(weighted_crc_lambda(lam, np.ones(5000), alpha), crc_lambda(lam, alpha))


def test_weighted_crc_ignores_zero_weights():
    rng = np.random.default_rng(4)
    lam = rng.random(2000)
    w = np.r_[np.zeros(1000), np.ones(1000)]
    assert np.isclose(weighted_crc_lambda(lam, w, 0.05), crc_lambda(lam[1000:], 0.05))


def test_crc_too_few_points_never_alerts():
    assert crc_lambda(np.random.default_rng(5).random(50), 0.001) == -np.inf


def test_cut_at_zero_does_not_alert_zero_pvalues():
    """Regression: lambda chosen just below 0 must not let p = 0 alert (float underflow)."""
    lam_cal = np.r_[np.zeros(200), np.random.default_rng(6).random(1800)]
    lam = crc_lambda(lam_cal, 0.05)             # 100th smallest is 0
    P = np.zeros((5, K))
    alert, _, _ = cascade_decide(P, np.zeros((5, K), bool), np.full(5, K), W, lam, np.zeros(5), W2)
    assert not alert.any()
