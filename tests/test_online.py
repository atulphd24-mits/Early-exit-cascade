import numpy as np

from src.conformal.online import online_lambda


def _stream(n=60000, seed=0, drift=True):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, 3 * 24 * 3600 * 10**6, n))
    y = (rng.random(n) < 0.1).astype(int)
    lam_star = rng.random(n) * (np.where(t > t.max() / 2, 0.5, 1.0) if drift else 1.0)   # 2nd half: 2x more alerts
    lam_star[y == 1] *= 0.01
    return lam_star, y, t


def test_controllers_track_alpha_under_drift():
    lam_star, y, t = _stream()
    alpha, step = 0.02, 600 * 10**6
    for ctrl in ("aci", "pid"):
        lam, _ = online_lambda(lam_star, y, t, t, alpha, alpha, ctrl, 3600 * 10**6, step, "benign")
        alert = lam_star <= lam
        late = t > t.max() * 0.75
        far_late = (alert & (y == 0) & late).sum() / ((y == 0) & late).sum()
        assert 0.5 * alpha < far_late < 1.6 * alpha, (ctrl, far_late)
        static_far_late = ((lam_star <= alpha) & (y == 0) & late).sum() / ((y == 0) & late).sum()
        assert abs(far_late - alpha) < abs(static_far_late - alpha)   # static drifts to ~2 alpha


def test_total_denominator_runs_hot_by_attack_share():
    lam_star, y, t = _stream(drift=False)
    alpha, step = 0.02, 600 * 10**6
    fars = {}
    for den in ("benign", "total"):
        lam, _ = online_lambda(lam_star, y, t, t, alpha, alpha, "aci", 3600 * 10**6, step, den)
        alert = lam_star <= lam
        late = t > t.max() * 0.5
        fars[den] = (alert & (y == 0) & late).sum() / ((y == 0) & late).sum()
    assert fars["total"] > fars["benign"]          # dividing by all flows understates the error
