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


def _attack_heavy_stream(n=60000, seed=1):
    """Middle third is ~95% attack traffic: the total-flow denominator then reads a tiny false-alarm rate."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, 3 * 24 * 3600 * 10**6, n))
    mid = (t > t.max() / 3) & (t < 2 * t.max() / 3)
    y = (rng.random(n) < np.where(mid, 0.95, 0.05)).astype(int)
    lam_star = rng.random(n)
    lam_star[y == 1] *= 0.01
    return lam_star, y, t


def test_corrected_denominator_tracks_benign_oracle_under_attack_heavy_windows():
    lam_star, y, t = _attack_heavy_stream()
    alpha, step = 0.02, 600 * 10**6
    fars = {}
    for den in ("benign", "corrected", "total"):
        lam, _ = online_lambda(lam_star, y, t, t, alpha, alpha, "aci", 3600 * 10**6, step, den)
        alert = lam_star <= lam
        fars[den] = (alert & (y == 0)).sum() / (y == 0).sum()
    assert fars["total"] > 1.5 * fars["benign"]
    assert abs(fars["corrected"] - fars["benign"]) < 0.25 * fars["benign"]


def test_lam_bounds_clip_the_online_alpha():
    lam_star, y, t = _attack_heavy_stream()
    alpha, step = 0.02, 600 * 10**6
    lam, trace = online_lambda(lam_star, y, t, t, alpha, alpha, "aci", 3600 * 10**6, step, "total",
                               lam_bounds=(alpha / 4, 4 * alpha))
    assert lam.min() >= alpha / 4 - 1e-12 and lam.max() <= 4 * alpha + 1e-12
    unbounded, _ = online_lambda(lam_star, y, t, t, alpha, alpha, "aci", 3600 * 10**6, step, "total")
    assert unbounded.max() > 4 * alpha                 # the bound is active in this stream


def test_skip_guard_ignores_attack_only_slices():
    """Attack-only middle third (as in cleaned NF-ToN-IoT-v3) with 95% detection: without the guard the corrected denominator
    reads zero false alarms there and alpha_t runs up; with it those updates are skipped."""
    rng = np.random.default_rng(2)
    n = 60000
    t = np.sort(rng.integers(0, 3 * 24 * 3600 * 10**6, n))
    mid = (t > t.max() / 3) & (t < 2 * t.max() / 3)
    y = (mid | (rng.random(n) < 0.05)).astype(int)
    lam_star = rng.random(n)
    lam_star[y == 1] *= 1e-4
    lam_star[(y == 1) & (rng.random(n) < 0.05)] = 0.9   # 5% of attacks missed -> corrected den > 0
    alpha, step = 0.02, 600 * 10**6
    after = (t > 2 * t.max() / 3) & (t < 2 * t.max() / 3 + 6 * 3600 * 10**6)   # first 6 h of benign traffic
    fars = {}
    for skip in (None, 0.9):
        lam, trace = online_lambda(lam_star, y, t, t, alpha, alpha, "aci", 3600 * 10**6, step, "corrected",
                                   skip_attack_share=skip)
        alert = lam_star <= lam
        fars[skip] = (alert & (y == 0) & after).sum() / ((y == 0) & after).sum()
        if skip:
            assert any(r.get("skipped") for r in trace)
    assert fars[None] > 2 * alpha and fars[0.9] < 1.5 * alpha, fars
