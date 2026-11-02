import numpy as np
import pandas as pd

from src.models.autoencoder import BenignAutoencoder
from src.models.stage2_hybrid import Stage2


def _data(n, seed, attack_frac=0.3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < attack_frac).astype(int)
    base = rng.normal(size=(n, 6))
    base[y == 1, :3] += 3.0                  # attacks off the benign manifold
    base[:, 5] = base[:, 4] * 2 + 0.01 * rng.normal(size=n)
    base[y == 1, 5] = rng.normal(size=(y == 1).sum()) * 3  # and break a benign correlation
    X = pd.DataFrame(np.exp(base), columns=[f"f{i}" for i in range(6)])
    X.iloc[::17, 2] = np.nan
    return X, y


def test_autoencoder_scores_attacks_higher_without_attack_labels():
    X, y = _data(4000, 0)
    ae = BenignAutoencoder(hidden=16, bottleneck=4, epochs=15, threads=2).fit(
        X[y == 0].to_numpy()[:2500], X[y == 0].to_numpy()[2500:], log=lambda *_: None)
    Xt, yt = _data(2000, 1)
    e = ae.score(Xt.to_numpy())
    assert np.median(e[yt == 1]) > 3 * np.median(e[yt == 0])
    s2 = BenignAutoencoder.from_state(ae.state())
    assert np.allclose(s2.score(Xt.to_numpy()), e, rtol=1e-5)


def test_stage2_fit_save_load(tmp_path):
    Xtr, ytr = _data(3000, 2)
    Xva, yva = _data(1000, 3)
    for fusion in ("stacking", "weighted"):
        m = Stage2({"n_estimators": 50, "num_leaves": 7, "n_jobs": 2},
                   {"hidden": 16, "bottleneck": 4, "epochs": 5, "threads": 2}, fusion=fusion).fit(
            Xtr, ytr, Xva, yva, log=lambda *_: None)
        Xt, yt = _data(1000, 4)
        s = m.score(Xt)
        assert s[yt == 1].mean() > s[yt == 0].mean()
        m.save(tmp_path / fusion)
        assert np.allclose(Stage2.load(tmp_path / fusion).score(Xt), s, rtol=1e-5)


def test_numpy_paths_match_frameworks():
    import torch
    X, y = _data(2000, 5)
    ae = BenignAutoencoder(hidden=16, bottleneck=4, epochs=3, threads=2).fit(
        X[y == 0].to_numpy()[:1000], X[y == 0].to_numpy()[1000:], log=lambda *_: None)
    ref = ae._errors(torch.from_numpy(ae._transform(X.to_numpy())))
    assert np.allclose(ae.score(X.to_numpy()), ref, rtol=1e-4, atol=1e-7)
    m = Stage2({"n_estimators": 20, "num_leaves": 7, "n_jobs": 2},
               {"hidden": 16, "bottleneck": 4, "epochs": 3, "threads": 2}).fit(X, y, X, y, log=lambda *_: None)
    s_l, s_a = m.components(X)
    assert np.allclose(m.fuse(s_l, s_a), m.stacker.predict_proba(np.c_[s_l, s_a])[:, 1], rtol=1e-9)
