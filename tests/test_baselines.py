import numpy as np

from src.baselines.simple import fixed_k_scores, heuristic_cascade
from src.eval.m7_eval import classification_metrics


def _d(S, n_reach):
    n, K = S.shape
    return {"S": S, "n_reach": n_reach, "first": np.zeros(n, np.int64), "last": np.full(n, 10**6, np.int64),
            "end": np.array(["fin"] * n), "t": np.tile(np.arange(K) * 1000.0, (n, 1))}


def test_fixed_k_uses_last_packet_of_short_flows():
    S = np.array([[0.1, 0.2, 0.3, np.nan], [0.4, 0.5, np.nan, np.nan]])
    s, kk = fixed_k_scores(_d(S, np.array([3, 2])), 3)
    assert list(kk) == [3, 2] and np.allclose(s, [0.3, 0.5])


def test_heuristic_cascade_rule():
    S = np.array([[0.95, 0.0], [0.5, 0.05], [0.5, 0.5], [0.5, 0.5]])
    d = _d(S, np.array([2, 2, 2, 2]))
    fused = np.array([0.0, 0.0, 0.9, 0.1])
    alert, _, exit_k, stage = heuristic_cascade(d, 0.9, 0.1, 0.5, fused, 5, 120)
    assert list(alert) == [True, False, True, False]
    assert list(stage) == [1, 1, 2, 2] and list(exit_k[:2]) == [1, 2]


def test_classification_metrics():
    alert = np.array([1, 1, 0, 0, 1], bool)
    y = np.array([1, 0, 1, 0, 1])
    m = classification_metrics(alert, y)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["detection"], 2 / 3)
    assert np.isclose(m["mcc"], (2 * 1 - 1 * 1) / np.sqrt(3 * 3 * 2 * 2))
