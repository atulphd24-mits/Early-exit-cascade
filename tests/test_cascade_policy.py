import numpy as np

from src.cascade.policy import STAGE1, STAGE2, early_exit, final_decision
from src.conformal.split import ALERT, DISMISS, WAIT

W, A, D = WAIT, ALERT, DISMISS


def test_truth_table():
    dec = np.array([
        [A, W, W, W],   # alert at k=1
        [W, W, D, A],   # dismiss at k=3 (later alert never seen)
        [W, W, W, W],   # still ambiguous at k_max -> stage 2
        [W, A, A, A],   # only 1 packet: the alert at k=2 is never reached -> flow_end
        [W, W, W, D],   # 4 packets: dismiss exactly at k_max
        [D, A, A, A],   # 0-based edge: first decisive wins
    ])
    n = np.array([10, 10, 10, 1, 4, 3])
    r = early_exit(dec, n, k_max=4)
    assert list(r["stage"]) == [STAGE1, STAGE1, STAGE2, STAGE2, STAGE1, STAGE1]
    assert list(r["exit_k"]) == [1, 3, 4, 1, 4, 1]
    assert list(r["decision"]) == [A, D, W, W, D, D]
    assert list(r["reason"]) == ["exit", "exit", "k_max", "flow_end", "exit", "exit"]


def test_final_decision_uses_stage2_only_for_escalated():
    dec = np.array([[A, W], [W, W], [D, W], [W, W]])
    r = early_exit(dec, np.array([5, 5, 5, 1]), k_max=2)
    out = final_decision(r, stage2_alert=np.array([False, True, True, False]))
    assert list(out) == [A, A, D, D]


def test_random_consistency():
    rng = np.random.default_rng(0)
    dec = rng.choice([A, D, W, W, W], size=(500, 20))
    n = rng.integers(1, 40, 500)
    r = early_exit(dec, n, 20)
    for i in range(500):
        reach = min(n[i], 20)
        hits = [k for k in range(reach) if dec[i, k] != W]
        if hits:
            assert r["stage"][i] == STAGE1 and r["exit_k"][i] == hits[0] + 1 and r["decision"][i] == dec[i, hits[0]]
        else:
            assert r["stage"][i] == STAGE2 and r["exit_k"][i] == reach
