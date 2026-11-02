"""
Early-exit decision logic (pure, vectorized; the streaming replay in Milestone 5 uses the same rule).

Each flow is scored after packets k = 1..min(n_pkts, K). It exits at the FIRST k whose conformal
set is a singleton ({attack} -> alert, {benign} -> dismiss). A flow still waiting is escalated to
Stage 2, either at K ("k_max": it is still going) or when it ends before K ("flow_end").
"""

import numpy as np

from src.conformal.split import ALERT, DISMISS, WAIT

STAGE1, STAGE2 = 1, 2


def early_exit(decisions, n_pkts, k_max):
    """
    decisions: (n, k_max) int array of Stage 1 decisions; entries with k > n_pkts are ignored.
    Returns dict of arrays: stage (1 or 2), exit_k (packets used by Stage 1), decision
    (ALERT / DISMISS for stage 1, WAIT for escalated flows), reason ("exit", "k_max", "flow_end").
    """
    d = np.asarray(decisions)
    n = np.minimum(np.asarray(n_pkts), k_max)
    reached = np.arange(1, k_max + 1)[None, :] <= n[:, None]
    decisive = (d != WAIT) & reached
    has_exit = decisive.any(1)
    first = np.where(has_exit, decisive.argmax(1), 0)
    rows = np.arange(len(d))
    exit_k = np.where(has_exit, first + 1, n)
    decision = np.where(has_exit, d[rows, first], WAIT).astype(np.int8)
    reason = np.where(has_exit, "exit", np.where(np.asarray(n_pkts) >= k_max, "k_max", "flow_end"))
    return {"stage": np.where(has_exit, STAGE1, STAGE2), "exit_k": exit_k,
            "decision": decision, "reason": reason}


def final_decision(stage1, stage2_alert):
    """Combine: Stage 1 exits keep their decision; escalated flows take Stage 2's alert flag."""
    out = stage1["decision"].copy()
    esc = stage1["stage"] == STAGE2
    out[esc] = np.where(np.asarray(stage2_alert)[esc], ALERT, DISMISS)
    return out
