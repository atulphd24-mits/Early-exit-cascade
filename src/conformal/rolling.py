"""
Rolling calibration for non-exchangeable (drifting) traffic.

Keeps the most recent `window` calibration scores per class whose labels have *arrived*: a flow
that ended at time t only becomes usable at t + label_delay (analyst feedback is not instant).
Thresholds are recomputed from that window, so the guarantee holds only approximately under
drift; the evaluation reports the observed false-alarm rate against alpha.
"""

from collections import deque

import numpy as np

from src.conformal.split import ClassConditionalConformal


class RollingConformal:
    def __init__(self, alpha, delta, window, label_delay_us=0):
        self.alpha, self.delta = alpha, delta
        self.window, self.delay = window, label_delay_us
        self.pending = deque()                          # (available_at, p, y), time order
        self.buf = {0: deque(maxlen=window), 1: deque(maxlen=window)}
        self._model = None

    def observe(self, t_end_us, p, y):
        """Record a labelled flow that ended at t_end_us (call in time order)."""
        self.pending.append((t_end_us + self.delay, float(p), int(y)))

    def _release(self, now_us):
        changed = False
        while self.pending and self.pending[0][0] <= now_us:
            _, p, y = self.pending.popleft()
            self.buf[y].append(p)
            changed = True
        if changed or self._model is None:
            p = np.r_[np.array(self.buf[0]), np.array(self.buf[1])]
            y = np.r_[np.zeros(len(self.buf[0])), np.ones(len(self.buf[1]))]
            self._model = ClassConditionalConformal().fit(p, y, self.alpha, self.delta)

    def decide(self, now_us, p):
        self._release(now_us)
        return self._model.decide(p)

    @property
    def n_available(self):
        return len(self.buf[0]), len(self.buf[1])


def rolling_decisions(p, y, t_decide, t_label, p_cal, y_cal, t_cal, alpha, delta, window,
                      label_delay_us, step_us=60_000_000, ties="none", seed=0):
    """
    Offline equivalent of RollingConformal for one exit, batched by time window.

    Test flow i is decided at t_decide[i] with thresholds from the `window` most recent
    labelled flows per class whose labels were available at the start of its time window:
    the calibration flows (label time t_cal) plus test flows whose label time
    t_label + label_delay_us has passed. Returns decisions (DISMISS / ALERT / WAIT).
    """
    p, y = np.asarray(p, float), np.asarray(y)
    pool_p = np.r_[np.asarray(p_cal, float), p]
    pool_y = np.r_[np.asarray(y_cal), y]
    pool_t = np.r_[np.asarray(t_cal, np.int64), np.asarray(t_label, np.int64) + label_delay_us]
    order = np.argsort(pool_t, kind="stable")
    pool_p, pool_y, pool_t = pool_p[order], pool_y[order], pool_t[order]
    by_class = {c: (pool_p[pool_y == c], pool_t[pool_y == c]) for c in (0, 1)}

    t_decide = np.asarray(t_decide, np.int64)
    win = (t_decide - t_decide.min()) // step_us if len(t_decide) else np.array([], np.int64)
    out = np.empty(len(p), dtype=np.int8)
    for w in np.unique(win):
        sel = win == w
        start = t_decide.min() + w * step_us
        cp, cy = [], []
        for c in (0, 1):
            vals, times = by_class[c]
            n = np.searchsorted(times, start, side="right")
            recent = vals[max(0, n - window):n]
            cp.append(recent)
            cy.append(np.full(len(recent), c))
        model = ClassConditionalConformal(ties, seed + int(w)).fit(np.concatenate(cp), np.concatenate(cy), alpha, delta)
        out[sel] = model.decide(p[sel])
    return out
