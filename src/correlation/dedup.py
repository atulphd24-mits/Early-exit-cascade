"""
Alert deduplication and sliding-window correlation (Milestone 6).

Alerts sharing a key (default: source IP, destination IP, predicted attack type) are grouped into
one incident while each alert follows the key's previous alert by at most `window_us` (a session
window that slides with every alert); a longer gap opens a new incident. An incident opens on its
first alert, so correlation never delays detection - it only suppresses the repeats.

  alert reduction ratio = 1 - incidents / alerts        compression = alerts / incidents
"""

import numpy as np
import pandas as pd


def correlate(times_us, keys, window_us):
    """Incident id per alert (alerts in any order). window_us = 0 -> every alert is its own incident."""
    t = np.asarray(times_us, dtype=np.int64)
    k = pd.Series(keys).astype(str).to_numpy()
    n = len(t)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((t, k))
    ks, ts = k[order], t[order]
    new = np.ones(n, dtype=bool)
    same_key = ks[1:] == ks[:-1]
    if window_us <= 0:  # no correlation: every alert is its own incident, even with equal timestamps
        new[:] = True
    else:
        new[1:] = ~same_key | ((ts[1:] - ts[:-1]) > window_us)
    inc_sorted = np.cumsum(new) - 1
    out = np.empty(n, dtype=np.int64)
    out[order] = inc_sorted
    return out


class StreamingCorrelator:
    """The same rule, one alert at a time (what a SIEM would run): O(1) per alert."""

    def __init__(self, window_us):
        self.window, self.last, self.inc, self.n_inc = window_us, {}, {}, 0

    def add(self, t_us, key):
        prev = self.last.get(key)
        if prev is None or self.window <= 0 or t_us - prev > self.window:
            self.inc[key] = self.n_inc
            self.n_inc += 1
        self.last[key] = t_us
        return self.inc[key]


def incident_labels(incident, pred_type):
    """Majority predicted type per incident (the incident's reported attack type), per alert."""
    df = pd.DataFrame({"inc": incident, "t": pd.Series(pred_type).astype(str).to_numpy()})
    lab = df.groupby("inc")["t"].agg(lambda s: s.value_counts().index[0])
    return df["inc"].map(lab).to_numpy()


def incident_stats(incident, is_attack, episode=None, true_type=None, pred_type=None):
    """Alert reduction and incident composition; episode: attack-episode id per alert (-1 benign).
    With true_type / pred_type: incident purity = share of attack incidents holding more than one TRUE
    attack type, and incident type accuracy = majority predicted type == majority true type."""
    df = pd.DataFrame({"inc": incident, "att": np.asarray(is_attack, bool)})
    g = df.groupby("inc")["att"]
    n_alerts, n_inc = len(df), df["inc"].nunique()
    purity = g.mean()
    out = {"n_alerts": n_alerts, "n_incidents": n_inc,
           "alert_reduction_ratio": 1 - n_inc / n_alerts if n_alerts else np.nan,
           "compression": n_alerts / n_inc if n_inc else np.nan,
           "n_attack_incidents": int((purity > 0).sum()), "n_false_incidents": int((purity == 0).sum()),
           "attack_alert_reduction": 1 - (purity > 0).sum() / max(int(df["att"].sum()), 1),
           "false_alert_reduction": 1 - (purity == 0).sum() / max(int((~df["att"]).sum()), 1),
           "n_mixed_incidents": int(((purity > 0) & (purity < 1)).sum()),
           "incident_class_purity_mean": float(np.maximum(purity, 1 - purity).mean()) if n_inc else np.nan}
    if true_type is not None:
        a = pd.DataFrame({"inc": incident, "true": np.asarray(true_type, dtype=object),
                          "pred": np.asarray(pred_type, dtype=object) if pred_type is not None else None})[df["att"].to_numpy()]
        if len(a):
            n_true = a.groupby("inc")["true"].nunique()
            out["incident_purity"] = float((n_true > 1).mean())   # share of attack incidents mixing true types
            if pred_type is not None:
                maj = a.groupby("inc").agg(t=("true", lambda s: s.value_counts().index[0]),
                                          p=("pred", lambda s: s.value_counts().index[0]))
                out["incident_type_accuracy"] = float((maj["t"] == maj["p"]).mean())
    if episode is not None:
        e = pd.DataFrame({"inc": incident, "ep": episode})
        e = e[e["ep"] >= 0]
        per_ep = e.groupby("ep")["inc"].nunique()
        out["incidents_per_episode_median"] = float(per_ep.median()) if len(per_ep) else np.nan
        out["incidents_per_episode_max"] = int(per_ep.max()) if len(per_ep) else 0
    return out
