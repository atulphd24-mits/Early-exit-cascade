"""
Online control of the cascade-wide false-alarm rate (Milestone 8, item 1c).

The knob is the cascade's lambda (src/conformal/crc.py: a flow alerts iff lambda >= lam*_i). The
controllers start from the static CRC lambda and update log(lambda) every `step_us` from the error
they can observe in deployment:

  * only ALERTED flows get a label (analyst triage), after `delay_us`; non-alerted flows never do;
  * at update time T the controller looks at the flows decided in [T - delay - step, T - delay):
    their alerts have all been triaged, so the false alerts among them are known;
  * denominator "total": all flows decided in that slice (label-free, assumes benign ~ total);
    denominator "corrected": total minus the alerts triaged as attacks (label-free: only alerted flows
      are labelled), so attack-heavy slices no longer read as a near-zero false-alarm rate;
    denominator "benign": benign flows in the slice (oracle, only to measure the approximation).
  lam_bounds = (lo, hi) optionally clips lambda (for p-value thresholds: the online alpha_t) to [lo, hi].
  skip_attack_share = X optionally skips an update when alerts triaged as attacks are more than X of the
    slice (label-free): such slices carry almost no benign flows, so their observed error says little.

  ACI (Gibbs & Candes, 2021):      theta <- theta + gamma * (alpha - e) / alpha
  conformal PID (Angelopoulos, Candes & Tibshirani, 2023), P + saturated I:
                                   theta  = theta0 + kp * (alpha - e)/alpha + ki * clip(sum_i (alpha - e_i)/alpha)
theta = log(lambda), clipped to theta0 +/- max_log_step. Slices without flows are skipped.
"""

import numpy as np


def online_lambda(lam_star, y, t_first, t_dec, lam0, alpha, controller, delay_us, step_us,
                  denominator="total", gamma=0.1, kp=0.2, ki=0.05, i_max=20.0, max_log_step=6.0,
                  lam_bounds=None, skip_attack_share=None):
    """lambda per flow (by the window of its first packet) and the per-update trace."""
    if not np.isfinite(lam0) or lam0 <= 0:
        lam0 = alpha * 1e-3
    theta0 = theta = np.log(lam0)
    lo, hi = (theta0 - max_log_step, theta0 + max_log_step)
    if lam_bounds is not None:
        lo, hi = max(lo, np.log(lam_bounds[0])), min(hi, np.log(lam_bounds[1]))
    integ = 0.0
    t0 = int(t_first.min())
    win = (t_first - t0) // step_us
    n_win = int(win.max()) + 1
    lam = np.empty(len(t_first))
    alert_by_lam = lambda l, sel: lam_star[sel] <= l
    # decision slice of each flow, for feedback
    dec_win = (t_dec - t0) // step_us
    order = np.argsort(win, kind="stable")
    starts = np.searchsorted(win[order], np.arange(n_win + 1))
    alerts = np.zeros(len(t_first), bool)
    trace = []
    lag = int(np.ceil(delay_us / step_us))
    for w in range(n_win):
        # feedback: flows decided in slice (w - lag - 1) are fully triaged by the start of window w
        fb = w - lag - 1
        if fb >= 0:
            sel = dec_win == fb
            n_sel = int(sel.sum())
            n_att_alert = int((alerts[sel] & (y[sel] == 1)).sum())
            skip = skip_attack_share is not None and n_sel and n_att_alert > skip_attack_share * n_sel
            den = (0 if skip else n_sel if denominator == "total" else n_sel - n_att_alert
                   if denominator == "corrected" else int((sel & (y == 0)).sum()))
            if skip:
                trace.append({"window": w, "feedback_window": fb, "skipped": True, "lambda": float(np.exp(theta))})
            if den > 0:
                e = (alerts[sel] & (y[sel] == 0)).sum() / den
                err = (alpha - e) / alpha
                if controller == "aci":
                    theta = theta + gamma * err
                else:
                    integ = float(np.clip(integ + err, -i_max, i_max))
                    theta = theta0 + kp * err + ki * integ
                theta = float(np.clip(theta, lo, hi))
                trace.append({"window": w, "feedback_window": fb, "observed_error": e, "lambda": float(np.exp(theta))})
        idx = order[starts[w]:starts[w + 1]]
        if len(idx):
            lam[idx] = np.exp(theta)
            alerts[idx] = alert_by_lam(np.exp(theta), idx)
    return lam, trace
