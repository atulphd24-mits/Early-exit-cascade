"""Offline (batch) Stage 1 decisions for every flow and exit, used before the streaming replay."""

import numpy as np

from src.conformal.allocation import allocate
from src.conformal.split import WAIT, conformal_from_config


def calibrate_exits(model, cal, cfg):
    """Static class-conditional conformal per exit, fitted on the calibration flows reaching k."""
    k_max, cc = cfg["flows"]["k_max"], cfg["conformal"]
    a_k, a_s2 = allocate(cc["alpha"], k_max, cc["allocation"], cc["alpha_stage2_share"])
    d_k, _ = allocate(cc["delta"], k_max, cc["allocation"], 0.0)
    exits = {}
    for k in range(1, k_max + 1):
        X, idx = cal.at(k)
        exits[k] = conformal_from_config(cfg, offset=k).fit(model.predict(k, X), cal.df["y"].to_numpy()[idx],
                                                             a_k[k], d_k[k])
    return exits, a_s2


def decision_matrix(model, data, exits, k_max):
    """(n_flows, k_max) Stage 1 decisions and scores; WAIT / NaN where the flow has fewer than k packets."""
    n = len(data.df)
    dec = np.full((n, k_max), WAIT, dtype=np.int8)
    score = np.full((n, k_max), np.nan, dtype=np.float32)
    for k in range(1, k_max + 1):
        X, idx = data.at(k)
        p = model.predict(k, X)
        score[idx, k - 1] = p
        dec[idx, k - 1] = exits[k].decide(p)
    return dec, score
