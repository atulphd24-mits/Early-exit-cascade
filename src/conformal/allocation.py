"""
Split the cascade-wide false-alarm budget alpha (and the miss budget delta) across exits.

A benign flow can alert at any Stage 1 exit k = 1..K or at Stage 2, so by the union bound
  P(alert anywhere | benign) <= sum_k alpha_k + alpha_s2 = alpha.
The split is a design choice: "front" spends more budget at early packets (faster alerts),
"back" saves it for later packets where scores are sharper. The data-driven alternative
(one threshold shift tuned with conformal risk control on the whole cascade) is
src/conformal/crc.py (Milestone 5), since it needs the cascade simulator.
"""

import numpy as np


def _weights(scheme, k_max, ratio):
    i = np.arange(k_max)
    if scheme == "uniform":
        w = np.ones(k_max)
    elif scheme == "front":
        w = ratio ** i
    elif scheme == "back":
        w = ratio ** (k_max - 1 - i)
    else:
        raise ValueError(f"unknown allocation {scheme}")
    return w / w.sum()


def allocate(alpha, k_max, scheme="uniform", stage2_share=0.5, ratio=0.8):
    """-> ({k: alpha_k} for k = 1..k_max, alpha_stage2); the parts sum to alpha."""
    s1 = alpha * (1 - stage2_share)
    w = _weights(scheme, k_max, ratio)
    return {k + 1: float(s1 * w[k]) for k in range(k_max)}, float(alpha * stage2_share)
