"""
Hooks for GPU deep early-detection baselines (Milestone 7; not required for the CPU pipeline).

A deep baseline implements DeepEarlyDetector and registers itself in REGISTRY. The Milestone 7
evaluation (src/eval/m7_eval.py) runs every name listed in the config key m7.deep that is
registered AND reports available(); others are skipped with a log line, so nothing blocks on them.

Contract (same inputs as Stage 1, so results are directly comparable):
  fit(train, val)            PrefixData splits (src/models/stage1_lgbm.py): per-packet arrays of the
                             first K_MAX packets, labels in .df["y"]; host-agnostic fields only
                             (payload, direction, flags, inter-arrival times), no IP lengths / windows.
  score(data, k) -> (p, idx) attack probability after packet k for the flows reaching k
  The evaluation then applies the same conformal thresholds and early-exit rule as the cascade.
"""


class DeepEarlyDetector:
    name = "base"

    @staticmethod
    def available():
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def fit(self, train, val, log=print):
        raise NotImplementedError

    def score(self, data, k):
        raise NotImplementedError


class AttentionRNNEarlyDetector(DeepEarlyDetector):
    """Placeholder: GRU over packet sequences with additive attention, one output per prefix length."""
    name = "attention_rnn"


class SmallTransformerEarlyDetector(DeepEarlyDetector):
    """Placeholder: 2-layer transformer encoder with causal masking over the first K_MAX packets."""
    name = "small_transformer"


REGISTRY = {c.name: c for c in (AttentionRNNEarlyDetector, SmallTransformerEarlyDetector)}


def implemented(cls):
    """True once a subclass overrides fit and score."""
    return cls.fit is not DeepEarlyDetector.fit and cls.score is not DeepEarlyDetector.score
