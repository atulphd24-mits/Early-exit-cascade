"""YAML config loading. An experiment config names its parent with `extends:` and overrides keys."""

import copy
import os
import random

import numpy as np
import yaml


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _load(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(_load(os.path.join(os.path.dirname(path), parent)), cfg)
    return cfg


def load_config(path: str) -> dict:
    """The experiment name (output folder) is the config's own `name:` or its file stem,
    never a parent's."""
    with open(path) as f:
        own = yaml.safe_load(f) or {}
    cfg = _load(path)
    cfg["name"] = own.get("name") or os.path.splitext(os.path.basename(path))[0]
    return cfg


def data_dir(cfg: dict) -> str:
    """Processed-data folder. Each post-close grace period is a separate flow table; grace 0
    (CICFlowMeter behaviour) keeps the original folder name."""
    grace = cfg["flows"].get("post_close_grace_s", 0) or 0
    tag = cfg["dataset"] + (f"_g{grace:g}" if grace else "")
    dedup = cfg["flows"].get("dedup_window_us", 0)
    tag += f"_dd{dedup:g}" if dedup else ""   # duplicate-frame removal is a separate flow table too
    rst = cfg["flows"].get("dedup_rst_window_us")
    tag += f"r{rst:g}" if dedup and rst is not None and rst != dedup else ""
    return os.path.join(cfg["paths"]["processed"], tag)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
