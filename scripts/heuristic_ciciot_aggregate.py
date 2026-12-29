"""
Aggregate scripts/heuristic_ciciot.py: means over 5 seeds, 95% block-bootstrap intervals (units = capture, file, 10-min
block, resampled within each capture as in scripts/ciciot_report.py, 2,000 paired draws) and the detection of the
static-CRC cascade at the same observed FAR. Writes results/paper4/tables/T11_heuristic_ciciot2023.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, REPO)
from scripts.ciciot_report import cfg_for, test_meta  # noqa: E402

SRC, DEC = "results/heuristic_ciciot2023", "results/ciciot2023/report/decisions"
SEEDS = (42, 1, 2, 3, 4)
ACTIVE_H = 21.8   # active test time (1-minute bins), as in T0b
STATIC = "cascade, static pooled CRC"

r = pd.concat([pd.read_csv(f"{SRC}/seed{s}.csv") for s in SEEDS])
g = r.groupby("method").mean(numeric_only=True).drop(columns="seed")
g = g.join(r.groupby("method")[["detection", "far"]].std(), rsuffix="_seed_sd")
g["false_alerts_per_24h_active"] = g["false_alerts"] / ACTIVE_H * 24

m = test_meta(cfg_for(42))
y, u = m["y"].to_numpy(), m["unit"].to_numpy()
nu, cap = u.max() + 1, m.groupby("unit")["capture"].first().to_numpy()
nb, na = np.bincount(u, y == 0, nu), np.bincount(u, y == 1, nu)
rng, W = np.random.default_rng(0), np.zeros((2000, nu))
for c in np.unique(cap):
    ix = np.flatnonzero(cap == c)
    W[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), 2000)


def alerts(method, seed):
    kind, v = method.split()[0], method.split()[-1]
    if kind == "heuristic":
        return np.load(f"{SRC}/alerts_seed{seed}.npz")[f"h{v}"]
    return np.load(f"{DEC}/seed{seed}.npz")[f"{STATIC}|{v}|alert"]


boot = {}
for method in g.index:
    st = np.mean([[np.bincount(u, a & (y == c), nu) for c in (1, 0)] for a in (alerts(method, s) for s in SEEDS)], 0)
    boot[method] = (W @ st[0] / (W @ na), W @ st[1] / (W @ nb))
    for name, x in zip(("detection", "far"), boot[method]):
        g.loc[method, [f"{name}_lo", f"{name}_hi"]] = np.percentile(x, [2.5, 97.5])

ref = boot["static CRC 0.01"][0]
for method in g.index:
    g.loc[method, ["detection_minus_static_1pct_lo", "detection_minus_static_1pct_hi"]] = np.percentile(boot[method][0] - ref, [2.5, 97.5])
cur = pd.concat([pd.read_csv(f"{DEC}/seed{s}_curve.csv").assign(seed=s) for s in SEEDS])
cur = cur[cur["cascade"] == STATIC]
for method in [x for x in g.index if x.startswith("heuristic")]:
    v = []
    for s in SEEDS:
        c = cur[cur["seed"] == s].sort_values("cascade_far")
        f = r[(r["seed"] == s) & (r["method"] == method)]["far"].iloc[0]
        v.append(np.interp(np.log(f), np.log(c["cascade_far"].clip(1e-9)), c["cascade_detection"]))
    g.loc[method, "static_crc_detection_at_same_far"] = np.mean(v)
g.insert(0, "n_seeds", r.groupby("method")["seed"].nunique())
out = "results/paper4/tables/T11_heuristic_ciciot2023.csv"
g.reset_index().to_csv(out, index=False, float_format="%.6g")
print(g.round(4).to_string())
print(out)
