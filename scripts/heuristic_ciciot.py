"""
Heuristic cascade (fixed confidence cut-offs) on CIC-IoT-2023: saved Stage 1 / Stage 2 models, test split only, scored
in chunks (peak about 12 GB). No training. Same splits, labels and episode rules as scripts/ciciot_report.py.

  python scripts/heuristic_ciciot.py 42 1 2 3 4     -> results/heuristic_ciciot2023/{seed*.csv,alerts_seed*.npz}
  python scripts/heuristic_ciciot_aggregate.py      -> results/paper4/tables/T11_heuristic_ciciot2023.csv

Alert at p >= h, dismiss at p <= 1 - h, Stage 2 alerts at 0.5 (as in T6).
"""
import os, sys, time, resource
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "results/heuristic_ciciot2023"
os.chdir(REPO); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, REPO); sys.dont_write_bytecode = True
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from scripts.ciciot_report import cfg_for, test_meta
from src.baselines.simple import heuristic_cascade
from src.config import data_dir
from src.data.ambiguous import drop_ambiguous
from src.data.ciciot import BENIGN_FOLDER
from src.models.stage1_lgbm import PrefixData, Stage1
from src.models.stage2_hybrid import Stage2, stage2_features
SW = [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
CH, TH = 200_000, 8
seeds = [int(s) for s in sys.argv[1:]]
cfg = cfg_for(seeds[0]); K = cfg["flows"]["k_max"]; fc = cfg["features"]; fs = fc.get("set", "all")
path = os.path.join(data_dir(cfg), "flows_labelled.parquet"); names = pq.read_schema(path).names
pk = [f"{n}_{i}" for n in ("t","size","pay","dir","flags","hdr","win") for i in range(1, K+1)]
cols = ["first_ts_us","last_ts_us","n_pkts","proto","src_ip","dst_ip","dst_port","y","family","split","end_reason"] + pk + \
    [c for c in names if c.startswith("ff_")] + [c for c in ("ambiguous",) if c in names]
df = pd.read_parquet(path, columns=cols, filters=[("split", "==", "test")])
df = drop_ambiguous(df, cfg); df = df[df["split"] == "test"].reset_index(drop=True)
meta = test_meta(cfg)
y = df["y"].to_numpy()
assert len(df) == len(meta) and np.array_equal(meta["y"].to_numpy(), y) and np.array_equal(meta["first_ts_us"].to_numpy(), df["first_ts_us"].to_numpy())
bf = (meta["capture"] == BENIGN_FOLDER).to_numpy()
print("test", len(df), "attack", int(y.sum()), "Benign_Final benign", int((bf & (y == 0)).sum()), flush=True)
n = len(df); t = np.empty((n, K), np.float64)
base = {"first": df["first_ts_us"].to_numpy(np.int64), "last": df["last_ts_us"].to_numpy(np.int64), "end": df["end_reason"].to_numpy(),
        "n_reach": np.minimum(df["n_pkts"].to_numpy(), K)}
ep = meta["episode"].to_numpy()
def met(alert, tdec):
    b = y == 0
    e = pd.DataFrame({"ep": ep, "hit": alert & (y == 1), "t": np.where(alert & (y == 1), tdec, np.iinfo(np.int64).max), "f": base["first"]})
    e = e[e.ep >= 0].groupby("ep").agg(hit=("hit", "any"), t=("t", "min"), f=("f", "min"))
    return {"detection": alert[y == 1].mean(), "far": alert[b].mean(), "far_benign_final": alert[b & bf].mean(), "far_background": alert[b & ~bf].mean(),
            "false_alerts": int(alert[b].sum()), "episode_detection": e.hit.mean(), "episode_ttd_median_s": float(((e.t - e.f)[e.hit] / 1e6).median())}
for seed in seeds:
    t0 = time.time(); cfg = cfg_for(seed); res = os.path.join(cfg["paths"]["results"], cfg["name"])
    s1 = Stage1.load(os.path.join(res, "stage1", "models", "per_k"))
    s2 = Stage2.load(os.path.join(res, "stage2", "model"), score=cfg["stage2"].get("score", "fused"))
    S = np.full((n, K), np.nan); f2 = np.empty(n)
    for a in range(0, n, CH):
        c = df.iloc[a:a+CH].reset_index(drop=True); pd_ = PrefixData(c, K, fc["use_dst_port"], fc.get("drop", []), fs)
        t[a:a+CH] = pd_.arrays["t"]
        for k in range(1, K+1):
            X, idx = pd_.at(k)
            if len(idx): S[a+idx, k-1] = s1.predict(k, X, num_threads=TH)
        f2[a:a+CH] = s2.score(stage2_features(c, fs), num_threads=TH)
    test = dict(base, S=S, fused=f2, t=t, y=y)
    print(f"seed {seed} scored {time.time()-t0:.0f}s, Stage 2 test AUC {roc_auc_score(y, f2):.6f}, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True)
    rows, keep = [], {}
    d = np.load(f"results/ciciot2023/report/decisions/seed{seed}.npz")
    for al in ("0.001", "0.01"):
        key = f"cascade, static pooled CRC|{al}"
        rows.append({"seed": seed, "method": f"static CRC {al}", **met(d[key+"|alert"], d[key+"|tdec"])})
    fcg = cfg["flows"]
    for h in SW:
        al, td, ek, st = heuristic_cascade(test, h, round(1-h, 6), cfg["m7"]["heuristic_stage2"], f2, fcg["post_close_grace_s"], fcg["idle_timeout_s"])
        rows.append({"seed": seed, "method": f"heuristic {h}", **met(al, td), "to_stage2": float((st == 2).mean())}); keep[f"h{h}"] = al
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/seed{seed}.csv", index=False); np.savez_compressed(f"{OUT}/alerts_seed{seed}.npz", **keep)
    print(r.round(5).to_string(index=False), flush=True); print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
