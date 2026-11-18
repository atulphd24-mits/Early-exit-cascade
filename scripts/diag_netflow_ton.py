"""NF-ToN-IoT-v3 diagnosis: rebuild the netflow_eval model (seed 42) and explain the test periods whose
benign FAR is far above alpha (split time ranges, score saturation, who the false alarms are, feature shift).
Usage: python scripts/diag_netflow_ton.py [config]"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np, pandas as pd, lightgbm as lgb
from src.config import load_config
from src.eval.netflow_eval import load, ordered_split, features
from src.conformal.split import _smoothed_pvalue

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/nf_ton_iot_v3.yaml"); nc = cfg["netflow"]
df, _ = load(nc["path"])
y = df["Label"].astype(int).to_numpy()
split, key, basis = ordered_split(df)
X, cols = features(df)
print("order:", basis, "| features:", len(cols))

# 1. Time layout of each split, overall and per family
t = pd.to_datetime(df["FLOW_START_MILLISECONDS"], unit="ms")
lay = pd.DataFrame({"fam": df["Attack"].astype(str), "split": split, "t": t})
print("\n== time range per split (benign only)")
print(lay[lay.fam.str.lower() == "benign"].groupby("split")["t"].agg(["min", "max", "count"]))
print("\n== flows per family per split")
print(lay.groupby(["fam", "split"]).size().unstack(fill_value=0))

# 2. Same model as netflow_eval
rng = np.random.default_rng(cfg["seed"])
tr = np.flatnonzero(split == "train")
if len(tr) > nc["train_cap"]:
    tr = np.sort(rng.choice(tr, nc["train_cap"], replace=False))
va = np.flatnonzero(split == "val")
if len(va) > nc["train_cap"] // 4:
    va = np.sort(rng.choice(va, nc["train_cap"] // 4, replace=False))
model = lgb.LGBMClassifier(**cfg["stage2"]["params"], random_state=cfg["seed"], verbose=-1)
model.fit(X.iloc[tr], y[tr], eval_X=X.iloc[va], eval_y=y[va],
          callbacks=[lgb.early_stopping(cfg["stage2"]["early_stopping"], verbose=False)])
b = model.booster_
print("\n== best_iteration:", b.best_iteration, "of", cfg["stage2"]["params"]["n_estimators"])

ca, te = np.flatnonzero(split == "calib"), np.flatnonzero(split == "test")
te = te[np.argsort(key[te], kind="stable")]
pc = b.predict(X.iloc[ca], num_iteration=b.best_iteration)
pt = b.predict(X.iloc[te], num_iteration=b.best_iteration)
yt = y[te]
period = np.minimum((np.arange(len(te)) * nc["n_periods"]) // len(te), nc["n_periods"] - 1)
ben_ref = np.sort(pc[y[ca] == 0])
pval = _smoothed_pvalue(ben_ref, pt, np.random.default_rng(cfg["seed"] * 1000 + 901))
alert = pval <= 0.01

# 3. Score distributions
q = [0.5, 0.9, 0.99, 0.999, 1.0]
print("\n== score quantiles: calib benign", np.round(np.quantile(pc[y[ca] == 0], q), 4))
print("== score quantiles: test benign ", np.round(np.quantile(pt[yt == 0], q), 4))
print("== distinct score values: calib benign", len(np.unique(pc[y[ca] == 0].round(6))),
      "| max score overall", round(float(max(pc.max(), pt.max())), 4))

# 4. Per period: time span and benign FAR
tt = t.iloc[te].to_numpy()
per = pd.DataFrame({"period": period, "t": tt, "y": yt, "alert": alert, "fam": df["Attack"].astype(str).to_numpy()[te]})
g = per.groupby("period").agg(t0=("t", "min"), t1=("t", "max"), n=("y", "size"), attack=("y", "mean"))
g["far"] = per[per.y == 0].groupby("period")["alert"].mean()
print("\n== test periods\n", g)

# 5. Who are the false alarms? Benign test flows in bad periods (3,4,5) vs calib benign
bad = (yt == 0) & np.isin(period, [3, 4, 5])
fp = bad & alert
sub = df.iloc[te]
cb = df.iloc[ca][y[ca] == 0]
for c in ["PROTOCOL", "L7_PROTO", "L4_DST_PORT", "IPV4_SRC_ADDR", "IPV4_DST_ADDR"]:
    print(f"\n== {c}: top values among false alarms (periods 3-5), share in FP vs calib benign")
    a = sub[c][fp].value_counts(normalize=True).head(8)
    cbn = cb[c].value_counts(normalize=True)
    print(pd.DataFrame({"fp_share": a, "calib_benign_share": cbn.reindex(a.index).fillna(0)}).round(4))

# 6. Which features shifted most (calib benign vs FP flows), by standardized mean difference
imp = pd.Series(b.feature_importance("gain"), index=cols).sort_values(ascending=False)
Xc, Xf = X.iloc[ca][y[ca] == 0], X.iloc[te][fp]
smd = ((Xf.mean() - Xc.mean()) / (Xc.std() + 1e-9)).abs()
print("\n== top features by gain, with shift (|SMD|) between calib benign and false alarms")
print(pd.DataFrame({"gain_share": (imp / imp.sum()).round(4), "smd": smd.reindex(imp.index).round(2)}).head(15))

# 7. Label check: do FP flows look like attack flows from training? (nearest attack family by score region)
print("\n== attack families in test with mean score", per[per.y == 1].assign(s=pt[yt == 1]).groupby("fam")["s"].agg(["size", "mean"]).round(3))
