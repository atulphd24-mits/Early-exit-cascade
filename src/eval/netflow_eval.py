"""
Milestone 8, item 3: flow-level stress test on the NetFlow v3 datasets used in Paper 4 (NF-UNSW-NB15-v3,
NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3; configs/nf_*_v3.yaml; the v2 configs are an earlier, unreported run):
heuristic threshold sweep vs static conformal vs ACI on a
full-flow LightGBM. No early exit here: NetFlow records only have full-flow features.

Ordering: if a flow-start timestamp column exists (FLOW_START_MILLISECONDS in NetFlow v3) the split is
time-ordered; NetFlow v2 has no timestamp, so FILE ROW ORDER is used as a time proxy. Every output row
records which (`order_basis`). Split: within each attack family and within benign, the earliest 60%
train, next 10% val, 10% calib, last 20% test (same idea as the CIC per-family time cuts).
Features: the 43 NetFlow fields minus identifiers (IPs, ports) and the host fingerprints excluded in
the main experiments (TTL, TCP window).
Realised FAR is reported overall and per test period (10 contiguous blocks in time / row order).
ACI uses feedback from triaged alerts only, the label-free total-flow and corrected (total minus
triaged attack alerts) denominators, optionally bounded and with the attack-share skip guard (plus the
benign oracle for comparison) and traffic time when timestamps exist (update every aci_step_s, labels
aci_delay_s after the flow ends); without timestamps the delay is measured in flows.
"""

import glob
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.conformal.online import online_lambda
from src.conformal.split import _smoothed_pvalue
from src.eval.objectives import write_results

ID_COLS = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS",
           "FLOW_END_MILLISECONDS", "Label", "Attack", "Dataset"}
FINGERPRINT = {"MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT"}
TIME_COLS = ("FLOW_START_MILLISECONDS", "FLOW_START_MS", "TIMESTAMP")


def _read_csv(f):
    """Feature columns straight to float32 (features() casts to float32 anyway), addresses and labels as
    categoricals, parsed by pyarrow: pandas' parser peaks at 36 GB on NF-ToN-IoT-v3 (27.5M rows), this at 14 GB."""
    import pyarrow as pa
    import pyarrow.csv as pacsv
    text = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack", "Dataset"}
    types = {c: pa.dictionary(pa.int32(), pa.string()) if c in text
             else pa.int64() if c in TIME_COLS or c == "FLOW_END_MILLISECONDS" else pa.int8() if c == "Label"
             else pa.int32() if c in ("L4_SRC_PORT", "L4_DST_PORT") else pa.float32()
             for c in pd.read_csv(f, nrows=0).columns}
    table = pacsv.read_csv(f, convert_options=pacsv.ConvertOptions(column_types=types))
    return table.to_pandas(split_blocks=True, self_destruct=True)


def load(path):
    files = sorted(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)) or \
        sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no CSV / Parquet under {path}")
    read = pd.read_parquet if files[0].endswith(".parquet") else _read_csv
    df = pd.concat([read(f) for f in files], ignore_index=True)
    df["_row"] = np.arange(len(df))
    return df, files


def ordered_split(df, fractions=(0.6, 0.1, 0.1, 0.2)):
    tcol = next((c for c in TIME_COLS if c in df.columns), None)
    order_key = df[tcol].to_numpy() if tcol else df["_row"].to_numpy()
    basis = f"timestamp ({tcol})" if tcol else "file row order (no timestamp in this release)"
    fam = df["Attack"].astype(str).to_numpy() if "Attack" in df else np.where(df["Label"] == 1, "attack", "benign")
    split = np.empty(len(df), dtype=object)
    cuts = np.cumsum(fractions)[:-1]
    names = np.array(["train", "val", "calib", "test"], dtype=object)
    for f in np.unique(fam):
        idx = np.flatnonzero(fam == f)
        idx = idx[np.argsort(order_key[idx], kind="stable")]
        pos = np.arange(len(idx)) / max(len(idx), 1)
        split[idx] = names[np.searchsorted(cuts, pos, side="right")]
    return split, order_key, basis


def drop_benign_attacker_days(df, by_port=False):
    """Label-noise sensitivity: drop benign flows whose source address sent attack flows on the same
    (UTC) day; with by_port, only those to a destination port it attacked that day. On NF-ToN-IoT-v3
    such "benign" flows hit the attacked services (HTTP, FTP) during the password / XSS campaigns and
    score like those attacks. Without by_port the rule also drops the hosts' genuine benign traffic.
    Needs a timestamp column."""
    tcol = next((c for c in TIME_COLS if c in df.columns), None)
    if tcol is None:
        raise ValueError("drop_benign_attacker_days needs a flow timestamp (NetFlow v3)")
    day = df[tcol].to_numpy() // 86_400_000
    host_day = pd.Series(df["IPV4_SRC_ADDR"].astype(str).to_numpy()) + "|" + pd.Series(day).astype(str)
    if by_port:
        host_day += "|" + pd.Series(df["L4_DST_PORT"].astype(str).to_numpy())
    attack = df["Label"].astype(int).to_numpy() == 1
    drop = ~attack & host_day.isin(set(host_day[attack])).to_numpy()
    return df[~drop].reset_index(drop=True), int(drop.sum())


def features(df):
    cols = [c for c in df.columns if c not in ID_COLS and c not in FINGERPRINT and not c.startswith("_")
            and pd.api.types.is_numeric_dtype(df[c])]
    return df[cols].astype(np.float32), cols


def run_netflow(cfg, log=print):
    nc = cfg["netflow"]
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "netflow")
    os.makedirs(out, exist_ok=True)
    df, files = load(nc["path"])
    mode = nc.get("drop_benign_attacker_days")
    if mode:
        df, n_drop = drop_benign_attacker_days(df, by_port=mode == "host_day_port")
        df["_row"] = np.arange(len(df))
        log(f"[nf] dropped {n_drop:,} benign flows from attacking hosts on their attack days ({mode})")
    y = df["Label"].astype(int).to_numpy()
    split, order_key, basis = ordered_split(df)
    X, cols = features(df)
    log(f"[nf] {nc['path']}: {len(df):,} flows, {y.mean():.3f} attack, {len(cols)} features, order: {basis}")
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
    ca, te = np.flatnonzero(split == "calib"), np.flatnonzero(split == "test")
    te = te[np.argsort(order_key[te], kind="stable")]
    pc = b.predict(X.iloc[ca], num_iteration=b.best_iteration)
    pt = b.predict(X.iloc[te], num_iteration=b.best_iteration)
    yt = y[te]
    period = np.minimum((np.arange(len(te)) * nc["n_periods"]) // len(te), nc["n_periods"] - 1)
    ben_ref = np.sort(pc[y[ca] == 0])
    pval = _smoothed_pvalue(ben_ref, pt, np.random.default_rng(cfg["seed"] * 1000 + 901))
    rows = []

    def record(method, setting, alpha, alert, extra=None):
        for p in ["all", *range(nc["n_periods"])]:
            m = np.ones(len(yt), bool) if p == "all" else period == p
            ben = m & (yt == 0)
            fp = int((alert & ben).sum())
            rows.append({"dataset": cfg["name"], "order_basis": basis, "method": method, "setting": setting,
                         "alpha": alpha, "period": p, "n_benign": int(ben.sum()),
                         # a period without benign flows has no FAR (it used to count as 0)
                         "far": fp / ben.sum() if ben.any() else np.nan,
                         "far_over_alpha": fp / ben.sum() / alpha if alpha and ben.any() else np.nan,
                         "detection": float(alert[m & (yt == 1)].mean()) if (m & (yt == 1)).any() else np.nan,
                         "attack_share": float(yt[m].mean()), "n_flows": int(m.sum()), **(extra or {})})

    for h in nc["heuristic_sweep"]:
        record("heuristic threshold", f"p>={h:g}", np.nan, pt >= h)
    tcol = next((c for c in TIME_COLS if c in df.columns), None)
    if tcol:   # traffic-time clock: update every aci_step_s, labels arrive delay_s after the flow ends
        t_first = df[tcol].to_numpy(np.int64)[te] * 1000
        t_dec = (df["FLOW_END_MILLISECONDS"].to_numpy(np.int64)[te] * 1000
                 if "FLOW_END_MILLISECONDS" in df else t_first)
        step = int(nc["aci_step_s"] * 1e6)
        delays = [(f"delay {d:g} s", {"delay_s": d}, int(d * 1e6)) for d in nc["aci_delay_s"]]
    else:      # flow index as the clock when there are no timestamps
        t_first = t_dec = np.arange(len(te), dtype=np.int64)
        step = max(len(te) // nc["online_updates"], 1)
        delays = [(f"delay {d} updates", {"delay_updates": d}, d * step) for d in nc["delay_blocks"]]
    lo_f, hi_f = nc["aci_alpha_bounds"]
    skip_x = nc.get("aci_skip_attack_share", 0.9)
    # (denominator, bounded, skip update when triaged-attack alerts > skip_x of the slice)
    variants = [("total", False, False), ("corrected", False, False), ("corrected", True, False),
                ("corrected", True, True), ("corrected", False, True), ("benign", False, False)]
    for a in nc["alphas"]:
        record("static conformal", "-", a, pval <= a)
        for den, bounded, skip in variants:
            for name, extra, delay in delays:
                lam, _ = online_lambda(pval, yt, t_first, t_dec, a, a, "aci", delay, step, den,
                                       cfg["online"]["gamma"], lam_bounds=(lo_f * a, hi_f * a) if bounded else None,
                                       skip_attack_share=skip_x if skip else None)
                tag = (f"{den} denominator" + (f", alpha_t in [{lo_f:g}a, {hi_f:g}a]" if bounded else "")
                       + (f", skip if attack alerts > {skip_x:.0%}" if skip else ""))
                record("ACI", f"{name}, {tag}", a, pval <= lam,
                       {"denominator": den, "bounded": bounded, "skip": skip, **extra})
    res = pd.DataFrame(rows)
    write_results(res, os.path.join(out, "stress.csv"))
    per = res[res["period"] != "all"]
    keys = ["method", "setting", "alpha"]
    summ = per.groupby(keys, dropna=False).agg(
        far_mean=("far", "mean"), far_worst_period=("far", "max"), far_best_period=("far", "min"),
        detection_mean=("detection", "mean"), n_periods_no_benign=("far", lambda f: int(f.isna().sum())),
        attack_share_max=("attack_share", "max")).reset_index()
    worst = (per.sort_values("far", ascending=False, na_position="last").drop_duplicates(keys)
             [keys + ["attack_share"]].rename(columns={"attack_share": "attack_share_worst_period"}))
    summ = summ.merge(worst, on=keys, how="left")
    summ["dataset"], summ["order_basis"] = cfg["name"], basis
    write_results(summ, os.path.join(out, "stress_summary.csv"))
    pd.set_option("display.width", 220)
    log(summ.round(5).to_string(index=False))
    return res
