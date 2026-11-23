"""
External baselines for Paper 4, re-run on our deduplicated, time-ordered CIC-IDS2017 splits and scored with the
cascade's own metrics (src/eval/m7_eval.py): same test flows, decision-time rule, episodes and CPU-free metrics.

guida_rf   Guida et al., "Shortcut Learning in Early Intrusion Detection" (IEEE TPS 2026),
           github.com/micheleguidaa/early-nids-artifact (MIT). Their random forest (100 trees, unlimited depth,
           class_weight balanced, multi-class over attack families + benign) on the first k packets of every flow,
           k = 1..5; flows shorter than k keep all their packets (their build_packet_abs_cut). Changes: our
           host-agnostic prefix features instead of their CICFlowMeter-style aggregates; our time-ordered splits
           instead of a stratified random 75/25 split; the training rows of our per-k Stage 1 (stage1.per_k
           train_cap, min_per_family) instead of all flows; NaN kept (sklearn RF handles it) instead of dropping
           non-finite rows; families with < 100 flows kept. The attack score 1 - P(benign) is thresholded by the
           same class-conditional conformal rule as the cascade's baselines, at the same alpha (alpha-matched
           FAR). A flow reaching packet k is decided at packet k; a shorter flow at its end (+ grace / idle), the
           cascade's rule, because a live detector cannot know a flow has ended before then.
triage     TRIAGE, github.com/Haj4li/triage-ids (MIT), vendored verbatim (src/baselines/vendor/triage_ids.py):
           RF Stage 1 with an RCPS escalation threshold (Hoeffding-Bentkus, delta = 0.01, gamma = 0.1), LightGBM
           Stage 2 (binary + multi-class with conformal sets, alpha = 0.05), analyst tier for ambiguous sets under
           a 2% budget. Their defaults throughout (delta = 0.01), plus delta = 5e-4, their article's
           second CIC-IDS2017 operating point (delta = 0.01 escalates nothing there). Changes (adapter only): full-flow features are our host-agnostic
           Stage 2 features (src/models/stage2_hybrid.stage2_features) instead of CICFlowMeter CSV columns; train =
           our train split (no 400k stratified cap), cal1 / cal2 = random halves of our calib split, test = our test
           split (time-ordered, instead of their stratified i.i.d. split). Reported with the analyst (2% budget,
           an error-free analyst returns the true label, as in their main run) and without (budget 0: ambiguous
           flows take Stage 2's answer). No alpha: TRIAGE controls the miss rate, not the false-alarm rate, so its
           realised FAR is reported as is. Decisions at flow end (+ grace / idle); analyst time not included.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.baselines.simple import conformal_alert, end_time
from src.data.pcap_flows import packet_arrays
from src.data.prefix_features import prefix_features
from src.eval.m6_eval import episode_ids
from src.eval.m7_eval import classification_metrics, response_metrics
from src.eval.objectives import write_results
from src.eval.stage2_eval import load_all
from src.models.stage1_lgbm import sample_rows
from src.models.stage2_hybrid import stage2_features

GUIDA_K = (1, 2, 3, 4, 5)
BENIGN = "Benign"


def flow_meta(df, k_max):
    arrays = packet_arrays(df, k_max)
    n = df["n_pkts"].to_numpy()
    return {"y": df["y"].to_numpy(), "family": df["family"].to_numpy(), "first": df["first_ts_us"].to_numpy(np.int64),
            "last": df["last_ts_us"].to_numpy(np.int64), "end": df["end_reason"].to_numpy(), "t": arrays["t"],
            "arrays": arrays, "n_pkts": n, "proto": df["proto"].to_numpy(), "n_reach": np.minimum(n, k_max)}


def cutoff_features(d, k, feature_set, rows=None):
    """Features of the first k packets of each flow (all packets of shorter flows), one row per flow, in flow
    order. Built from our per-k prefix features: a flow with n < k packets gets its features at n."""
    rows = np.arange(len(d["y"])) if rows is None else np.asarray(rows)
    n = d["n_pkts"][rows]
    parts, where = [], []
    for kk in range(1, k + 1):
        sel = rows[n >= k] if kk == k else rows[n == kk]
        if len(sel) == 0:
            continue
        X, idx = prefix_features({f: v[sel] for f, v in d["arrays"].items()}, d["n_pkts"][sel], d["proto"][sel],
                                 kk, None, feature_set)
        parts.append(X)
        where.append(sel[idx])
    cols = parts[-1].columns
    X = pd.concat([p.reindex(columns=cols) for p in parts], ignore_index=True)
    pos = np.concatenate(where)
    order = np.argsort(pos, kind="stable")
    assert np.array_equal(pos[order], np.sort(rows)), "every flow must have exactly one row"
    return X.iloc[order].reset_index(drop=True)


def guida_rf(split, cfg, log=print):
    """Rows (one per k and alpha) for the Guida et al. random forest at alpha-matched FAR."""
    seed, fc = cfg["seed"], cfg["flows"]
    k_max, fset = fc["k_max"], cfg["features"].get("set", "all")
    grace, idle = fc["post_close_grace_s"], fc["idle_timeout_s"]
    pk = cfg["stage1"]["per_k"]
    d = {s: flow_meta(split[s], k_max) for s in ("train", "calib", "test")}
    test, cal = d["test"], d["calib"]
    ep = episode_ids(test, cfg["splits"]["episode_gap_s"])
    threads = int(os.environ.get("EEC_THREADS", cfg["stage1"]["params"].get("n_jobs", 16)))
    rows = []
    for k in GUIDA_K:
        rng = np.random.default_rng(seed * 1000 + 800 + k)
        tr_rows = sample_rows(d["train"]["family"], pk["train_cap"], cfg["stage1"]["min_per_family"], rng)
        Xtr = cutoff_features(d["train"], k, fset, tr_rows)
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=threads, random_state=seed,
                                    max_depth=None)   # Guida et al. train_rf()
        rf.fit(Xtr, d["train"]["family"][np.sort(tr_rows)])
        fit_s = time.time() - t0
        b = list(rf.classes_).index(BENIGN)
        score = {s: 1.0 - rf.predict_proba(cutoff_features(d[s], k, fset))[:, b] for s in ("calib", "test")}
        log(f"[ext] guida_rf k={k}: {len(tr_rows):,} training flows, {Xtr.shape[1]} features, fit {fit_s:.0f} s")
        reached = test["n_pkts"] >= k
        r = np.arange(len(reached))
        kk = np.minimum(k, test["n_pkts"])
        t_dec = np.where(reached, test["first"] + test["t"][r, np.minimum(k, k_max) - 1].astype(np.int64),
                         end_time(test, grace, idle))
        for alpha in cfg["m7"]["alphas"]:
            alert = conformal_alert(score["calib"], cal["y"], score["test"], alpha, seed * 1000 + 810 + k)
            rows.append(_row("guida_rf", f"k={k}", alpha, alert, test, t_dec, kk, ep, cfg,
                             fit_s=fit_s, n_train=len(tr_rows)))
    return rows


def triage(split, cfg, log=print):
    """Rows for TRIAGE with (2% budget) and without the analyst tier, at its own (miss-rate) operating point."""
    from src.baselines.vendor import triage_ids as T
    seed, fc = cfg["seed"], cfg["flows"]
    fset = cfg["features"].get("set", "all")
    grace, idle = fc["post_close_grace_s"], fc["idle_timeout_s"]
    T.CONFIG["verbose"] = False
    families = sorted(set().union(*(split[s]["family"].unique() for s in ("train", "calib", "test"))))
    code = {f: i for i, f in enumerate(families)}
    X = {s: stage2_features(split[s], fset) for s in ("train", "calib", "test")}
    yb = {s: split[s]["y"].to_numpy().astype(np.int8) for s in X}
    ym = {s: split[s]["family"].map(code).to_numpy() for s in X}
    T.set_seed(seed)
    pre = T.Preprocessor().fit(X["train"])
    Z = {s: pre.transform(v) for s, v in X.items()}
    perm = np.random.default_rng(seed).permutation(len(Z["calib"]))     # as their make_splits
    c1, c2 = np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])
    n_classes = len(np.unique(ym["train"]))
    t0 = time.time()
    cas = T.TriageCascade(seed, n_classes).fit(Z["train"], yb["train"], ym["train"])
    cas.calibrate(Z["calib"][c1], yb["calib"][c1], Z["calib"][c2], ym["calib"][c2], signal="u_total")
    fit_s = time.time() - t0
    log(f"[ext] triage: lambda1 {cas.lambda1:.4f}, feasible {cas.rcps_info['feasible']}, fit {fit_s:.0f} s")
    test = flow_meta(split["test"], fc["k_max"])
    ep = episode_ids(test, cfg["splits"]["episode_gap_s"])
    u1 = cas.stage1.predict_uncertainty(Z["test"])
    t_dec = end_time(test, grace, idle)
    rows = []
    # delta = 0.01 is their default; on CIC-IDS2017 it escalates nothing (their article reports the same), so
    # delta = 5e-4, the second CIC-IDS2017 operating point in their article, is run too
    for delta in (T.CONFIG["delta_stage1"], 5e-4):
        info = cas.lambda_for_delta(delta)
        cleared = u1["u_total"] <= info["lambda"]
        for name, budget in (("analyst 2%", T.CONFIG["analyst_budget"]), ("no analyst", 0.0)):
            out = cas.run(Z["test"], yb["test"], ym["test"], analyst_budget=budget, u1=u1, lambda1=info["lambda"])
            alert = out["final_bin"].astype(bool)
            rows.append(_row("triage", f"delta={delta:g}, {name}", np.nan, alert, test, t_dec, test["n_pkts"], ep,
                             cfg, fit_s=fit_s, n_train=len(Z["train"]), escalated=len(out["escalated"]) / len(alert),
                             deferred_to_analyst=len(out["deferred"]) / len(alert),
                             stage1_test_risk=float(np.mean((yb["test"] == 1) & (u1["pred"] == 0) & cleared)),
                             delta=delta, lambda1=info["lambda"], rcps_feasible=bool(info["feasible"])))
    return rows


def _row(name, variant, alpha, alert, test, t_dec, packets, ep, cfg, **extra):
    y = test["y"]
    return {"baseline": name, "variant": variant, "alpha": alpha, **classification_metrics(alert, y),
            "far": float(alert[y == 0].mean()), "far_over_alpha": float(alert[y == 0].mean()) / alpha if alpha else np.nan,
            "false_alerts_per_day": int((alert & (y == 0)).sum()) / cfg["m7"]["test_days"],
            **response_metrics(alert, y, t_dec, test["first"], np.asarray(packets), ep), **extra}


def run_external(cfg, log=print, which=("guida_rf", "triage")):
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "external")
    os.makedirs(out, exist_ok=True)
    split = load_all(cfg)
    rows = []
    if "guida_rf" in which:
        rows += guida_rf(split, cfg, log)
    if "triage" in which:
        rows += triage(split, cfg, log)
    df = pd.DataFrame(rows)
    write_results(df, os.path.join(out, "external_baselines.csv"))
    pd.set_option("display.width", 250)
    log(df[df["alpha"].isin([0.001, 0.01]) | df["alpha"].isna()][
        ["baseline", "variant", "alpha", "detection", "far", "false_alerts_per_day", "episode_detection",
         "episode_ttd_median_s", "ttd_flow_median_s"]].round(5).to_string(index=False))
    return df
