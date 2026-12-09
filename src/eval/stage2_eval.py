"""
Milestone 4: train and evaluate Stage 2 (LightGBM + benign autoencoder, fused).

Reported on the test split:
  * all flows (= the "Stage 2 alone" baseline): ROC / PR AUC of LightGBM, autoencoder and fused
    score; false-alarm and detection rate at the conformal threshold (budget alpha_S2);
  * the flows the Stage 1 cascade escalates (still ambiguous at k_max, or ending ambiguous),
    with the threshold calibrated on all calib flows vs on the escalated calib flows only;
  * per-family detection, and single-flow latency on one thread.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.cascade.offline import calibrate_exits, decision_matrix
from src.cascade.policy import STAGE2, early_exit
from src.config import data_dir
from src.data.ambiguous import drop_ambiguous
from src.conformal.split import ALERT, conformal_from_config
from src.eval.calib_diagnostics import calibration_diagnostics, to_markdown
from src.eval.plots import MARKERS, SERIES, plt, save
from src.models.stage1_lgbm import PrefixData, Stage1
from src.models.stage2_hybrid import Stage2, stage2_features
from src.eval.objectives import write_results
from src.eval.timing_env import provisional_columns


def load_all(cfg):
    import pyarrow.parquet as pq
    path = os.path.join(data_dir(cfg), "flows_labelled.parquet")
    names = pq.read_schema(path).names
    k_max = cfg["flows"]["k_max"]
    pk = [f"{n}_{i}" for n in ("t", "size", "pay", "dir", "flags", "hdr", "win") for i in range(1, k_max + 1)]
    cols = ["first_ts_us", "last_ts_us", "n_pkts", "proto", "src_ip", "dst_ip", "dst_port", "y", "family", "split",
            "end_reason"] + pk + \
        [c for c in names if c.startswith("ff_")] + [c for c in ("ambiguous",) if c in names]
    df = drop_ambiguous(pd.read_parquet(path, columns=cols), cfg)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "calib", "test")}


def _alerts(cfg, sc, yc, st, alpha, p2c, p2t, offset):
    """Conformal alerts with the configured tie mode (p2 = autoencoder error, used by "lex")."""
    conf = conformal_from_config(cfg, offset).fit(sc, yc, alpha, 0.0, p2=p2c)
    return conf.decide(st, p2t) == ALERT


def _rates(alert, y):
    return {"far": alert[y == 0].mean() if (y == 0).any() else np.nan,
            "detection_rate": alert[y == 1].mean() if (y == 1).any() else np.nan,
            "false_alarms_per_10k_benign": 1e4 * alert[y == 0].mean() if (y == 0).any() else np.nan}


def _auc(y, s):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return roc_auc_score(y, s), average_precision_score(y, s)


def latency(model, X, n=2000, seed=0):
    torch.set_num_threads(1)
    rows = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
    Xn = X.to_numpy(np.float32)
    parts = {"lgbm": [], "ae": [], "total": []}
    for r in rows:
        x = Xn[r:r + 1]
        t0 = time.perf_counter_ns()
        p = model.lgbm.predict(x, num_iteration=model.lgbm.best_iteration, num_threads=1)
        t1 = time.perf_counter_ns()
        if hasattr(model, "ae"):   # fused Stage 2; loaded with score="lgbm" there is no AE: ae = 0, total = lgbm
            e = model.ae.score(x)
            t2 = time.perf_counter_ns()
            model.fuse(np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))), np.log(e + 1e-9))
            t3 = time.perf_counter_ns()
        else:
            t2 = t3 = t1
        parts["lgbm"].append((t1 - t0) / 1e3)
        parts["ae"].append((t2 - t1) / 1e3)
        parts["total"].append((t3 - t0) / 1e3)
    return {f"lat_{k}_{s}_us": f(np.array(v)) for k, v in parts.items()
            for s, f in (("mean", np.mean), ("p99", lambda a: np.percentile(a, 99)))}


def run_stage2(cfg, force=False, log=print):
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "stage2")
    os.makedirs(out, exist_ok=True)
    s2c, fset = cfg["stage2"], cfg["features"].get("set", "all")
    split = load_all(cfg)
    X = {s: stage2_features(d, fset) for s, d in split.items()}
    y = {s: d["y"].to_numpy() for s, d in split.items()}
    log(f"[stage2] {X['train'].shape[1]} features")

    mdir = os.path.join(out, "model")
    if os.path.exists(os.path.join(mdir, "lgbm.txt")) and not force:
        model = Stage2.load(mdir)
        log(f"[stage2] loaded model from {mdir}")
    else:
        t0 = time.time()
        model = Stage2(s2c["params"], s2c["autoencoder"], s2c["fusion"], s2c.get("weight", 0.7),
                       s2c["early_stopping"], cfg["seed"]).fit(X["train"], y["train"], X["val"], y["val"],
                                                               s2c["ae_train_cap"], log)
        log(f"[stage2] trained in {time.time() - t0:.0f} s")
        model.save(mdir)

    comp = {s: model.components(X[s]) for s in ("calib", "test")}
    fused = {s: model.fuse(*comp[s]) for s in ("calib", "test")}
    alpha_s2 = cfg["conformal"]["alpha"] * cfg["conformal"]["alpha_stage2_share"]

    # ---- all test flows (= Stage 2 alone) -------------------------------------------------
    rows = []
    scores = {"lgbm": (comp["calib"][0], comp["test"][0]), "autoencoder": (comp["calib"][1], comp["test"][1]),
              "fused": (fused["calib"], fused["test"])}
    alerts = {}
    for i, (name, (sc, st)) in enumerate(scores.items()):
        alerts[name] = _alerts(cfg, sc, y["calib"], st, alpha_s2, comp["calib"][1], comp["test"][1], 900 + i)
        roc, pr = _auc(y["test"], st)
        rows.append({"subset": "all_test", "score": name, "calibrated_on": "all_calib", "n": len(st),
                     "attack_frac": y["test"].mean(), "roc_auc": roc, "pr_auc": pr, "alpha": alpha_s2,
                     **_rates(alerts[name], y["test"])})

    fam = split["test"]["family"].to_numpy()
    per_family = pd.DataFrame({name: pd.Series(a).groupby(fam).mean() for name, a in alerts.items()})
    per_family.insert(0, "n_test", pd.Series(fam).value_counts())
    write_results(per_family, os.path.join(out, "per_family_all_test.csv"), index=True, index_label="family")

    # ---- flows the Stage 1 cascade escalates ---------------------------------------------
    esc = None
    s1dir = os.path.join(cfg["paths"]["results"], cfg["name"], "stage1", "models", s2c["stage1_mode"])
    if os.path.exists(os.path.join(s1dir, "meta.json")):
        s1 = Stage1.load(s1dir)
        fc = cfg["features"]
        pdata = {s: PrefixData(split[s], cfg["flows"]["k_max"], fc["use_dst_port"], fc.get("drop", []), fset)
                 for s in ("calib", "test")}
        exits, _ = calibrate_exits(s1, pdata["calib"], cfg)
        esc = {}
        for s in ("calib", "test"):
            dec, _ = decision_matrix(s1, pdata[s], exits, cfg["flows"]["k_max"])
            r = early_exit(dec, split[s]["n_pkts"].to_numpy(), cfg["flows"]["k_max"])
            esc[s] = r["stage"] == STAGE2
            reasons = pd.Series(r["reason"][esc[s]]).value_counts().to_dict()
            log(f"[stage2] {s}: Stage 1 escalates {esc[s].sum():,} of {len(esc[s]):,} flows "
                f"({esc[s].mean():.2%}); {reasons}")
        comp_rows = pd.crosstab(split["test"]["family"], esc["test"]).rename(columns={False: "exit_stage1", True: "escalated"})
        write_results(comp_rows, os.path.join(out, "escalation_by_family_test.csv"), index=True, index_label="family")
        ec, et = esc["calib"], esc["test"]
        for i, (name, (sc, st)) in enumerate(scores.items()):
            for j, (cal_on, mask) in enumerate((("all_calib", np.ones_like(ec)), ("escalated_calib", ec))):
                a = _alerts(cfg, sc[mask], y["calib"][mask], st[et], alpha_s2, comp["calib"][1][mask],
                            comp["test"][1][et], 950 + 2 * i + j)
                roc, pr = _auc(y["test"][et], st[et])
                rows.append({"subset": "escalated_test", "score": name, "calibrated_on": cal_on, "n": int(et.sum()),
                             "attack_frac": y["test"][et].mean(), "roc_auc": roc, "pr_auc": pr, "alpha": alpha_s2,
                             "n_cal_benign": int((y["calib"][mask] == 0).sum()), **_rates(a, y["test"][et])})
    else:
        log(f"[stage2] no Stage 1 model at {s1dir}; skipping the escalated-subset evaluation")

    res = pd.DataFrame(rows)
    lat = latency(model, X["test"])
    for k, v in lat.items():
        res[k] = v
    write_results(res.assign(**provisional_columns()), os.path.join(out, "metrics.csv"))
    write_calib_diagnostics(cfg, split, fused, alpha_s2, out, esc, log)
    pd.set_option("display.width", 250)
    log(res.drop(columns=[c for c in res.columns if c.startswith("lat_")]).round(5).to_string(index=False))
    log("latency (us, 1 thread): " + ", ".join(f"{k[4:-3]}={v:.1f}" for k, v in lat.items()))
    log(per_family.round(4).to_string())
    _plot_per_family(per_family, os.path.join(out, "figures"))
    return res


def write_calib_diagnostics(cfg, split, fused, alpha_s2, out, esc=None, log=print):
    """Why Stage 2's observed FAR sits below alpha_S2: ties, shift, contamination (see module)."""
    tz = cfg["splits"].get("tz_offset_h", -4)
    parts, summaries = ["# Stage 2 calibration diagnostics", ""], []
    cases = [("all calib -> all test", np.ones(len(split["calib"]), bool), np.ones(len(split["test"]), bool))]
    if esc is not None:
        cases.append(("escalated calib -> escalated test", esc["calib"], esc["test"]))
    for title, mc, mt in cases:
        summ, per_day = calibration_diagnostics(split["calib"][mc].reset_index(drop=True),
                                                split["test"][mt].reset_index(drop=True),
                                                fused["calib"][mc], fused["test"][mt], alpha_s2, tz)
        summ["case"] = title
        summaries.append(summ)
        parts.append(to_markdown(summ, per_day, title))
        write_results(per_day, os.path.join(out, f"calib_by_day_{'esc' if 'escalated' in title else 'all'}.csv"))
    write_results(pd.DataFrame(summaries), os.path.join(out, "calib_diagnostics.csv"))
    with open(os.path.join(out, "calib_diagnostics.md"), "w") as f:
        f.write("\n".join(parts))
    log("\n".join(parts))


def _plot_per_family(pf, out_dir):
    pf = pf.drop(index=[i for i in pf.index if i.lower() == "benign"], errors="ignore").sort_values("fused")
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(pf) + 1.0))
    yy = np.arange(len(pf))
    for i, name in enumerate(("lgbm", "autoencoder", "fused")):
        ax.scatter(pf[name], yy, color=SERIES[i], marker=MARKERS[i], s=22, label=name, zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{f} (n={n:,})" for f, n in zip(pf.index, pf["n_test"])])
    ax.set_xlabel("Detection rate on test (Stage 2 alone, conformal threshold)")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(fontsize=7, loc="lower right")
    save(fig, out_dir, "stage2_detection_by_family")
