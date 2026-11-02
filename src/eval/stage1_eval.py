"""
Milestone 3: train Stage 1 (per_k and single), calibrate each exit with class-conditional
conformal, and evaluate every exit on the test split at its natural attack ratio.

Per exit k (flows that reach k): ROC AUC, PR AUC, and for static and rolling calibration the
observed false-alarm rate P(alert | benign) against alpha_k, the miss rate P(dismiss | attack)
against delta_k, and the alert / dismiss / wait fractions. These are per-exit numbers; the
end-to-end cascade (a flow exits at its first decisive packet) is Milestone 5.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import data_dir
from src.data.ambiguous import drop_ambiguous
from src.conformal.allocation import allocate
from src.conformal.rolling import rolling_decisions
from src.conformal.split import ALERT, DISMISS, WAIT, conformal_from_config
from src.eval.plots import MARKERS, SERIES, label_end, plt, save
from src.models.stage1_lgbm import PrefixData, Stage1
from src.eval.objectives import write_results
from src.eval.timing_env import provisional_columns

COLUMNS = ["first_ts_us", "last_ts_us", "n_pkts", "proto", "dst_port", "y", "family", "split"]


def load_splits(cfg):
    path = os.path.join(data_dir(cfg), "flows_labelled.parquet")
    k_max = cfg["flows"]["k_max"]
    pk = [f"{n}_{i}" for n in ("t", "size", "pay", "dir", "flags", "hdr", "win") for i in range(1, k_max + 1)]
    names = __import__("pyarrow.parquet", fromlist=["x"]).read_schema(path).names
    df = drop_ambiguous(pd.read_parquet(path, columns=COLUMNS + pk + [c for c in ("ambiguous",) if c in names]), cfg)
    fc = cfg["features"]
    return {s: PrefixData(df[df["split"] == s], k_max, fc["use_dst_port"], fc.get("drop", []), fc.get("set", "all"))
            for s in ("train", "val", "calib", "test")}


def _rates(d, y):
    b, a = d[y == 0], d[y == 1]
    return {"far": (b == ALERT).mean(), "miss": (a == DISMISS).mean(),
            "alert_attack": (a == ALERT).mean(), "dismiss_benign": (b == DISMISS).mean(),
            "wait_benign": (b == WAIT).mean(), "wait_attack": (a == WAIT).mean()}


def latency_us(model, X, k, n=2000, seed=0):
    """Single-flow scoring latency with one thread: what the cascade pays per packet."""
    rows = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
    Xn = X.to_numpy(np.float32)
    ts = []
    for r in rows:
        t0 = time.perf_counter_ns()
        model.predict(k, Xn[r:r + 1], num_threads=1)
        ts.append((time.perf_counter_ns() - t0) / 1e3)
    return float(np.mean(ts)), float(np.percentile(ts, 99))


def evaluate_mode(model, data, cfg, log=print):
    k_max, cc = cfg["flows"]["k_max"], cfg["conformal"]
    a_k, _ = allocate(cc["alpha"], k_max, cc["allocation"], cc["alpha_stage2_share"])
    d_k, _ = allocate(cc["delta"], k_max, cc["allocation"], 0.0)
    cal, test = data["calib"], data["test"]
    rows = []
    for k in range(1, k_max + 1):
        Xc, ic = cal.at(k)
        Xt, it = test.at(k)
        pc, pt = model.predict(k, Xc), model.predict(k, Xt)
        yc, yt = cal.df["y"].to_numpy()[ic], test.df["y"].to_numpy()[it]
        static = conformal_from_config(cfg, offset=k).fit(pc, yc, a_k[k], d_k[k])
        r = {"k": k, "n_test": len(yt), "test_attack_frac": yt.mean(),
             "roc_auc": roc_auc_score(yt, pt), "pr_auc": average_precision_score(yt, pt),
             "alpha_k": a_k[k], "delta_k": d_k[k], "n_cal_benign": static.n_benign,
             "n_cal_attack": static.n_attack, "t_alert": static.t_alert, "t_dismiss": static.t_dismiss}
        r.update({f"static_{m}": v for m, v in _rates(static.decide(pt), yt).items()})
        if cc.get("rolling_window"):
            t_dec = (test.df["first_ts_us"].to_numpy()[it] + test.arrays["t"][it, k - 1]).astype(np.int64)
            roll = rolling_decisions(pt, yt, t_dec, test.df["last_ts_us"].to_numpy()[it], pc, yc,
                                     cal.df["last_ts_us"].to_numpy()[ic], a_k[k], d_k[k],
                                     cc["rolling_window"], int(cc["label_delay_s"] * 1e6),
                                     ties=cc.get("ties", "none"), seed=cfg["seed"] * 1000 + 500 + k)
            r.update({f"rolling_{m}": v for m, v in _rates(roll, yt).items()})
        if k in (1, 5, 10, 20):
            r["lat_mean_us"], r["lat_p99_us"] = latency_us(model, Xt, k)
        rows.append(r)
        log(f"  k={k:2d} auc={r['roc_auc']:.4f} far={r['static_far']:.5f} (a_k={a_k[k]:.5f}) "
            f"miss={r['static_miss']:.4f} alert|att={r['static_alert_attack']:.3f} "
            f"dismiss|ben={r['static_dismiss_benign']:.3f}")
    return pd.DataFrame(rows)


def plot_stage1(results, out_dir):
    modes = list(results)
    # 1. ranking quality vs packets seen
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, m in enumerate(modes):
        r = results[m]
        ax.plot(r["k"], r["pr_auc"], color=SERIES[i], marker=MARKERS[i], markersize=3.5, lw=1.5, label=m)
        label_end(ax, r["k"].iloc[-1], r["pr_auc"].iloc[-1], m)
    ax.set_xlabel("Packets seen (k)")
    ax.set_ylabel("Test PR AUC")
    ax.set_xlim(1, results[modes[0]]["k"].max() + 3)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, out_dir, "stage1_pr_auc_vs_k")

    # 2. observed per-exit false-alarm rate against its budget alpha_k (log scale)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    r0 = results[modes[0]]
    ax.plot(r0["k"], r0["alpha_k"], color="#5f5e5a", lw=1, ls="--", label="budget $\\alpha_k$")
    for i, m in enumerate(modes):
        r = results[m]
        for j, kind in enumerate(("static", "rolling")):
            if f"{kind}_far" in r:
                ax.plot(r["k"], r[f"{kind}_far"].clip(lower=1e-6), color=SERIES[i], marker=MARKERS[j],
                        markersize=3.5, lw=1.2, ls="-" if kind == "static" else ":", label=f"{m}, {kind}")
    ax.set_yscale("log")
    ax.set_xlabel("Packets seen (k)")
    ax.set_ylabel("Observed P(alert | benign)")
    ax.legend(fontsize=7)
    save(fig, out_dir, "stage1_far_vs_budget")

    # 3. what each exit decides, first mode, attacks vs benign
    for m in modes[:1]:
        r = results[m]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
        for ax, (cls, parts) in zip(axes, (("benign", ("dismiss_benign", "wait_benign", "far")),
                                           ("attack", ("alert_attack", "wait_attack", "miss")))):
            names = {"dismiss_benign": "dismiss", "wait_benign": "wait", "far": "alert (false)",
                     "alert_attack": "alert", "wait_attack": "wait", "miss": "dismiss (miss)"}
            bottom = np.zeros(len(r))
            for i, p in enumerate(parts):
                v = r[f"static_{p}"].to_numpy()
                ax.bar(r["k"], v, bottom=bottom, color=SERIES[i], width=0.8, edgecolor="white",
                       linewidth=1, label=names[p])
                bottom += v
            ax.set_title(f"{cls} flows reaching k ({m})", loc="left")
            ax.set_xlabel("Packets seen (k)")
            ax.legend(fontsize=7, loc="lower right")
        axes[0].set_ylabel("Share of flows at exit k")
        save(fig, out_dir, f"stage1_decisions_{m}")


def run_stage1(cfg, force=False, log=print):
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "stage1")
    s1 = cfg["stage1"]
    os.makedirs(out, exist_ok=True)
    data = load_splits(cfg)
    log("[stage1] flows per split: " + ", ".join(f"{s}={len(d.df):,}" for s, d in data.items()))
    results = {}
    for mode in s1["modes"]:
        mdir = os.path.join(out, "models", mode)
        if os.path.exists(os.path.join(mdir, "meta.json")) and not force:
            model = Stage1.load(mdir)
            log(f"[stage1] loaded {mode} from {mdir}")
        else:
            mc = s1[mode]
            t0 = time.time()
            model = Stage1(mode, cfg["flows"]["k_max"], s1["params"], mc["train_cap"], mc["val_cap"],
                           s1["min_per_family"], s1["early_stopping"], cfg["seed"]).fit(data["train"], data["val"], log)
            log(f"[stage1] {mode} trained in {time.time() - t0:.0f} s")
            model.save(mdir)
        log(f"[stage1] evaluating {mode}")
        results[mode] = evaluate_mode(model, data, cfg, log)
        write_results(results[mode].assign(**provisional_columns()), os.path.join(out, f"exits_{mode}.csv"))
    plot_stage1(results, os.path.join(out, "figures"))
    return results
