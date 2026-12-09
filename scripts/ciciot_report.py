"""
CIC-IoT-2023 report: main cascade (host_agnostic_notiming_k2) vs the Guida et al. RF with identical features,
5 seeds, rule (b) labels, time-ordered split within each capture.

  python scripts/ciciot_report.py decide <seed>     per-seed decisions (needs stage1, stage2, external)
  python scripts/ciciot_report.py aggregate         tables, bootstrap CIs, matched observed-FAR curve

Calibration
  headline   static CRC on the POOLED calibration blocks of all captures (m5 method "crc"): the 33 captures are
             separate recordings, so chaining them in time would create artificial drift at capture boundaries.
             Guida's alpha-matched threshold is the class-conditional conformal threshold on the same pooled
             calibration flows (src/baselines/simple.conformal_alert, the seeds of src/eval/external_baselines).
  secondary  rolling CRC (m5 "crc_rolling") chained over the captures in recording order; reported with the weighted
             CRC fallback count (refit windows where weighted CRC fell back to rolling) and the FAR on benign flows
             starting in the first 10 min of each capture's test block.

Variants: cascade (static, rolling); Guida k = 2, 3, 5, k chosen on validation (max detection; smallest k within
0.5 pt of the best), oracle k on test (upper bound). alpha = 0.001 and 0.01.

Metrics, overall and per class (capture folder; < 100 test attack flows = low-sample): detection (attack flows),
FAR and FAR / alpha on all benign test flows, on Benign_Final and on attack-folder background (both benign under
rule (b)), false alerts per 24 h of test traffic (the test block's span: first start -> last end, summed over
captures; 51.9 h), median packets to decision and the share decided by packet 2 and by packet 3 (all test flows;
escalated flows count every packet up to flow end), episode detection and median episode TTD (attack flows of one
capture with gaps <= 600 s; TTD = first alerting decision - first packet of the episode).

CIs: 95% bootstrap over units = (capture, tcpdump file, 10-min block of the test split), resampled with
replacement WITHIN each capture (so every class keeps its share of the test set and per-class CIs come from the
same draws), 2000 draws, the same draws for every variant and seed (paired); each metric is averaged over the 5
seeds inside a draw. Episodes belong to the unit of their first flow.

Matched observed-FAR curve: for every point of the cascade's alpha grid (31 values, 1e-4 .. 0.1; static and
rolling), Guida's threshold is set on the TEST benign scores so its observed FAR equals the cascade's (ties split in
expectation; scripts/matched_observed_far.detection_at_far). Crossover = observed FAR where the seed-mean
detection difference changes sign (log-linear interpolation).

Outputs: results/ciciot2023/report/{main,per_class,matched_far_curve,crossover,boundary}.csv
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.matched_observed_far import detection_at_far  # noqa: E402
from src.baselines.simple import conformal_alert  # noqa: E402
from src.config import data_dir, load_config  # noqa: E402
from src.data.ambiguous import drop_ambiguous  # noqa: E402
from src.data.ciciot import BENIGN_FOLDER  # noqa: E402
from src.data.splits import _episodes  # noqa: E402
from src.eval.external_baselines import _decision_times  # noqa: E402
from src.eval.m5_eval import build_context, decide, lambdas  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402

CONFIG = "configs/ciciot2023.yaml"
SEEDS = tuple(int(s) for s in os.environ.get("EEC_REPORT_SEEDS", "42 1 2 3 4").split())   # override for smoke runs
ALPHAS = (0.001, 0.01)
CURVE = np.geomspace(1e-4, 0.1, 31)
CASCADE = {"cascade, static pooled CRC": "crc",
           "cascade, rolling CRC (chained), full label feedback (upper bound)": "crc_rolling"}
GUIDA_FIXED = (2, 3, 5)
RULES = {"k chosen on validation: max detection": "Guida, k on validation (max detection)",
         "k chosen on validation: smallest k within 0.5 pt of best": "Guida, k on validation (smallest k within 0.5 pt)",
         "oracle k on test (upper bound)": "Guida, oracle k on test (upper bound)"}
BLOCK_S, BOUNDARY_S, N_BOOT, PK_BINS = 600, 600, 2000, 21     # packets 1..20, bin 21 = more than 20
LOW_SAMPLE = 100


def cfg_for(seed):
    cfg = load_config(CONFIG)
    cfg["seed"], cfg["name"] = seed, f"{cfg['name']}/seed{seed}"
    return cfg


def out_dir(cfg=None):
    cfg = cfg or load_config(CONFIG)
    return os.path.join(cfg["paths"]["results"], cfg["name"].split("/")[0], "report")


def test_meta(cfg):
    """Test flows in load_all order with capture, file, time block (unit) and episode ids."""
    cols = ["split", "capture", "pcap", "ambiguous", "first_ts_us", "last_ts_us", "y", "family", "n_pkts"]
    m = drop_ambiguous(pd.read_parquet(os.path.join(data_dir(cfg), "flows_labelled.parquet"), columns=cols), cfg)
    m = m[m["split"] == "test"].reset_index(drop=True)
    m["capture"] = m["capture"].astype(str)
    start = m.groupby("capture")["first_ts_us"].transform("min")
    m["since_start_s"] = (m["first_ts_us"] - start) / 1e6
    m["block"] = (m["since_start_s"] // BLOCK_S).astype(int)
    m["unit"] = pd.factorize(m["capture"] + "|" + m["pcap"].astype(str) + "|" + m["block"].astype(str))[0]
    ep = np.full(len(m), -1)
    for i, (_, rows) in enumerate(_episodes(m["first_ts_us"].to_numpy(np.int64), m["family"].to_numpy(),
                                            m["y"].to_numpy(), int(cfg["splits"]["episode_gap_s"] * 1e6))):
        ep[rows] = i
    m["episode"] = ep
    return m


def unit_table(m):
    """Per unit: capture and its share of the capture's test span (first start -> last end, the false-alerts-per-day
    denominator): the span is divided equally between the capture's units, so the units of a capture add up to its
    span (blocks without flows count as traffic time too)."""
    span = m.groupby("capture").agg(a=("first_ts_us", "min"), b=("last_ts_us", "max"))
    u = m.groupby("unit").agg(capture=("capture", "first"), block=("block", "first")).reset_index()
    u = u.sort_values("unit").reset_index(drop=True)
    n_u = u.groupby("capture")["unit"].transform("size")
    u["dur_s"] = ((span["b"] - span["a"]) / 1e6).reindex(u["capture"]).to_numpy() / n_u.to_numpy()
    return u


# ---------------------------------------------------------------------------------------------- per-seed decisions

def decide_seed(seed):
    cfg = cfg_for(seed)
    fc = cfg["flows"]
    log = lambda s: print(s, flush=True)  # noqa: E731
    ctx = build_context(cfg, log)
    test, tdf = ctx["test"], ctx["split"]["test"]
    meta = test_meta(cfg)
    assert len(meta) == len(test["y"]) and np.array_equal(meta["y"].to_numpy(), test["y"]), "test order mismatch"
    n_pkts = tdf["n_pkts"].to_numpy()
    res = {}
    fallback = []
    for alpha in ALPHAS:
        lam, trace = lambdas(ctx, alpha)
        fb = np.array([t["weighted_fallback"] for t in trace])
        fallback.append({"seed": seed, "alpha": alpha, "refit_windows": len(fb), "weighted_fallback_windows": int(fb.sum())})
        for name, method in CASCADE.items():
            alert, stage, exit_k, t_dec = decide(ctx, method, lam[method])
            res[(name, alpha)] = (alert, np.where(stage == 1, exit_k, n_pkts), t_dec)
        log(f"[report] s{seed} alpha={alpha} cascade done")

    # Guida: alpha-matched threshold on the pooled calibration (same seeds as src/eval/external_baselines)
    base = os.path.join(cfg["paths"]["results"], cfg["name"], "external")
    ext = read_results(os.path.join(base, "external_baselines.csv"))
    chosen = ext[ext["variant"].isin(list(RULES))]
    d = {"n_pkts": n_pkts, "first": test["first"], "last": test["last"], "end": test["end"], "t": test["t"]}
    y_cal = ctx["cal"]["y"]
    scores = {}

    def guida(k):
        if k not in scores:
            z = np.load(os.path.join(base, f"guida_scores_k{k}.npz"))
            assert len(z["test"]) == len(test["y"]) and len(z["calib"]) == len(y_cal)
            scores[k] = (z["calib"], z["test"])
        return scores[k]

    for alpha in ALPHAS:
        ks = {f"Guida k={k}": k for k in GUIDA_FIXED}
        for rule, name in RULES.items():
            sel = chosen[(chosen["variant"] == rule) & np.isclose(chosen["alpha"], alpha)]
            ks[name] = int(sel["chosen_k"].iloc[0])
        for name, k in ks.items():
            sc, st = guida(k)
            alert = conformal_alert(sc, y_cal, st, alpha, seed * 1000 + 810 + k)
            t_dec = _decision_times(d, k, fc["k_max"], fc["post_close_grace_s"], fc["idle_timeout_s"])
            res[(name, alpha)] = (alert, np.minimum(k, n_pkts), t_dec)
            res[(name + " [k]", alpha)] = k

    # matched observed-FAR curve
    y = test["y"]
    m7a = np.array(cfg["m7"]["alphas"], float)
    curve = []
    for a in CURVE:
        lam, _ = lambdas(ctx, float(a))
        a_near = float(m7a[np.argmin(np.abs(np.log(m7a / a)))])
        ks = {f"Guida k={k}": k for k in GUIDA_FIXED}
        for rule, name in RULES.items():
            if "oracle" in rule:
                continue
            sel = chosen[(chosen["variant"] == rule) & np.isclose(chosen["alpha"], a_near)]
            ks[name] = int(sel["chosen_k"].iloc[0])
        for name, method in CASCADE.items():
            alert = decide(ctx, method, lam[method])[0]
            far = float(alert[y == 0].mean())
            r = {"seed": seed, "cascade": name, "alpha": float(a), "cascade_far": far,
                 "cascade_false_alerts_per_day": alert[y == 0].sum() / cfg["m7"]["test_days"],
                 "cascade_detection": float(alert[y == 1].mean())}
            for gname, k in ks.items():
                r[f"{gname}: detection"] = detection_at_far(guida(k)[1], y, far)
                r[f"{gname}: k"] = k
            curve.append(r)
    log(f"[report] s{seed} curve done")

    out = os.path.join(out_dir(cfg), "decisions")
    os.makedirs(out, exist_ok=True)
    arrs, ks_used = {}, {}
    for (name, alpha), v in res.items():
        if name.endswith(" [k]"):
            ks_used[f"{name[:-4]}|{alpha}"] = v
            continue
        key = f"{name}|{alpha}"
        arrs[key + "|alert"], arrs[key + "|pk"], arrs[key + "|tdec"] = v[0], v[1].astype(np.int32), v[2]
    np.savez_compressed(os.path.join(out, f"seed{seed}.npz"), **arrs)
    pd.Series(ks_used).rename("k").to_csv(os.path.join(out, f"seed{seed}_guida_k.csv"), index_label="variant_alpha")
    pd.DataFrame(curve).to_csv(os.path.join(out, f"seed{seed}_curve.csv"), index=False)
    pd.DataFrame(fallback).to_csv(os.path.join(out, f"seed{seed}_fallback.csv"), index=False)
    log(f"[report] s{seed} saved")


# ------------------------------------------------------------------------------------------------------ aggregation

def boot_weights(units, rng):
    """Stratified (within capture) bootstrap counts, N_BOOT x n_units; row 0 = the point estimate (all ones)."""
    W = np.zeros((N_BOOT + 1, len(units)), np.float32)
    W[0] = 1
    for _, idx in units.groupby("capture").indices.items():
        draw = rng.integers(0, len(idx), (N_BOOT, len(idx)))
        for j in range(len(idx)):
            W[1:, idx[j]] = (draw == j).sum(1)
    return W


def unit_stats(meta, alert, pk, tdec, n_units):
    """Per-unit sufficient statistics and per-episode records for one variant / alpha / seed."""
    y, u = meta["y"].to_numpy(), meta["unit"].to_numpy()
    b = y == 0
    s = {"ben_n": np.bincount(u[b], minlength=n_units), "ben_alert": np.bincount(u[b & alert], minlength=n_units),
         "att_n": np.bincount(u[~b], minlength=n_units), "att_alert": np.bincount(u[~b & alert], minlength=n_units)}
    pkb = np.clip(pk, 1, PK_BINS) - 1
    s["pk_hist"] = np.zeros((n_units, PK_BINS))
    np.add.at(s["pk_hist"], (u, pkb), 1)
    ep = meta["episode"].to_numpy()
    e = pd.DataFrame({"ep": ep, "unit": u, "first": meta["first_ts_us"].to_numpy(np.int64),
                      "hit": alert & (y == 1), "t": np.where(alert & (y == 1), tdec, np.iinfo(np.int64).max)})
    e = e[e["ep"] >= 0].sort_values("first").groupby("ep").agg(unit=("unit", "first"), start=("first", "min"),
                                                                hit=("hit", "any"), t=("t", "min"))
    e["ttd_s"] = np.where(e["hit"], (e["t"] - e["start"]) / 1e6, np.nan)
    s["ep_unit"], s["ep_hit"], s["ep_ttd"] = e["unit"].to_numpy(), e["hit"].to_numpy(), e["ttd_s"].to_numpy()
    return s


def _wmedian_hist(H):
    """Median bin (1-based packets) per row of a histogram matrix."""
    c = np.cumsum(H, 1)
    return (c >= c[:, -1:] / 2).argmax(1) + 1.0


def _wmedian(vals, Wv):
    """Weighted median of vals per row of the weight matrix Wv (draws x values); NaN if no weight."""
    o = np.argsort(vals)
    v, Wv = vals[o], Wv[:, o]
    c = np.cumsum(Wv, 1)
    tot = c[:, -1:]
    idx = (c >= tot / 2).argmax(1)
    out = v[idx].astype(float)
    out[tot[:, 0] == 0] = np.nan
    return out


def metrics(W, s, units_mask, dur, alpha):
    """Metric -> vector over draws (row 0 = point estimate), restricted to the units in units_mask."""
    Wm = W * units_mask[None, :]
    bf = units_mask & dur["is_bf"]
    bg = units_mask & ~dur["is_bf"]
    tot = lambda key, msk=units_mask: (W * msk[None, :]) @ s[key].astype(np.float64)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        r = {"detection": tot("att_alert") / tot("att_n")}
        for name, msk in (("all", units_mask), ("benign_final", bf), ("background", bg)):
            fa, n = tot("ben_alert", msk), tot("ben_n", msk)
            secs = (W * msk[None, :]) @ dur["dur_s"]
            r[f"far_{name}"] = fa / n
            r[f"far_over_alpha_{name}"] = fa / n / alpha
            r[f"false_alerts_per_day_{name}"] = fa / secs * 86400
        H = Wm @ s["pk_hist"]
        r["median_packets_to_decision"] = _wmedian_hist(H)
        r["share_decided_by_packet_2"] = H[:, :2].sum(1) / H.sum(1)
        r["share_decided_by_packet_3"] = H[:, :3].sum(1) / H.sum(1)
        We = Wm[:, s["ep_unit"]]
        r["episodes"] = We.sum(1)
        r["episode_detection"] = (We * s["ep_hit"][None, :]).sum(1) / We.sum(1)
        hit = s["ep_hit"]
        r["episode_ttd_median_s"] = (_wmedian(s["ep_ttd"][hit], We[:, hit]) if hit.any()
                                     else np.full(len(W), np.nan))
    return r


def summarise(per_seed, n_test):
    """Mean over seeds inside each draw -> point (row 0), CI (2.5 / 97.5 % of draws), seed std of the point."""
    out = {}
    for m in per_seed[0]:
        M = np.vstack([r[m] for r in per_seed])                      # seeds x draws
        mean = np.nanmean(M, 0)
        out[m] = mean[0]
        out[m + "_lo"], out[m + "_hi"] = np.nanpercentile(mean[1:], [2.5, 97.5])
        out[m + "_seed_sd"] = float(np.nanstd(M[:, 0]))
    return {**out, **n_test}


def aggregate():
    cfg = cfg_for(SEEDS[0])
    out = out_dir(cfg)
    meta = test_meta(cfg)
    units = unit_table(meta)
    n_units = len(units)
    dur = {"dur_s": units["dur_s"].to_numpy(), "is_bf": (units["capture"] == BENIGN_FOLDER).to_numpy()}
    W = boot_weights(units, np.random.default_rng(20261128))
    caps = sorted(meta["capture"].unique())
    att_test = meta[meta["y"] == 1].groupby("capture").size()
    dec = {s: np.load(os.path.join(out, "decisions", f"seed{s}.npz")) for s in SEEDS}
    kk = {s: pd.read_csv(os.path.join(out, "decisions", f"seed{s}_guida_k.csv"), index_col=0)["k"] for s in SEEDS}
    variants = list(dict.fromkeys(k.rsplit("|", 2)[0] for k in dec[SEEDS[0]].files))
    main_rows, cls_rows = [], []
    for alpha in ALPHAS:
        for v in variants:
            stats = []
            for s in SEEDS:
                z = dec[s]
                key = f"{v}|{alpha}"
                stats.append(unit_stats(meta, z[key + "|alert"], z[key + "|pk"], z[key + "|tdec"], n_units))
            ks = [int(kk[s][f"{v}|{alpha}"]) for s in SEEDS] if f"{v}|{alpha}" in kk[SEEDS[0]].index else []
            kinfo = {"k_per_seed": " ".join(map(str, ks))} if ks else {}
            allm = np.ones(n_units, bool)
            main_rows.append({"variant": v, "alpha": alpha, **kinfo, **summarise(
                [metrics(W, st, allm, dur, alpha) for st in stats],
                {"n_test_attack": int((meta["y"] == 1).sum()), "n_test_benign": int((meta["y"] == 0).sum())})})
            for c in caps:
                msk = (units["capture"] == c).to_numpy()
                na = int(att_test.get(c, 0))
                cls_rows.append({"class": c, "variant": v, "alpha": alpha, **kinfo,
                                 "low_sample": c != BENIGN_FOLDER and na < LOW_SAMPLE, **summarise(
                                     [metrics(W, st, msk, dur, alpha) for st in stats],
                                     {"n_test_attack": na,
                                      "n_test_benign": int(((meta["capture"] == c) & (meta["y"] == 0)).sum())})})
            print(f"[report] aggregated {v} alpha={alpha}", flush=True)
    main, per_class = pd.DataFrame(main_rows), pd.DataFrame(cls_rows)
    write_results(main, os.path.join(out, "main.csv"))
    write_results(per_class, os.path.join(out, "per_class.csv"))

    # boundary: FAR on benign flows in the first 10 min of each capture's test block vs later
    y, early = meta["y"].to_numpy(), (meta["since_start_s"] < BOUNDARY_S).to_numpy()
    fb = pd.concat([pd.read_csv(os.path.join(out, "decisions", f"seed{s}_fallback.csv")) for s in SEEDS])
    brows = []
    for alpha in ALPHAS:
        for v in CASCADE:
            for s in SEEDS:
                a = dec[s][f"{v}|{alpha}|alert"]
                for name, m in (("first 10 min after capture boundary", early), ("rest of test block", ~early)):
                    for grp, g in (("all benign", np.ones(len(y), bool)),
                                   ("benign_final", (meta["capture"] == BENIGN_FOLDER).to_numpy()),
                                   ("background", (meta["capture"] != BENIGN_FOLDER).to_numpy())):
                        b = m & g & (y == 0)
                        brows.append({"variant": v, "alpha": alpha, "seed": s, "window": name, "benign": grp,
                                      "n_benign": int(b.sum()), "far": a[b].mean() if b.any() else np.nan})
    bnd = pd.DataFrame(brows).groupby(["variant", "alpha", "window", "benign"], sort=False).agg(
        n_benign=("n_benign", "first"), far=("far", "mean"), far_seed_sd=("far", "std")).reset_index()
    bnd["far_over_alpha"] = bnd["far"] / bnd["alpha"]
    fbs = fb.groupby("alpha").agg(refit_windows=("refit_windows", "mean"),
                                  weighted_fallback_windows=("weighted_fallback_windows", "mean")).reset_index()
    write_results(bnd, os.path.join(out, "boundary.csv"))
    write_results(fbs, os.path.join(out, "weighted_fallback.csv"))

    # matched observed-FAR curve and crossover
    curve = pd.concat([pd.read_csv(os.path.join(out, "decisions", f"seed{s}_curve.csv")) for s in SEEDS])
    det = [c for c in curve.columns if c.endswith(": detection")]
    mc = curve.groupby(["cascade", "alpha"])[["cascade_far", "cascade_false_alerts_per_day", "cascade_detection"]
                                             + det].mean().reset_index()
    write_results(mc, os.path.join(out, "matched_far_curve.csv"))
    xrows = []
    for c, g in mc.groupby("cascade"):
        g = g.sort_values("cascade_far")
        f = np.log10(g["cascade_far"].clip(lower=1e-7).to_numpy())
        for col in det:
            diff = (g["cascade_detection"] - g[col]).to_numpy()
            cross = [10 ** (f[i] - diff[i] * (f[i + 1] - f[i]) / (diff[i + 1] - diff[i]))
                     for i in range(len(diff) - 1) if np.sign(diff[i]) != np.sign(diff[i + 1]) and diff[i] != diff[i + 1]]
            xrows.append({"cascade": c, "guida": col.replace(": detection", ""),
                          "crossover_observed_far": " ".join(f"{x:.2e}" for x in cross) or "none in grid",
                          "far_range": f"{g['cascade_far'].min():.1e} .. {g['cascade_far'].max():.1e}",
                          "cascade_minus_guida_at_lowest_far": diff[0], "cascade_minus_guida_at_highest_far": diff[-1]})
    write_results(pd.DataFrame(xrows), os.path.join(out, "crossover.csv"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["variant", "alpha", "detection", "far_over_alpha_all", "far_over_alpha_benign_final",
            "far_over_alpha_background", "false_alerts_per_day_all", "median_packets_to_decision",
            "share_decided_by_packet_2", "share_decided_by_packet_3", "episode_detection", "episode_ttd_median_s"]
    print(main[show].round(4).to_string(index=False))
    print(pd.DataFrame(xrows).to_string(index=False))
    print(bnd.round(5).to_string(index=False))
    print(fbs.to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if sys.argv[1] == "decide":
        decide_seed(int(sys.argv[2]))
    else:
        aggregate()
