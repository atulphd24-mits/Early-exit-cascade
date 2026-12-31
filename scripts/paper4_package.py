"""
Paper 4 (Computer Networks) package: final tables and figures from SAVED results only (no training, no model
inference; Stage 2 = LightGBM only, stage2.score: lgbm). Main model = cic2017_dedup_notiming_k2. Headline
calibration on both datasets = static CRC (deployable: needs no labels on dismissed flows; CIC-IoT: pooled
calibration blocks); rolling CRC = full label feedback (upper bound), a secondary row. Rows that come from another model say so in their own
`model` column.

  python scripts/paper4_package.py            -> results/paper4/{tables,figures}/, results/paper4/README.md is static

Every table: results/paper4/tables/T<n>_<name>.csv. Every figure: results/paper4/figures/F<n>_<name>.{pdf,png} plus
F<n>_<name>_data.csv (the plotted numbers). Figure style: Liberation Sans (Arial / Helvetica metrics) 7.5 pt,
single column 8.5 cm, full width 17.5 cm, the project's validated colour-blind-safe palette (src/eval/plots.py);
every series also has its own marker and line style, so nothing is identified by colour alone.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.splits import _episodes  # noqa: E402
from src.eval import plots  # noqa: E402,F401  (sets Agg backend)
import matplotlib.pyplot as plt  # noqa: E402

R = "results"
OUT = os.path.join(R, "paper4")
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
MAIN = "cic2017_dedup_notiming_k2"
ALL = "cic2017_main"
SEEDS = (42, 1, 2, 3, 4)
CM = 1 / 2.54
W1, W2 = 8.5 * CM, 17.5 * CM

# one colour / marker / line style per ENTITY, identical in every figure
STYLE = {
    "cascade":     dict(color="#2a78d6", marker="o", ls="-"),
    "guida3":      dict(color="#eb6834", marker="s", ls="--"),
    "guida_val":   dict(color="#1baf7a", marker="^", ls="-."),
    "lgbm_val":    dict(color="#7b52c1", marker="P", ls=(0, (4, 1, 1, 1))),
    "full_flow":   dict(color="#eda100", marker="D", ls=":"),
    "triage":      dict(color="#e87ba4", marker="v", ls=(0, (5, 1, 1, 1, 1, 1))),
    "static":      dict(color="#e87ba4", marker="v", ls="--"),
    "ideal":       dict(color="#5f5e5a", marker=None, ls=":"),
}
INK, INK_2 = plots.INK, plots.INK_2
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 6.8, "lines.linewidth": 1.2, "lines.markersize": 3.5,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def _csv(df, name, d=TAB):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    df.to_csv(p, index=False, float_format="%.6g")
    print(f"[paper4] {p} ({len(df)} rows)")


def _save(fig, name, data=None):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    if data is not None:
        _csv(data, f"{name}_data.csv", FIG)
    print(f"[paper4] {FIG}/{name}.pdf")


def _rd(path):
    return pd.read_csv(os.path.join(R, path))


# ------------------------------------------------------------------------------------------------ test time
# Saved per-day counts divide by capture days (CIC-IDS2017: 5) or by the test span (CIC-IoT-2023: first start ->
# last end per capture, 51.9 h). Paper 4 normalises both to 24 h of ACTIVE test traffic: 1-minute bins holding a
# test flow start (as T1 duration_h_active). Saved bootstrap CIs are rescaled with these hours held fixed.
CIC_FLOWS = "data/processed/cic2017_g5_dd100r10/flows_labelled.parquet"
IOT_FLOWS = "data/processed/ciciot2023_g5/flows_labelled.parquet"
CAPTURE_DAYS = 5
_HOURS = {}


def _test_split(path, cols):
    d = pd.read_parquet(path, columns=["split", "ambiguous", "first_ts_us"] + cols)
    return d[~d["ambiguous"].to_numpy() & (d["split"] == "test").to_numpy()]


def test_hours():
    """CIC-IDS2017: active test hours, total and per capture day (M7 day labels); CIC-IoT-2023: active and span hours
    for all test traffic, Benign_Final and the attack-capture background."""
    if _HOURS:
        return _HOURS
    d = _test_split(CIC_FLOWS, [])
    day = pd.to_datetime(d["first_ts_us"] - 4 * 3600 * 10**6, unit="us").dt.strftime("%m-%d %a")
    per_day = (d["first_ts_us"] // 60_000_000).groupby(day.to_numpy()).nunique() / 60
    _HOURS["cic_active_h"], _HOURS["cic_active_h_day"] = per_day.sum(), per_day.to_dict()
    d = _test_split(IOT_FLOWS, ["capture", "last_ts_us"])
    bf = (d["capture"] == "Benign_Final").to_numpy()
    for sub, m in (("all", np.ones(len(d), bool)), ("benign_final", bf), ("background", ~bf)):
        x = d[m]
        sp = x.groupby("capture").agg(a=("first_ts_us", "min"), b=("last_ts_us", "max"))
        _HOURS[f"iot_span_h_{sub}"] = (sp["b"] - sp["a"]).sum() / 3.6e9
        _HOURS[f"iot_active_h_{sub}"] = x.groupby("capture")["first_ts_us"].apply(
            lambda t: (t // 60_000_000).nunique()).sum() / 60
    return _HOURS


def cic_per_24h(per_capture_day, day="all"):
    """Per capture day (count / 5, or that day's count) -> per 24 h of active test traffic."""
    h = test_hours()
    hours = h["cic_active_h"] if day == "all" else h["cic_active_h_day"][day]
    days = CAPTURE_DAYS if day == "all" else 1
    return per_capture_day * days / hours * 24



# ------------------------------------------------------------------------------------------------ headline tables
UB = "full label feedback (upper bound)"


def t0_headline_cic2017():
    """Block-bootstrap values (95% CI over 19 attack episodes x 26 one-hour benign blocks, 2000 draws, seeds averaged
    in each draw), worst-day FAR / alpha from M5 (cascade) and online_far (ACI); ACI rows: seed mean (sd)."""
    bv = _rd(f"m8_summary_{MAIN}/block_bootstrap_values.csv")
    name = {"cascade crc": "Cascade, static CRC (headline)",
            "cascade crc_rolling": f"Cascade, rolling CRC: {UB}",
            "cascade crc_weighted": f"Cascade, recency-weighted CRC: {UB}",
            "cascade union": "Cascade, union bound", "full_flow_lgbm": "Full-flow LightGBM",
            "Guida k=3": "Guida et al. RF, k = 3",
            "Guida, k on validation (max detection)": "Guida et al. RF, k on validation (max detection)",
            "Guida, k on validation (smallest k within 0.5 pt)": "Guida et al. RF, k on validation (smallest k)",
            "Guida, oracle k on test (upper bound)": "Guida et al. RF, oracle k (upper bound)",
            "TRIAGE delta=0.01, analyst 2%": "TRIAGE (delta = 0.01, analyst 2%)",
            "heuristic 0.99/0.01": "Heuristic cascade 0.99 / 0.01"}
    bv = bv[bv["method"].isin(name)]
    rows = []
    for (m, a), g in bv.groupby(["method", "alpha"], dropna=False):
        r = {"method": name[m], "alpha": a}
        for _, x in g.iterrows():
            f = 1e3 if x["metric"] == "episode_ttd_median_s" else 1
            k = x["metric"].replace("episode_ttd_median_s", "episode_ttd_median_ms")
            r[k], r[k + "_lo"], r[k + "_hi"] = x["value"] * f, x["ci95_low"] * f, x["ci95_high"] * f
        rows.append(r)
    out = pd.DataFrame(rows)
    out = out[out["alpha"].isna() | out["alpha"].isin([0.001, 0.01])]
    wd = _rd(f"m5_summary_{MAIN}/worst_day.csv")
    for meth, lab in (("crc", "Cascade, static CRC (headline)"), ("crc_rolling", f"Cascade, rolling CRC: {UB}")):
        for _, w in wd[wd["method"] == meth].iterrows():
            out.loc[(out["method"] == lab) & np.isclose(out["alpha"], w["alpha"]), "worst_day_far_over_alpha"] = \
                w["worst_day_far_over_alpha_mean"]
    of = _rd(f"m8_summary_{MAIN}/online_far.csv")
    ow = _rd(f"m8_summary_{MAIN}/online_far_worst_day.csv")
    for ds in (300, 3600):
        meth = f"ACI (triaged alerts, {ds} s delay, corrected denominator, skip guard)"
        for a in (0.001, 0.01):
            x = of[(of["method"] == meth) & (of["day"] == "all") & np.isclose(of["alpha"], a)]
            w = ow[(ow["method"] == meth) & np.isclose(ow["alpha"], a)]
            if x.empty:
                continue
            x = x.iloc[0]
            out = pd.concat([out, pd.DataFrame([{
                "method": f"Cascade, ACI corrected + skip ({ds} s triage delay)", "alpha": a,
                "detection": x["detection_mean"], "detection_seed_sd": x["detection_std"],
                "far": x["far_mean"], "far_over_alpha": x["far_over_alpha_mean"],
                "far_over_alpha_seed_sd": x["far_over_alpha_std"],
                "false_alerts_per_day": x["false_alerts_per_day_mean"],
                "worst_day_far_over_alpha": w["worst_day_far_over_alpha_mean"].iloc[0] if len(w) else np.nan}])])
    order = list(dict.fromkeys(list(name.values())[:1] + [f"Cascade, ACI corrected + skip ({d} s triage delay)"
                                                          for d in (300, 3600)] + list(name.values())[1:]))
    out["_o"] = out["method"].map({v: i for i, v in enumerate(order)})
    out = out.sort_values(["alpha", "_o"], na_position="last").drop(columns="_o")
    out.insert(0, "model", f"{MAIN}, Stage 2 = LightGBM only")
    keep = ["model", "method", "alpha"] + [c for c in (
        "detection", "detection_lo", "detection_hi", "detection_seed_sd", "far", "far_over_alpha", "far_over_alpha_lo",
        "far_over_alpha_hi", "far_over_alpha_seed_sd", "worst_day_far_over_alpha", "false_alerts_per_day",
        "false_alerts_per_day_lo", "false_alerts_per_day_hi", "episode_detection", "episode_detection_lo",
        "episode_detection_hi", "episode_ttd_median_ms", "episode_ttd_median_ms_lo", "episode_ttd_median_ms_hi",
        "packets_mean", "precision", "f1", "mcc") if c in out]
    out = out[keep]
    for sfx in ("", "_lo", "_hi"):
        c = "false_alerts_per_day" + sfx
        if c in out:
            out = out.rename(columns={c: "false_alerts_per_capture_day" + sfx})
            i = out.columns.get_loc("false_alerts_per_capture_day" + sfx)
            out.insert(i + 1, "false_alerts_per_24h_active" + sfx, cic_per_24h(out["false_alerts_per_capture_day" + sfx]))
    first = [c for c in out.columns if c.startswith("false_alerts_per_capture_day")]
    rest = [c for c in out.columns if c.startswith("false_alerts_per_24h_active")]
    cols = list(out.columns)
    i = cols.index(first[0])
    cols = [c for c in cols if c not in first + rest]
    out = out[cols[:i] + first + rest + cols[i:]]
    _csv(out, "T0a_headline_cic2017.csv")


def t0_headline_ciciot():
    a = _rd("ciciot2023/report/main.obj1.csv")
    b = _rd("ciciot2023/report/main.obj2.csv")
    m = a.merge(b, on=["variant", "alpha"], suffixes=("", "_dup"))
    m = m[[c for c in m.columns if not c.endswith("_dup") and c != "objective"]]
    for c in [c for c in m.columns if c.startswith("episode_ttd_median_s")]:
        m[c.replace("episode_ttd_median_s", "episode_ttd_median_ms")] = m[c] * 1e3
    m = m.drop(columns=[c for c in m.columns if c.startswith("episode_ttd_median_s")])
    m["variant"] = m["variant"].replace({"cascade, static pooled CRC": "Cascade, static pooled CRC (headline)",
                                         f"cascade, rolling CRC (chained), {UB}": f"Cascade, rolling CRC (chained): {UB}"})
    m.insert(0, "model", "ciciot2023, Stage 2 = LightGBM only")
    # saved counts are per 24 h of test SPAN (first start -> last end per capture); add per 24 h of ACTIVE test time
    h = test_hours()
    for sub in ("all", "benign_final", "background"):
        for sfx in ("", "_lo", "_hi", "_seed_sd"):
            old_c = f"false_alerts_per_day_{sub}{sfx}"
            if old_c not in m:
                continue
            span_c, act_c = f"false_alerts_per_24h_span_{sub}{sfx}", f"false_alerts_per_24h_active_{sub}{sfx}"
            m = m.rename(columns={old_c: span_c})
            m.insert(m.columns.get_loc(span_c) + 1, act_c,
                     m[span_c] * h[f"iot_span_h_{sub}"] / h[f"iot_active_h_{sub}"])
    _csv(m, "T0b_headline_ciciot2023.csv")

# ------------------------------------------------------------------------------------------------ tables
def t1_dataset_stats():
    rows = []
    specs = [("CIC-IDS2017", "data/processed/cic2017_g5_dd100r10/flows_labelled.parquet", None),
             ("CIC-IoT-2023", "data/processed/ciciot2023_g5/flows_labelled.parquet", "capture")]
    for name, path, cap in specs:
        cols = ["split", "y", "family", "first_ts_us", "last_ts_us", "ambiguous"] + ([cap] if cap else [])
        d = pd.read_parquet(path, columns=cols)
        d = d[~d["ambiguous"].to_numpy() & d["split"].notna().to_numpy()]
        # time unit for the span: capture day (CIC-IDS2017, within-day blocks) or capture (CIC-IoT, within-capture)
        unit = d[cap] if cap else pd.to_datetime(d["first_ts_us"], unit="us").dt.date.astype(str)
        d = d.assign(unit=unit.to_numpy())
        for s in ("train", "val", "calib", "test"):
            x = d[d["split"] == s]
            span = x.groupby("unit").agg(a=("first_ts_us", "min"), b=("last_ts_us", "max"))
            eps = _episodes(x["first_ts_us"].to_numpy(np.int64), x["family"].astype(str).to_numpy(),
                            x["y"].to_numpy(), 600 * 10**6)
            rows.append({"dataset": name, "split": s, "flows": len(x), "attack_flows": int(x["y"].sum()),
                         "benign_flows": int((x["y"] == 0).sum()), "attack_share": x["y"].mean(),
                         "attack_classes": x.loc[x["y"] == 1, "family"].nunique(), "episodes": len(eps),
                         "time_units": len(span),
                         "duration_h_active": x.groupby("unit")["first_ts_us"].apply(
                             lambda t: (t // 60_000_000).nunique()).sum() / 60,
                         "duration_h_span": ((span["b"] - span["a"]).sum() / 3.6e9),
                         "duration_h_span_p0.1_p99.9": x.groupby("unit")["first_ts_us"].apply(
                             lambda t: t.quantile(0.999) - t.quantile(0.001)).sum() / 3.6e9})
    df = pd.DataFrame(rows)
    df["note"] = np.where(df["dataset"] == "CIC-IDS2017",
                          "5 capture days; time-ordered 60/10/10/20 blocks within each day, 60 s embargo; duration = "
                          "sum over days of the split's first start -> last end (attack episodes are cut separately, "
                          "so split spans can overlap: quote duration_h_active); duration_h_active = 1-minute bins holding a flow start, / 60; ambiguous "
                          "attacker-address benign flows dropped",
                          "33 captures (one per class folder); time-ordered 60/10/10/20 blocks within each capture, "
                          "60 s embargo; train capped at 100k attack flows per DDoS/DoS/Mirai class, calib/test at "
                          "100k per class and split (uniform in time); duration = sum over captures of first start "
                          "-> last end, quotable for val / calib / test; TRAIN span is not a traffic duration: it bridges "
                          "recording gaps between a capture's tcpdump files (DDoS-HTTP_Flood alone 1,298 h, also with the "
                          "0.1-99.9 percentile span), so give train in flows, or duration_h_active as a lower bound "
                          "(1-minute bins holding a flow start; undercounts capped, thinned classes); rule (b) "
                          "labels, excluded flows dropped; episode = attack flows of one capture with gaps <= 600 s; "
                          "Mirai-greeth_flood has no calib attack flow and Recon-PingSweep no test attack flow under "
                          "rule (b)")
    _csv(df, "T1_dataset_statistics.csv")


def t2_rtt_matched():
    d = _rd("external_baselines/rtt_matched.obj1.csv")
    d = d[d["experiment"] == MAIN].copy()
    d["method"] = d["baseline"].map({"guida_rf": "Guida et al. RF, k = 3", "cascade (crc)": "cascade, static CRC",
                                     "cascade (crc_rolling)": "cascade, rolling CRC: full label feedback (upper bound)"})
    d = d[d["method"].notna()]
    out = d[["method", "alpha", "n_seeds", "detection_mean", "detection_ci_lo_mean", "detection_ci_hi_mean",
             "far_over_alpha_mean", "far_over_alpha_ci_lo_mean", "far_over_alpha_ci_hi_mean", "far_mean",
             "episode_detection_mean", "decided_k_le_3_attack_mean"]].rename(columns=lambda c: c.replace("_mean", ""))
    out.insert(0, "model", MAIN)
    out["evaluation"] = ("test TCP handshakes, RTT-matched by coarsened exact matching, recalibrated on matched "
                         "benign; seed mean of per-seed 95% cluster-bootstrap CIs (benign by host pair, attack by "
                         "episode)")
    out["feasibility"] = np.where((out["method"] == "cascade, static CRC") & (out["alpha"] < 0.002),
                                  "INFEASIBLE: static CRC abstains (never alerts). The RTT-matched calibration set has "
                                  "1,005 benign flows, about 500 in the CRC risk set, and alpha = 0.1% needs >= 999 "
                                  "(src/conformal/crc.py: lambda = -inf); rolling CRC adds labelled test flows", "")
    _csv(out.sort_values(["alpha", "method"]), "T2_rtt_matched.csv")


def t3_timestamp_resolution():
    m = _rd("rtt_check/matched_eval.obj1.csv")
    m = m[(m["variant"] == "all flows") & (m["method"] == "crc")]
    keep = {MAIN: ("main (no timing at k <= 2)", "full (1 us)"),
            "cic2017_dedup_q1ms_notiming_k2": ("main (no timing at k <= 2)", "1 ms"),
            ALL: ("all features (ablation)", "full (1 us)"),
            "cic2017_dedup_q1ms": ("all features (ablation)", "1 ms")}
    rows = []
    for exp, (model, res) in keep.items():
        for _, r in m[m["experiment"] == exp].iterrows():
            rows.append({"model": model, "experiment": exp, "flow_table": "current (dedup, RST 10 us)",
                         "resolution": res, "alpha": r["alpha"], "n_seeds": r["n_seeds"],
                         "detection": r["detection_mean"], "far_over_alpha": r["far_over_alpha_mean"],
                         "decided_by_packet_2_attack": r["decided_k_le_2_attack_mean"],
                         "decided_by_packet_3_attack": r["decided_k_le_3_attack_mean"],
                         "episode_detection": r["episode_detection_mean"], "quotable": "yes"})
    for res in ("10 ms", "100 ms"):
        for a in (0.001, 0.01):
            rows.append({"model": "main (no timing at k <= 2)", "experiment": "-", "flow_table": "-",
                         "resolution": res, "alpha": a, "quotable": "NOT RUN for the main model"})
    c = pd.read_csv(os.path.join(R, "superseded_captured/artefact_test/curve.obj1.csv"))
    c = c[c["host_features"].str.startswith("none")]
    for _, r in c.iterrows():
        rows.append({"model": "all features (ablation)", "experiment": "superseded_captured",
                     "flow_table": "SUPERSEDED captured table (mirror duplicates)",
                     "resolution": {"full": "full (1 us)", "q1ms": "1 ms", "q10ms": "10 ms",
                                    "q100ms": "100 ms"}[r["resolution"]],
                     "alpha": r["alpha"], "n_seeds": r["n_seeds"], "detection": r["detection_mean"],
                     "far_over_alpha": r["far_over_alpha_mean"],
                     "decided_by_packet_2_attack": r["decided_k_le_2_attack_mean"],
                     "quotable": "no (reference for the shape of the curve only)"})
    _csv(pd.DataFrame(rows), "T3_timestamp_resolution.csv")


NF_NAMES = {"nf_cse_cic_ids2018_v3": "NF-CSE-CIC-IDS2018-v3", "nf_ton_iot_v3": "NF-ToN-IoT-v3",
            "nf_unsw_nb15_v3": "NF-UNSW-NB15-v3",
            "nf_ton_iot_v3_clean": "NF-ToN-IoT-v3, label-noise sensitivity (host-day benign dropped)",
            "nf_ton_iot_v3_clean_port": "NF-ToN-IoT-v3, label-noise sensitivity (host-day-port benign dropped)"}


def _nf_role(r):
    if r["method"] == "static conformal":
        return "static conformal (comparison)"
    return {"main": "ACI corrected + skip (final)", "ablation: bound": "ACI corrected + bound (comparison)",
            "ablation: bound + skip": "ACI corrected + skip + bound (comparison)"}.get(r["role"])


def t4_netflow():
    s = _rd("netflow_summary/stress.csv")
    s["variant"] = s.apply(_nf_role, axis=1)
    s = s[s["variant"].notna() & s["alpha"].isin([0.001, 0.01])].copy()
    s["delay_s"] = s["setting"].str.extract(r"delay (\d+) s")[0].astype(float)
    out = s.assign(dataset=s["experiment"].map(NF_NAMES))[
        ["dataset", "variant", "delay_s", "alpha", "n_seeds", "far_mean_over_alpha_mean", "far_mean_over_alpha_std",
         "far_worst_over_alpha_mean", "far_worst_over_alpha_std", "detection_mean_mean"]]
    out.columns = ["dataset", "variant", "label_delay_s", "alpha", "n_seeds", "mean_period_far_over_alpha",
                   "mean_period_far_over_alpha_sd", "worst_period_far_over_alpha", "worst_period_far_over_alpha_sd",
                   "detection"]
    order = {v: i for i, v in enumerate(["ACI corrected + skip (final)", "static conformal (comparison)",
                                         "ACI corrected + bound (comparison)",
                                         "ACI corrected + skip + bound (comparison)"])}
    out = out.sort_values(["dataset", "alpha", "variant", "label_delay_s"], key=lambda c: c.map(order) if
                          c.name == "variant" else c)
    out["note"] = ("full-flow LightGBM on NetFlow v3 fields; test split cut into 10 contiguous time periods; "
                   "periods with no benign flow excluded; static conformal has no label delay")
    _csv(out, "T4_netflow_online_control.csv")


def t5_loao():
    d = _rd("m8_summary/loao_stage2_components.csv")
    out = d[["held_out", "n_held_out", "alpha", "detection_held_out_lgbm_only", "detection_held_out_hybrid",
             "detection_held_out_ae_only", "far_lgbm_only", "far_hybrid", "far_ae_only",
             "roc_auc_held_out_vs_benign_lgbm_only", "roc_auc_held_out_vs_benign_hybrid",
             "roc_auc_held_out_vs_benign_ae_only"]].copy()
    out.insert(0, "model", f"{ALL} (all-features model; LOAO not run for the main model)")
    _csv(out, "T5_leave_one_attack_out.csv")


def t6_heuristic():
    b = _rd(f"m7_summary_{MAIN}/baselines.obj1.csv")
    h = b[b["baseline"] == "heuristic_cascade"]
    out = h[["variant", "day", "n_seeds", "fpr_mean", "fpr_std", "false_alerts_per_day_mean", "detection_mean"]].copy()
    out.columns = ["threshold", "day", "n_seeds", "realised_far", "realised_far_sd", "false_alerts", "detection"]
    out.insert(0, "model", MAIN)
    ref = b[(b["baseline"] == "cascade") & (b["variant"] == "crc") & b["alpha"].isin([0.001, 0.01])]
    r = ref[["variant", "alpha", "day", "n_seeds", "fpr_mean", "fpr_std", "false_alerts_per_day_mean",
             "detection_mean"]].copy()
    r["threshold"] = "cascade static CRC, alpha = " + r["alpha"].map(lambda a: f"{a:g}") + " (reference)"
    r = r.drop(columns=["variant", "alpha"]).rename(columns={"fpr_mean": "realised_far", "fpr_std": "realised_far_sd",
                                                            "false_alerts_per_day_mean": "false_alerts",
                                                            "detection_mean": "detection"})
    r.insert(0, "model", MAIN)
    out = pd.concat([out, r[out.columns]])
    out = out.rename(columns={"false_alerts": "false_alerts_per_capture_day"})
    out.insert(out.columns.get_loc("false_alerts_per_capture_day") + 1, "false_alerts_per_24h_active",
               [cic_per_24h(v, d) for v, d in zip(out["false_alerts_per_capture_day"], out["day"])])
    out["note"] = ("heuristic cascade: alert if Stage 1 p >= h, dismiss if p <= 1 - h, Stage 2 at 0.5; realised FAR "
                   "on that day's test benign flows; false_alerts_per_capture_day = count on that day's test block "
                   "(row 'all' = count / 5 capture days); false_alerts_per_24h_active = count / active test hours "
                   "(that day's, or 8.42 h for 'all') x 24")
    _csv(out, "T6_heuristic_threshold_sweep.csv")


def t7_provisional():
    a = _rd("episode_compare/overall.obj1.csv")
    b = _rd("episode_compare/overall.obj2.csv")
    m = a.merge(b[["seed", "alpha", "variant", "packets_mean_attack"]], on=["seed", "alpha", "variant"])
    e = _rd("episode_compare/episodes.obj1.csv")
    n_ep = e.groupby(["seed", "alpha"]).size().rename("episodes").reset_index()
    m = m.merge(n_ep, on=["seed", "alpha"])
    g = m.groupby(["alpha", "variant"]).agg(n_seeds=("seed", "nunique"), episodes=("episodes", "first"),
                                             episode_detection=("episode_detection", "mean"),
                                             episode_detection_sd=("episode_detection", "std"),
                                             detection=("detection", "mean"), detection_sd=("detection", "std"),
                                             far_over_alpha=("far_over_alpha", "mean"),
                                             far_over_alpha_sd=("far_over_alpha", "std"),
                                             stage2_load=("stage2_fraction", "mean"),
                                             stage2_load_sd=("stage2_fraction", "std"),
                                             packets_mean_attack=("packets_mean_attack", "mean")).reset_index()
    g.insert(0, "model", MAIN)
    g["note"] = ("static CRC; provisional dismissal: dismissed flows keep being scored to k_max and by Stage 2, CRC "
                 "recomputed at the same alpha; stage2_load = share of test flows scored by Stage 2")
    _csv(g, "T7_provisional_dismissal.csv")


def t8_leakage():
    c = _rd("ciciot2023/leakage/capture_from_background.csv")
    f = _rd("ciciot2023/leakage/file_from_flows.csv")
    a = _rd("ciciot2023/leakage/rule_a_alerts.csv")
    rows = []
    for k, g in c.groupby("k"):
        allf = g[g["check"] == "all folders"].iloc[0]
        auc = g["auc"].dropna()
        rows.append({"k": k, "check": "capture identifiable from background flows alone (33 classes)",
                     "value": allf["balanced_accuracy"], "chance": allf["chance"], "metric": "balanced accuracy",
                     "detail": f"per-capture background vs Benign_Final AUC median {auc.median():.3f} "
                               f"(range {auc.min():.3f}-{auc.max():.3f}, {len(auc)} captures)"})
    for k, g in f.groupby("k"):
        ab = g[g["capture"] != "Benign_Final"]
        rows.append({"k": k, "check": "tcpdump file identifiable from flows within a capture",
                     "value": ab["balanced_accuracy"].median(), "chance": ab["chance"].median(),
                     "metric": "balanced accuracy, median over attack captures",
                     "detail": f"range {ab['balanced_accuracy'].min():.3f}-{ab['balanced_accuracy'].max():.3f}; "
                               f"Benign_Final {g.loc[g['capture'] == 'Benign_Final', 'balanced_accuracy'].iloc[0]:.3f}"
                               f" (chance {g.loc[g['capture'] == 'Benign_Final', 'chance'].iloc[0]:.2f})"})
    for k, g in a.groupby("k"):
        def rate(mask):
            x = g[mask]
            return (x["alert_rate_rule_a_model"] * x["n_test"]).sum() / x["n_test"].sum()
        bf = g["capture"] == "Benign_Final"
        for lab, mask, txt in (("attack", g["label_b"] == "attack", "rule (b) attack flows"),
                               ("background", (g["label_b"] == "benign") & ~bf,
                                "rule (b) benign background inside attack captures"),
                               ("benign_final", bf, "Benign_Final")):
            rows.append({"k": k, "check": f"rule (a) model (folder labels): alert rate on {txt}",
                         "value": rate(mask), "chance": np.nan, "metric": "alert rate (flow-weighted)",
                         "detail": f"{int(g.loc[mask, 'n_test'].sum())} test flows"})
    out = pd.DataFrame(rows)
    out["conclusion"] = ("rule (a) learns the capture, not the attack: background is separable by capture and the "
                         "folder-label model alerts on a large share of it; rule (b) (attacking-device MACs) used for "
                         "every reported result")
    _csv(out, "T8_ciciot_leakage_check.csv")


def t9_family_loss():
    d = _rd("dedup_audit/family_loss.csv")
    out = d[["family", "n_flows", "captured", "dd100_rst10", "lost_dd100_rst10", "lost_pct_dd100_rst10",
             "flows_losing_packets_rst10"]].copy()
    out.columns = ["family", "flows", "packets_captured", "packets_after_dedup", "packets_removed",
                   "packets_removed_pct", "flows_losing_packets"]
    out["note"] = ("whole CIC-IDS2017 flow table; frame dropped if byte-identical to one <= 100 us earlier, a TCP "
                   "RST only if <= 10 us earlier; no flow lost or split")
    _csv(out, "T9_dedup_packet_loss_per_family.csv")


def t10_m6_incidents():
    """M6 alert correlation, static CRC (headline), every window and alpha: alert / incident load per capture day
    and per 24 h of active test traffic (seed mean, sd over 5 seeds)."""
    a = _rd(f"m6_summary_{MAIN}/correlation.obj1.csv")
    b = _rd(f"m6_summary_{MAIN}/correlation.shared.csv")
    k = ["method", "alpha", "key", "window_s"]
    a, b = a[a["method"] == "crc"], b[b["method"] == "crc"]
    m = a[k + ["n_seeds", "operating_point", "detection_mean", "false_alerts_per_day_mean", "false_alerts_per_day_std",
               "false_incidents_per_day_mean", "false_incidents_per_day_std"]].merge(
        b[k + ["alert_reduction_ratio_mean", "alert_reduction_ratio_std", "attack_incidents_per_day_mean",
               "attack_incidents_per_day_std", "incidents_per_episode_median_mean"]], on=k)
    for c in ("false_alerts", "false_incidents", "attack_incidents"):
        for st in ("mean", "std"):
            m = m.rename(columns={f"{c}_per_day_{st}": f"{c}_per_capture_day_{st}"})
            m[f"{c}_per_24h_active_{st}"] = cic_per_24h(m[f"{c}_per_capture_day_{st}"])
    m = m.replace({"method": {"crc": "static CRC (headline)"}})
    m.insert(0, "model", f"{MAIN}, Stage 2 = LightGBM only")
    m["note"] = ("per capture day = count / 5 capture days; per 24 h active = count / 8.42 h of active test traffic "
                 "x 24 (1-minute bins holding a test flow start)")
    _csv(m.sort_values(["window_s", "key", "alpha"]), "T10_m6_incident_load.csv")


# ------------------------------------------------------------------------------------------------ figures
def _crossings(far, a, b):
    f = np.log10(np.clip(far, 1e-7, None))
    d = np.asarray(a) - np.asarray(b)
    return [10 ** (f[i] - d[i] * (f[i + 1] - f[i]) / (d[i + 1] - d[i]))
            for i in range(len(d) - 1) if np.sign(d[i]) != np.sign(d[i + 1]) and d[i] != d[i + 1]]


def _line(ax, x, y, key, label, **kw):
    st = STYLE[key]
    ax.plot(x, y, color=st["color"], marker=st["marker"], ls=st["ls"], label=label, markevery=kw.pop("me", None),
            **kw)


def f0_decision_flow():
    """Fig. 1: per-packet decision flow. The incident window is the 300 s one the results are reported for."""
    fig, ax = plt.subplots(figsize=(W2, 8.4 * CM))
    ax.set_xlim(12, 756)
    ax.set_ylim(384, 54)
    ax.set_aspect("equal")
    ax.axis("off")
    edge, blue = "#8a8983", STYLE["cascade"]["color"]

    def box(x, y, head, sub=None, main=False):
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x - 78, y - 24), 156, 48, boxstyle="round,pad=0,rounding_size=7", lw=1.4 if main else 0.9,
            fc="#e4eefa" if main else "white", ec=blue if main else edge))
        ax.text(x, y - 8 if sub else y, head, ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
        if sub:
            ax.text(x, y + 10, sub, ha="center", va="center", fontsize=7, color=INK_2)

    def dia(x, y, text):
        ax.add_patch(plt.Polygon([(x - 66, y), (x, y - 36), (x + 66, y), (x, y + 36)], fc="white", ec=edge, lw=0.9))
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color=INK)

    def arrow(*pts):
        if len(pts) > 2:
            ax.plot(*zip(*pts[:-1]), color=edge, lw=0.9, marker=None, ls="-", solid_joinstyle="miter")
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=edge, lw=0.9, shrinkA=0, shrinkB=0,
                                                         mutation_scale=7))

    def lab(x, y, text, ha="center"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=7, color=INK_2)

    box(100, 220, "Packet k arrives")
    box(282, 220, "Stage 1", "scores first k packets")
    dia(450, 220, "Prediction set")
    dia(450, 100, "$k = K_{\\mathrm{max}}$?")
    box(650, 100, "Stage 2", "full-flow model")
    box(650, 220, "Alert", main=True)
    box(450, 320, "Dismiss", "final")
    box(650, 320, "Incident", "same src, dst; 300 s window")
    arrow((178, 220), (204, 220))
    arrow((360, 220), (384, 220))
    arrow((516, 220), (572, 220))
    arrow((450, 256), (450, 296))
    arrow((450, 184), (450, 136))
    arrow((384, 100), (282, 100), (282, 196))
    arrow((516, 100), (572, 100))
    arrow((650, 124), (650, 196))
    arrow((650, 244), (650, 296))
    arrow((728, 100), (744, 100), (744, 370), (450, 370), (450, 344))
    lab(333, 90, "no: wait for next packet")
    lab(543, 90, "yes")
    lab(458, 160, "{benign, attack}", "left")
    lab(543, 210, "{attack}")
    lab(458, 276, "{benign}", "left")
    lab(642, 160, "attack", "right")
    lab(600, 361, "benign")
    fig.subplots_adjust(0, 0, 1, 1)
    _save(fig, "F0_decision_flow")


def f1_detection_vs_far():
    # CIC-IDS2017: seed-mean matched observed-FAR curve (static CRC), full-flow LightGBM from M7 at its alphas
    m = _rd("external_baselines/matched_observed_far.csv")
    m = m[m["method"] == "crc"]
    val = "Guida, k chosen on validation: max detection: detection"
    g = m.groupby("alpha")[["cascade_far", "cascade_detection", "Guida k=3: detection", val]].mean().reset_index()
    g = g.sort_values("cascade_far")
    ff = _rd(f"m7_summary_{MAIN}/baselines.obj1.csv")
    ff = ff[(ff["baseline"] == "full_flow_lgbm") & (ff["day"] == "all")].sort_values("fpr_mean")
    cic = {"far": g["cascade_far"].to_numpy(), "cascade": g["cascade_detection"].to_numpy(),
           "guida3": g["Guida k=3: detection"].to_numpy(), "guida_val": g[val].to_numpy(),
           "ff_far": ff["fpr_mean"].to_numpy(), "ff_det": ff["detection_mean"].to_numpy(),
           "lgbm_val": _rd("fixed_k_lgbm/cic_curve.csv").sort_values("far")["LGBM val max"].to_numpy(),
           "title": "(a) CIC-IDS2017 (static CRC)"}
    # CIC-IoT-2023: static pooled CRC; full-flow = Stage 2 LightGBM on all test flows (one alpha = 0.5%)
    c = _rd("ciciot2023/report/matched_far_curve.csv")
    c = c[c["cascade"] == "cascade, static pooled CRC"].sort_values("cascade_far")
    s2 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(R, "ciciot2023/seed*/stage2/metrics.obj1.csv")))])
    s2 = s2[(s2["subset"] == "all_test") & (s2["score"] == "lgbm")]
    iot = {"far": c["cascade_far"].to_numpy(), "cascade": c["cascade_detection"].to_numpy(),
           "guida3": c["Guida k=3: detection"].to_numpy(),
           "guida_val": c["Guida, k on validation (max detection): detection"].to_numpy(),
           "ff_far": np.array([s2["far"].mean()]), "ff_det": np.array([s2["detection_rate"].mean()]),
           "lgbm_val": _rd("fixed_k_lgbm/iot_curve.csv").sort_values("far")["LGBM val max"].to_numpy(),
           "title": "(b) CIC-IoT-2023 (static pooled CRC)"}
    _draw_f1(cic, iot)


def _draw_f1(cic, iot):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 7.6 * CM), sharey=True)
    for ax, (ds, p) in zip(axes, (("CIC-IDS2017", cic), ("CIC-IoT-2023", iot))):
        # markers staggered (each series starts at another point), so that they do not sit on top of each other
        series = (("cascade", "cascade", "Cascade (ours)"), ("guida3", "guida3", "Fixed-k RF, k = 3"),
                  ("guida_val", "guida_val", "Fixed-k RF, k chosen on validation"),
                  ("lgbm_val", "lgbm_val", "Fixed-k LightGBM, k chosen on validation"))
        st = STYLE["full_flow"]

        def curves(a, every, ms):
            for n, (key, sty, lab) in enumerate(series):
                _line(a, p["far"], p[key], sty, lab, me=(n, every), ms=ms, lw=1.1)
            a.plot(p["ff_far"], p["ff_det"], color=st["color"], marker=st["marker"], mfc="white", mew=0.9, zorder=4,
                   ls=st["ls"] if len(p["ff_far"]) > 1 else "none", markersize=ms + 0.6, label="Full-flow LightGBM")
            a.set_xscale("log")

        curves(ax, 5, 3.2)
        if ds == "CIC-IDS2017":     # above 98% the curves coincide on the full axis: enlarge that part
            ax.add_patch(plt.Rectangle((0.475, 0.02), 0.52, 0.76, transform=ax.transAxes, fc="white", ec="none", zorder=2.5))
            z = ax.inset_axes([0.595, 0.13, 0.39, 0.56], zorder=5)
            curves(z, 5, 2.6)
            z.set_xlim(1.1e-3, 0.13)
            z.set_ylim(0.985, 1.0008)
            z.set_yticks([0.985, 0.99, 0.995, 1.0], ["0.985", "0.990", "0.995", "1.000"])
            z.tick_params(labelsize=6)
            z.set_title("Enlarged: 0.985 to 1.0", loc="left", fontsize=6.5, pad=2)
        for x in _crossings(p["far"], p["cascade"], p["guida3"]):
            ax.axvline(x, color=INK_2, lw=0.7, ls=(0, (1, 1.5)))
            ax.annotate(f"crossover with\nRF, k = 3 at {x:.1e}", (x, 0.05), xytext=(-3, 0), textcoords="offset points",
                        fontsize=6.3, color=INK, va="bottom", ha="right")
        ax.set_title(p["title"], loc="left")
        ax.set_xlabel("Observed false-alarm rate on test benign flows")
        ax.set_ylim(0, 1.04)
        for i in range(len(p["far"])):
            rows.append({"dataset": ds, "observed_far": p["far"][i], "cascade": p["cascade"][i],
                         "guida_k3": p["guida3"][i], "guida_validation_k_max_detection": p["guida_val"][i],
                         "lightgbm_validation_k_max_detection": p["lgbm_val"][i]})
        for x, y in zip(p["ff_far"], p["ff_det"]):
            rows.append({"dataset": ds, "observed_far": x, "full_flow_lightgbm": y})
        for x in _crossings(p["far"], p["cascade"], p["guida3"]):
            rows.append({"dataset": ds, "observed_far": x, "crossover_cascade_vs_guida_k3": True})
    axes[0].set_ylabel("Attack-flow detection rate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.11, 1, 1))
    _save(fig, "F1_detection_vs_observed_far", pd.DataFrame(rows))


def f2_ttd_cdf():
    """(a) Per-episode TTD CDF of the cascade (static CRC, alpha = 0.1%, five seeds pooled). (b) Median TTD over the
    detected episodes with 95% block-bootstrap CI, one row per method. Per-episode TTDs of the baselines are not saved,
    so they have no CDF; they get their own panel because a height in panel (a) would read as a share of episodes."""
    eps = pd.concat([pd.read_csv(p).assign(seed=p.split("/")[-3]) for p in
                     sorted(glob.glob(os.path.join(R, MAIN, "seed*/m5/episodes.csv")))])
    e = eps[(eps["method"] == "crc") & np.isclose(eps["alpha"], 0.001)]
    t = np.sort(e["ttd_s"].dropna().to_numpy() * 1e3)
    rows = [{"method": "cascade crc", "alpha": 0.001, "ttd_ms": v, "cdf": (k + 1) / len(e), "kind": "per-episode"}
            for k, v in enumerate(t)]
    bv = _rd(f"m8_summary_{MAIN}/block_bootstrap_values.csv")
    for meth, a in (("cascade crc", 0.001), ("Guida k=3", 0.001), ("full_flow_lgbm", 0.001),
                    ("TRIAGE delta=0.01, analyst 2%", None)):
        r = bv[bv["method"] == meth]
        r = r[np.isclose(r["alpha"], a)] if a is not None else r
        m = r[r["metric"] == "episode_ttd_median_s"].iloc[0]
        rows.append({"method": meth, "alpha": a, "ttd_ms": m["value"] * 1e3, "kind": "bootstrap median",
                     "ci_lo_ms": m["ci95_low"] * 1e3, "ci_hi_ms": m["ci95_high"] * 1e3})
    _draw_f2(pd.DataFrame(rows))


def _draw_f2(d):
    # share of episodes detected: from the headline table, so figure and table cannot disagree
    t0 = pd.read_csv(os.path.join(TAB, "T0a_headline_cic2017.csv"))
    t0 = t0[(t0["alpha"].isna()) | np.isclose(t0["alpha"], 0.001)].set_index("method")["episode_detection"]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W1, 10.4 * CM), sharex=True, height_ratios=(1.2, 1))
    c = d[d["kind"] == "per-episode"].sort_values("ttd_ms")
    st = STYLE["cascade"]
    ax.step(np.r_[c["ttd_ms"], 2e4], np.r_[c["cdf"], c["cdf"].iloc[-1]], where="post", color=st["color"], lw=1.3)
    ax.set_ylabel("Cumulative share\nof attack episodes")
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) Cascade, all episodes", loc="left")
    m = d[d["kind"] == "bootstrap median"].set_index("method")
    pick = (("cascade", "cascade crc", "Cascade, static CRC (headline)", "Cascade (ours)"),
            ("guida3", "Guida k=3", "Guida et al. RF, k = 3", "Fixed-k RF, k = 3"),
            ("full_flow", "full_flow_lgbm", "Full-flow LightGBM", "Full-flow LightGBM"),
            ("triage", "TRIAGE delta=0.01, analyst 2%", "TRIAGE (delta = 0.01, analyst 2%)", "TRIAGE (δ = 0.01)"))
    names = []
    for y, (key, meth, tname, lab) in enumerate(pick):
        r, st = m.loc[meth], STYLE[key]
        bx.errorbar([r["ttd_ms"]], [y], xerr=[[r["ttd_ms"] - r["ci_lo_ms"]], [r["ci_hi_ms"] - r["ttd_ms"]]],
                    color=st["color"], marker=st["marker"], ls="none", capsize=3, markersize=3.6, elinewidth=1)
        names.append(f"{lab}\ndetects {t0[tname] * 100:.0f}%")
    bx.set_yticks(range(len(pick)), names, fontsize=6.3)
    bx.set_ylim(len(pick) - 0.5, -0.5)
    bx.set_title("(b) Median over detected episodes, 95% CI", loc="left")
    bx.set_xscale("log")
    bx.set_xlim(0.03, 2e4)
    bx.set_xlabel("Episode time to detect (ms)")
    fig.tight_layout(h_pad=2.0)
    _save(fig, "F2_episode_ttd_cdf", d)


# F3 at alpha = 1%: at 0.1% the RTT-matched calibration set (1,005 benign flows, ~500 in the CRC risk set) is too
# small for static CRC (needs >= 999), which then abstains; the 0.1% values stay in the data CSV and T2.
F3_ALPHA = 0.01


def f3_shortcut():
    """Cascade (static CRC, LightGBM-only Stage 2) from the RTT check (all flows / RTT-matched, recalibrated on matched
    benign); Guida k = 3: all flows from the external summary, RTT-matched from rtt_matched (with timing:
    cic2017_main_guida_rtt)."""
    s = _rd("external_baselines/summary.obj1.csv")
    rt = _rd("external_baselines/rtt_matched.obj1.csv")
    me = _rd("rtt_check/matched_eval.obj1.csv")
    me = me[me["method"] == "crc"]
    rows = []
    for a in (0.001, 0.01):
        for exp, gexp_rtt, feat in ((ALL, "cic2017_main_guida_rtt", "timing at k ≤ 2"), (MAIN, MAIN, "no timing at k ≤ 2")):
            for ev, var in (("all test flows", "all flows"),
                            ("RTT-matched TCP handshakes", "TCP handshakes, RTT-matched (CEM), recalibrated on matched benign")):
                r = me[(me["experiment"] == exp) & (me["variant"] == var) & np.isclose(me["alpha"], a)]
                rows.append({"alpha": a, "evaluation": ev, "features": feat, "method": "Cascade (ours)",
                             "experiment": exp, "detection": r["detection_mean"].iloc[0] if len(r) else np.nan,
                             "ci_lo": r["detection_ci_lo_mean"].iloc[0] if len(r) else np.nan,
                             "ci_hi": r["detection_ci_hi_mean"].iloc[0] if len(r) else np.nan})
            r = s[(s["experiment"] == exp) & (s["split"] == "test") & (s["baseline"] == "guida_rf") &
                  (s["variant"] == "k=3") & np.isclose(s["alpha"], a)]
            rows.append({"alpha": a, "evaluation": "all test flows", "features": feat, "method": "Guida et al. RF, k = 3",
                         "experiment": exp, "detection": r["detection_mean"].iloc[0] if len(r) else np.nan,
                         "detection_sd": r["detection_std"].iloc[0] if len(r) else np.nan})
            r = rt[(rt["experiment"] == gexp_rtt) & (rt["baseline"] == "guida_rf") & np.isclose(rt["alpha"], a)]
            rows.append({"alpha": a, "evaluation": "RTT-matched TCP handshakes", "features": feat,
                         "method": "Guida et al. RF, k = 3", "experiment": gexp_rtt,
                         "detection": r["detection_mean"].iloc[0] if len(r) else np.nan,
                         "ci_lo": r["detection_ci_lo_mean"].iloc[0] if len(r) else np.nan,
                         "ci_hi": r["detection_ci_hi_mean"].iloc[0] if len(r) else np.nan})
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(W1, 6.2 * CM), sharey=True)
    a = F3_ALPHA
    for ax, ev in zip(axes, ("all test flows", "RTT-matched TCP handshakes")):
        x = np.arange(2)
        for j, (meth, key) in enumerate((("Cascade (ours)", "cascade"), ("Guida et al. RF, k = 3", "guida3"))):
            st = STYLE[key]
            for i, feat in enumerate(("timing at k ≤ 2", "no timing at k ≤ 2")):
                r = d[(d["alpha"] == a) & (d["evaluation"] == ev) & (d["features"] == feat) & (d["method"] == meth)].iloc[0]
                xi = x[i] + (j - 0.5) * 0.38
                if np.isnan(r["detection"]):
                    ax.text(xi, 0.03, "not\nrun", ha="center", va="bottom", fontsize=6, color=INK_2)
                    ax.bar(xi, 1.0, 0.34, color="none", edgecolor=plots.GRID, lw=0.6, hatch="////")
                    continue
                ax.bar(xi, r["detection"], 0.34, color=st["color"], edgecolor="white", lw=0.8,
                       hatch=None if key == "cascade" else "////",
                       label=meth.replace("Guida et al. RF", "Fixed-k RF") if i == 0 else None)
                if not np.isnan(r.get("ci_lo", np.nan)):
                    ax.errorbar(xi, r["detection"], yerr=[[r["detection"] - r["ci_lo"]], [r["ci_hi"] - r["detection"]]],
                                color=INK, lw=0.7, capsize=1.5)
                if r["detection"] > 0.25:
                    ax.text(xi, 0.04, f"{r['detection']:.2f}", ha="center", va="bottom", fontsize=6, rotation=90,
                            color="white", fontweight="bold",
                            bbox=dict(boxstyle="square,pad=0.1", fc=st["color"], ec="none"))
                else:
                    ax.text(xi, r.get("ci_hi", r["detection"]) + 0.02, f"{r['detection']:.2f}", ha="center",
                            va="bottom", fontsize=6, rotation=90, color=INK)
        ax.set_xticks(x, ["timing\nat k ≤ 2", "no timing\nat k ≤ 2\n(main)"])
        ax.set_title(ev.replace("RTT-matched TCP handshakes", "RTT-matched"), loc="left")
        ax.set_ylim(0, 1.12)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"Detection rate (α = {F3_ALPHA * 100:g}%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
    _save(fig, "F3_shortcut_effect", d)


FLOOR = 3e-3   # F4: periods with FAR = 0 are drawn on a floor line labelled "0" (log axis)


def f4_netflow_periods():
    frames = []
    for exp in ("nf_cse_cic_ids2018_v3", "nf_ton_iot_v3", "nf_unsw_nb15_v3"):
        for p in sorted(glob.glob(os.path.join(R, exp, "seed*/netflow/stress.csv"))):
            d = pd.read_csv(p)
            d = d[d["period"].astype(str) != "all"]
            frames.append(d.assign(experiment=exp, seed=p.split("/")[-3]))
    d = pd.concat(frames)
    d["period"] = d["period"].astype(int)
    stat = d[d["method"] == "static conformal"].assign(series="static")
    aci = d[(d["method"] == "ACI") & d["setting"].str.contains("corrected denominator, skip") &
            ~d["setting"].str.contains("alpha_t in") & d["setting"].str.startswith("delay 300 s")].assign(series="aci")
    d = pd.concat([stat, aci])
    d = d[d["alpha"].isin([0.001, 0.01])]
    g = d.groupby(["experiment", "series", "alpha", "period"]).agg(
        far_over_alpha=("far_over_alpha", "mean"), lo=("far_over_alpha", "min"), hi=("far_over_alpha", "max"),
        attack_share=("attack_share", "mean"), n_seeds=("seed", "nunique")).reset_index()
    exps = ("nf_cse_cic_ids2018_v3", "nf_ton_iot_v3", "nf_unsw_nb15_v3")
    fig, axes = plt.subplots(2, 3, figsize=(W2, 9.0 * CM), sharex=True)
    for i, a in enumerate((0.001, 0.01)):
        for j, exp in enumerate(exps):
            ax = axes[i, j]
            for ser, key, lab in (("static", "static", "Static conformal"),
                                  ("aci", "cascade", "ACI, corrected + skip (ours)")):
                x = g[(g["experiment"] == exp) & (g["series"] == ser) & (g["alpha"] == a)].sort_values("period")
                st = STYLE[key]
                fl = lambda v: np.maximum(v, FLOOR)   # noqa: E731  FAR = 0 drawn on the "0" floor line
                ax.fill_between(x["period"] + 1, fl(x["lo"]), fl(x["hi"]), color=st["color"], alpha=0.15, lw=0)
                ax.plot(x["period"] + 1, fl(x["far_over_alpha"]), color=st["color"], marker=st["marker"],
                        ls=st["ls"], label=lab)
            ax.axhline(1, color=INK_2, lw=0.8, ls=":")
            ax.axhline(FLOOR, color=plots.GRID, lw=2.5, zorder=0)
            ax.set_yscale("log")
            ax.set_ylim(FLOOR / 1.6, None)
            ticks = [t for t in (0.01, 0.1, 1, 10, 100) if t < ax.get_ylim()[1]]
            ax.set_yticks([FLOOR] + ticks, ["0"] + [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(NF_NAMES[exp].replace("-v3", " v3"), loc="left")
            if j == 0:
                ax.set_ylabel(f"FAR ÷ α  (α = {a * 100:g}%)")
            if i == 1:
                ax.set_xlabel("Test period (time order)")
            ax.set_xticks(range(1, 11, 3))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=0.6, w_pad=0.6, rect=(0, 0.05, 1, 1))
    g["experiment"] = g["experiment"].map(NF_NAMES)
    g["period"] = g["period"] + 1
    _save(fig, "F4_netflow_far_per_period", g.rename(columns={"lo": "seed_min", "hi": "seed_max"}))


def f5_scaling():
    _draw_f5(_rd("core_scaling/core_scaling_summary.csv").sort_values("workers"))


def _draw_f5(s):
    w = s["workers"].to_numpy()
    thr = s["throughput_flows_per_s_mean"].to_numpy() / 1e3
    sd = s["throughput_flows_per_s_std"].to_numpy() / 1e3 if "throughput_flows_per_s_std" in s else None
    fig, ax = plt.subplots(figsize=(W1, 5.2 * CM))
    st = STYLE["ideal"]
    ax.plot(w, w * thr[0], color=st["color"], ls=st["ls"], lw=1, label="Ideal linear scaling")
    st = STYLE["cascade"]
    ax.errorbar(w, thr, yerr=sd, color=st["color"], marker=st["marker"], ls=st["ls"], capsize=2, label="Measured")
    for x, y, e in zip(w, thr, s["scaling_efficiency_mean"] if "scaling_efficiency_mean" in s else [np.nan] * len(w)):
        ax.annotate(f"{y:.1f}k" + ((" " if x == w.min() else "\n") + f"(eff. {e:.2f})" if np.isfinite(e) else ""), (x, y),
                    xytext=(9, -2) if x == w.min() else (4, -10), textcoords="offset points", fontsize=6.3,
                    va="center" if x == w.min() else "baseline", color=INK)
    ax.set_xticks(w)
    ax.set_xlabel("Worker processes (one per physical core)")
    ax.set_ylabel("Throughput (thousand flows/s)")
    ax.set_ylim(0, w.max() * thr[0] * 1.08)
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, "F5_throughput_vs_cores", s)


def main():
    for f in (t0_headline_cic2017, t0_headline_ciciot, t1_dataset_stats, t2_rtt_matched, t3_timestamp_resolution, t4_netflow, t5_loao, t6_heuristic,
              t7_provisional, t8_leakage, t9_family_loss, t10_m6_incidents,
              f0_decision_flow, f1_detection_vs_far, f2_ttd_cdf, f3_shortcut, f4_netflow_periods, f5_scaling):
        f()


if __name__ == "__main__":
    main()
