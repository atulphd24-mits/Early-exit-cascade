"""
Artefact test for the early exits (Paper 4): what do the k = 1-2 Stage 1 decisions rest on?

  python scripts/artefact_test.py importance [exp ...]   SHAP + gain per feature group at k = 1, 2, per family
  python scripts/artefact_test.py families  [exp ...]    cascade per family: detection, packets, exits at k <= 2
  python scripts/artefact_test.py ecn                    ECE / CWR bits in the first packet, attack vs benign
  python scripts/artefact_test.py curve     [exp ...]    cascade overall per timestamp resolution, with and
                                                         without host features (Paper 4 response-time headline curve)

Default experiment for importance: cic2017_main; for families: main and the timing / host-feature
variants that have Stage 1 and Stage 2 models. Writes results/artefact_test/.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402
from src.data.pcap_flows import FLAG_NAMES  # noqa: E402
from src.data.prefix_features import is_timing  # noqa: E402
from src.eval.m5_eval import build_context, decide, episode_ttd, lambdas  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402
from src.eval.stage2_eval import load_all  # noqa: E402
from src.models.stage1_lgbm import PrefixData, Stage1  # noqa: E402

OUT = "results/artefact_test"
FAMILY_VARIANTS = ["cic2017_main", "cic2017_q1ms", "cic2017_q10ms", "cic2017_q100ms", "cic2017_notiming",
                   "cic2017_allfeat", "cic2017_dport"]
ALPHAS = (0.001, 0.01)
METHODS = ("union", "crc_rolling")
# (experiment, timestamp resolution, host features): TTL is never extracted and IP addresses are never
# features, so "host features" means IP-length sizes / header length / TCP window (allfeat) or dst port (dport)
CURVE = [(f"cic2017_{h}{'_' if h and q else ''}{q}", q or "full", lab)
         for h, lab in (("main", "none (host-agnostic)"), ("allfeat", "sizes, header, TCP window"), ("dport", "dst port"))
         for q in ("", "q1ms", "q10ms", "q100ms")]
CURVE = [(e.replace("cic2017_main_", "cic2017_"), q, lab) for e, q, lab in CURVE]
PER_FAMILY_ROWS = 20_000   # test rows per family (and benign) for SHAP


def group(col):
    """Feature group: the host-identifying candidates first, then the behavioural ones."""
    if col.startswith(("size_", "pos_size_", "hdr_", "init_win_")) or col in ("bytes_per_s", "bwd_fwd_bytes"):
        return "host: IP sizes / header / TCP window"
    if col == "dst_port":
        return "host: port"
    if is_timing(col):
        return "timing"
    if col.startswith(("ece_", "cwr_")):
        return "flags: ECE/CWR counts"
    if col.startswith("pos_flags_"):
        return "flags: per-packet (all bits)"
    if col.startswith(FLAG_NAMES):
        return "flags: other counts"
    if col.startswith(("pay_", "pos_pay_")) or col in ("bwd_fwd_pay",):
        return "payload"
    if col == "proto":
        return "protocol"
    return "direction / counts"


def seeds(exp, need):
    return sorted(int(p.split("seed")[-1].split(os.sep)[0]) for p in glob.glob(f"results/{exp}/seed*")
                  if all(os.path.exists(os.path.join(p, n)) for n in need))


def cfg_for(exp, seed):
    cfg = load_config(f"configs/{exp}.yaml")
    cfg["seed"] = seed
    cfg["name"] = f"{exp}/seed{seed}"
    return cfg


def importance(exps):
    rows = []
    for exp in exps:
        for seed in seeds(exp, ["stage1/models/per_k/meta.json"]):
            cfg = cfg_for(exp, seed)
            fc = cfg["features"]
            test = load_all(cfg)["test"]
            s1 = Stage1.load(f"results/{exp}/seed{seed}/stage1/models/per_k")
            rng = np.random.default_rng(seed)
            fam = test["family"].to_numpy()
            keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(fam == f),
                                                      min(PER_FAMILY_ROWS, (fam == f).sum()), replace=False)
                                           for f in np.unique(fam)]))
            pdat = PrefixData(test, cfg["flows"]["k_max"], fc["use_dst_port"], fc.get("drop", []), fc.get("set", "all"))
            for k in (1, 2):
                X, idx = pdat.at(k, keep)
                b = s1.booster(k)
                contrib = b.predict(X, num_iteration=b.best_iteration, pred_contrib=True)[:, :-1]
                shap = pd.DataFrame(np.abs(contrib), columns=X.columns)
                shap["family"] = fam[idx]
                by_fam = shap.groupby("family").mean()
                gain = pd.Series(b.feature_importance("gain", iteration=b.best_iteration), index=b.feature_name())
                for f, r in by_fam.iterrows():
                    for col, v in r.items():
                        rows.append({"experiment": exp, "seed": seed, "k": k, "family": f, "feature": col,
                                     "group": group(col), "mean_abs_shap": v, "gain": gain.get(col, 0.0)})
            print(f"[importance] {exp} s{seed} done", flush=True)
    df = pd.DataFrame(rows)
    # share of |SHAP| per group, per family and k, then mean over seeds
    tot = df.groupby(["experiment", "seed", "k", "family"])["mean_abs_shap"].transform("sum")
    df["shap_share"] = df["mean_abs_shap"] / tot
    g = df.groupby(["experiment", "k", "family", "group", "seed"])["shap_share"].sum().reset_index()
    g = g.groupby(["experiment", "k", "family", "group"])["shap_share"].agg(["mean", "std"]).reset_index()
    write_results(g, f"{OUT}/importance_groups.csv")
    gain = df[df["family"] == df["family"].iloc[0]].groupby(["experiment", "k", "group", "seed"])["gain"].sum()
    gain = (gain / gain.groupby(["experiment", "k", "seed"]).transform("sum")).groupby(
        ["experiment", "k", "group"]).agg(["mean", "std"]).reset_index()
    write_results(gain, f"{OUT}/gain_groups.csv")
    top = df.groupby(["experiment", "k", "family", "feature", "group"])["shap_share"].mean().reset_index()
    top = top.sort_values("shap_share", ascending=False).groupby(["experiment", "k", "family"]).head(5)
    write_results(top.sort_values(["experiment", "k", "family", "shap_share"], ascending=[True, True, True, False]),
                  f"{OUT}/importance_top_features.csv")
    pd.set_option("display.width", 220, "display.max_rows", 400)
    print(gain.round(3).to_string(index=False))
    print(g.pivot_table(index=["k", "family"], columns="group", values="mean").round(2).to_string())


def families(exps):
    rows = []
    for exp in exps:
        for seed in seeds(exp, ["stage1/models/per_k/meta.json", "stage2/model"]):
            cfg = cfg_for(exp, seed)
            ctx = build_context(cfg, log=lambda *_: None)
            test = ctx["test"]
            y, fam = test["y"], test["family"]
            n_pk = ctx["split"]["test"]["n_pkts"].to_numpy()
            tz = int(cfg["splits"].get("tz_offset_h", -4) * 3600e6)
            n_days = len(np.unique((test["first"] + tz) // 86_400_000_000))
            for alpha in ALPHAS:
                lam_by, _ = lambdas(ctx, alpha)
                for method in METHODS:
                    alert, stage, exit_k, _ = decide(ctx, method, lam_by[method])
                    packets = np.where(stage == 1, exit_k, n_pk)
                    base = {"experiment": exp, "seed": seed, "alpha": alpha, "method": method,
                            "far": alert[y == 0].mean(), "false_alerts_per_day": alert[y == 0].sum() / n_days}
                    for f in np.unique(fam):
                        m = fam == f
                        rows.append({**base, "family": f, "n_flows": int(m.sum()),
                                     "detection": alert[m].mean() if y[m].any() else np.nan,
                                     "packets_median": float(np.median(packets[m])),
                                     "packets_mean": float(packets[m].mean()),
                                     "exit_k_le_2": float(((stage == 1) & (exit_k <= 2))[m].mean()),
                                     "escalated": float((stage[m] == 2).mean())})
            print(f"[families] {exp} s{seed} done", flush=True)
    df = pd.DataFrame(rows)
    write_results(df, f"{OUT}/families_by_seed.csv")
    keys = ["experiment", "alpha", "method", "family"]
    met = ["detection", "packets_median", "packets_mean", "exit_k_le_2", "escalated", "far", "false_alerts_per_day"]
    agg = df.groupby(keys)[met].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys)["seed"].nunique()
    write_results(agg.reset_index(), f"{OUT}/families.csv")
    pd.set_option("display.width", 250, "display.max_rows", 600)
    v = agg.reset_index()
    v = v[(v["method"] == "crc_rolling") & (v["alpha"] == 0.001)]
    print(v.pivot_table(index="family", columns="experiment", values="detection_mean").round(3).to_string())
    print(v.pivot_table(index="family", columns="experiment", values="packets_median_mean").round(1).to_string())


def curve(exps):
    meta = {e: (q, lab) for e, q, lab in CURVE}
    rows = []
    for exp in exps:
        for seed in seeds(exp, ["stage1/models/per_k/meta.json", "stage2/model"]):
            cfg = cfg_for(exp, seed)
            ctx = build_context(cfg, log=lambda *_: None)
            test = ctx["test"]
            y = test["y"]
            n_pk = ctx["split"]["test"]["n_pkts"].to_numpy()
            tz = int(cfg["splits"].get("tz_offset_h", -4) * 3600e6)
            n_days = len(np.unique((test["first"] + tz) // 86_400_000_000))
            for alpha in ALPHAS:
                lam_by, _ = lambdas(ctx, alpha)
                for method in METHODS:
                    alert, stage, exit_k, t_dec = decide(ctx, method, lam_by[method])
                    packets = np.where(stage == 1, exit_k, n_pk)
                    ep = episode_ttd(test, alert, t_dec)
                    att, ben = y == 1, y == 0
                    rows.append({"experiment": exp, "resolution": meta.get(exp, ("?", "?"))[0],
                                 "host_features": meta.get(exp, ("?", "?"))[1], "seed": seed, "alpha": alpha,
                                 "method": method, "detection": alert[att].mean(), "far": alert[ben].mean(),
                                 "far_over_alpha": alert[ben].mean() / alpha,
                                 "false_alerts_per_day": alert[ben].sum() / n_days,
                                 "packets_median_attack": float(np.median(packets[att])),
                                 "packets_median_benign": float(np.median(packets[ben])),
                                 "decided_k_le_2_attack": float(((stage == 1) & (exit_k <= 2))[att].mean()),
                                 "episode_detection": float(ep["ttd_s"].notna().mean()),
                                 "episode_ttd_median_s": float(ep["ttd_s"].median())})
            print(f"[curve] {exp} s{seed} done", flush=True)
    df = pd.DataFrame(rows)
    write_results(df, f"{OUT}/curve_by_seed.csv")
    keys = ["experiment", "resolution", "host_features", "alpha", "method"]
    met = ["detection", "far", "far_over_alpha", "false_alerts_per_day", "packets_median_attack",
           "packets_median_benign", "decided_k_le_2_attack", "episode_detection", "episode_ttd_median_s"]
    agg = df.groupby(keys)[met].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys)["seed"].nunique()
    write_results(agg.reset_index(), f"{OUT}/curve.csv")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    v = agg.reset_index()
    print(v[v["method"] == "crc_rolling"][["host_features", "resolution", "alpha", "n_seeds", "detection_mean",
                                            "far_over_alpha_mean", "packets_median_attack_mean",
                                            "decided_k_le_2_attack_mean", "episode_ttd_median_s_mean"]]
          .round(4).to_string(index=False))


def ecn():
    cfg = load_config("configs/cic2017_main.yaml")
    rows = []
    for s, df in load_all(cfg).items():
        f1 = df["flags_1"].to_numpy().astype(np.int64)
        f1 = np.where(f1 < 0, 0, f1)
        for bit, name in ((6, "ece"), (7, "cwr")):
            on = (f1 >> bit) & 1
            for fam, v in pd.Series(on).groupby(df["family"].to_numpy()).mean().items():
                rows.append({"split": s, "flag": name, "family": fam, "first_packet_share": v})
    df = pd.DataFrame(rows)
    write_results(df, f"{OUT}/ecn_first_packet.csv")
    print(df.pivot_table(index="family", columns=["flag", "split"], values="first_packet_share").round(4).to_string())


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if cmd == "importance":
        importance(args or ["cic2017_main"])
    elif cmd == "families":
        families(args or FAMILY_VARIANTS)
    elif cmd == "ecn":
        ecn()
    elif cmd == "curve":
        curve(args or [e for e, _, _ in CURVE])
