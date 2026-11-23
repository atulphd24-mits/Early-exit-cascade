"""
RTT / topology check on CIC-IDS2017 (Paper 4, objective 2): is the 2-packet early exit network distance?

  python scripts/rtt_check.py dist [exp ...]           a. packet-1 -> packet-2 gap and SYN -> SYN-ACK RTT,
                                                          per attack family and per benign path
  python scripts/rtt_check.py importance [exp ...]     b. k = 2 Stage 1: |SHAP| and gain share of the timing
                                                          features (at k = 2 they are all functions of the gap)
  python scripts/rtt_check.py eval [exp ...]           c/d. cascade overall, with benign restricted to
                                                          LAN -> LAN (as scored, and recalibrated on LAN -> LAN
                                                          benign) and with attacks / benign matched on gap or
                                                          RTT bins; d = the same on the notiming_k2 models
  python scripts/rtt_check.py eval_rtt [exp ...]       c. only the RTT-matched set (CEM on SYN -> SYN-ACK RTT bins),
                                                          recalibrated on the matched benign flows
  python scripts/rtt_check.py counts [exp]             LAN -> LAN benign flows / host pairs / episodes per split
  python scripts/rtt_check.py episodes [exp ...]       3. per-family episode detection; size of missed episodes

Paths: "int" = the victim LAN 192.168.10.0/24, "ext" = everything else. In CIC-IDS2017 almost every attack
comes from 172.16.0.1 (the attacker's NAT address on the firewall), i.e. ext -> int. Writes results/rtt_check/.
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402
from src.data.prefix_features import is_timing  # noqa: E402
from src.data.splits import _episodes  # noqa: E402
import src.eval.m5_eval as m5  # noqa: E402
from src.eval.objectives import read_results, write_results  # noqa: E402
from src.eval.stage2_eval import load_all  # noqa: E402
from src.models.stage1_lgbm import PrefixData, Stage1  # noqa: E402

OUT = "results/rtt_check"
LAN = "192.168.10."
ALPHAS = (0.001, 0.01)
METHODS = ("union", "crc_rolling")
# (resolution, flow table). Since the dedup-default switch every cic2017_* config is on the deduplicated table
# (duplicate frames within 100 us dropped, TCP RSTs only within 10 us), so cic2017_main is the full-resolution
# base and cic2017_dedup is the same model. Captured-table and RST-unexempted (dd100) results:
# results/superseded_captured/rtt_check, results/superseded_dd100/rtt_check.
TABLE = "dedup (RST 10 us)"
VARIANTS = {"cic2017_main": ("full", TABLE), "cic2017_dedup_q1ms": ("1 ms", TABLE),
            "cic2017_dedup_notiming_k2": ("full", TABLE), "cic2017_dedup_q1ms_notiming_k2": ("1 ms", TABLE),
            "cic2017_dedup_rttnorm": ("full", TABLE), "cic2017_dedup_q1ms_rttnorm": ("1 ms", TABLE)}


def timing_treatment(exp):
    if "rttnorm" in exp:
        return "none at k<=2; k>=3 in units of the flow's RTT"
    return "none at k<=2" if "notiming_k2" in exp else "raw"
EVAL_DEFAULT = list(VARIANTS)
BASE_MODELS = ["cic2017_main", "cic2017_dedup_q1ms"]
# log-spaced gap / RTT bins in microseconds, plus "no second packet" / "no handshake" handled as their own bin
BINS = np.r_[0, 10 ** np.arange(0, 8.01, 0.25)]
PER_GROUP_ROWS = 20_000
SYN, ACK = 1 << 1, 1 << 4


def path(df):
    s = df["src_ip"].astype(str).str.startswith(LAN).to_numpy()
    d = df["dst_ip"].astype(str).str.startswith(LAN).to_numpy()
    return np.where(s & d, "int->int", np.where(s, "int->ext", np.where(d, "ext->int", "ext->ext")))


def gap12(df):
    """Packet 1 -> packet 2 gap (us); NaN for one-packet flows."""
    t1, t2 = df["t_1"].to_numpy(np.float64), df["t_2"].to_numpy(np.float64)
    return np.where((df["n_pkts"].to_numpy() >= 2) & (t2 >= 0), t2 - t1, np.nan)


def handshake_rtt(df):
    """SYN (fwd, no ACK) -> SYN-ACK (bwd) as packets 1 and 2 of a TCP flow (us); NaN otherwise."""
    f1, f2 = df["flags_1"].to_numpy(np.int64), df["flags_2"].to_numpy(np.int64)
    ok = ((df["proto"].to_numpy() == 6) & (f1 >= 0) & ((f1 & SYN) > 0) & ((f1 & ACK) == 0)
          & (df["dir_2"].to_numpy() == 1) & ((f2 & SYN) > 0) & ((f2 & ACK) > 0))
    return np.where(ok, df["t_2"].to_numpy(np.float64) - df["t_1"].to_numpy(np.float64), np.nan)


def group_of(df):
    """Attack family for attacks, 'Benign <path>' for benign."""
    fam = df["family"].astype(str).to_numpy()
    return np.where(df["y"].to_numpy() == 1, fam, "Benign " + path(df))


def seeds(exp, need=("stage1/models/per_k/meta.json", "stage2/model")):
    return sorted(int(p.split("seed")[-1].split(os.sep)[0]) for p in glob.glob(f"results/{exp}/seed*")
                  if all(os.path.exists(os.path.join(p, n)) for n in need))


def cfg_for(exp, seed):
    cfg = load_config(f"configs/{exp}.yaml")
    cfg["seed"], cfg["name"] = seed, f"{exp}/seed{seed}"
    return cfg


def _q(x, qs=(10, 25, 50, 75, 90)):
    x = x[np.isfinite(x)]
    return {f"p{q}_us": float(np.percentile(x, q)) if len(x) else np.nan for q in qs}


def dist(exps):
    """All splits of each experiment's flow table (main = as captured, dedup = duplicate frames dropped)."""
    rows = []
    for exp in exps:
        df = pd.concat(load_all(cfg_for(exp, 42)).values(), ignore_index=True)
        g, p, gap, rtt = group_of(df), path(df), gap12(df), handshake_rtt(df)
        y = df["y"].to_numpy()
        same = ((df["dir_1"] == df["dir_2"]) & (df["size_1"] == df["size_2"]) & (df["flags_1"] == df["flags_2"])
                & (df["pay_1"] == df["pay_2"])).to_numpy()
        dup = same & (gap < 50)     # packet 2 a copy of packet 1 within 50 us
        for grp in np.unique(g):
            for pth in ["all", *np.unique(p[g == grp])]:
                m = (g == grp) & ((p == pth) if pth != "all" else True)
                if pth != "all" and m.sum() < 50:
                    continue
                gm, rm = gap[m], rtt[m]
                fin = gm[np.isfinite(gm)]
                rows.append({"experiment": exp, "group": grp, "attack": bool(y[m][0]), "path": pth,
                             "n_flows": int(m.sum()), "share_2plus_pkts": float(np.isfinite(gm).mean()),
                             **{f"gap_{k}": v for k, v in _q(gm).items()},
                             "gap_share_lt_100us": float((fin < 100).mean()) if len(fin) else np.nan,
                             "gap_share_lt_1ms": float((fin < 1000).mean()) if len(fin) else np.nan,
                             "share_pkt2_copy_of_pkt1": float(dup[m].mean()),
                             "share_handshake": float(np.isfinite(rm).mean()),
                             **{f"rtt_{k}": v for k, v in _q(rm, (10, 50, 90)).items()}})
    out = pd.DataFrame(rows)
    write_results(out, f"{OUT}/gap_distribution.csv")
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(out[out["path"] == "all"].drop(columns=["path"]).round(3).to_string(index=False))
    print(out[out["path"] != "all"][["experiment", "group", "path", "n_flows", "gap_p50_us", "gap_share_lt_1ms",
                                     "share_pkt2_copy_of_pkt1", "rtt_p50_us"]]
          .round(3).to_string(index=False))


def importance(exps):
    rows = []
    for exp in exps:
        for seed in seeds(exp, ("stage1/models/per_k/meta.json",)):
            cfg = cfg_for(exp, seed)
            fc = cfg["features"]
            test = load_all(cfg)["test"]
            g = group_of(test)
            rng = np.random.default_rng(seed)
            reach2 = test["n_pkts"].to_numpy() >= 2
            keep = np.sort(np.concatenate([rng.choice(np.flatnonzero((g == v) & reach2),
                                                      min(PER_GROUP_ROWS, ((g == v) & reach2).sum()), replace=False)
                                           for v in np.unique(g[reach2])]))
            pdat = PrefixData(test, cfg["flows"]["k_max"], fc["use_dst_port"], fc.get("drop", []), fc.get("set", "all"))
            X, idx = pdat.at(2, keep)
            b = Stage1.load(f"results/{exp}/seed{seed}/stage1/models/per_k").booster(2)
            contrib = np.abs(b.predict(X, num_iteration=b.best_iteration, pred_contrib=True)[:, :-1])
            timing = np.array([is_timing(c) for c in X.columns])
            first_gap = np.array([c == "pos_iat_2" for c in X.columns])
            tot = contrib.sum(1)
            gain = pd.Series(b.feature_importance("gain", iteration=b.best_iteration), index=b.feature_name())
            gain_timing = gain[[is_timing(c) for c in gain.index]].sum() / gain.sum()
            gain_first = gain.get("pos_iat_2", 0.0) / gain.sum()
            df = pd.DataFrame({"group": g[idx], "timing": contrib[:, timing].sum(1) / tot,
                               "pos_iat_2": contrib[:, first_gap].sum(1) / tot})
            for grp, r in df.groupby("group")[["timing", "pos_iat_2"]].mean().iterrows():
                rows.append({"experiment": exp, "seed": seed, "group": grp, "shap_share_timing": r["timing"],
                             "shap_share_pos_iat_2": r["pos_iat_2"], "gain_share_timing": gain_timing,
                             "gain_share_pos_iat_2": gain_first})
            print(f"[importance] {exp} s{seed} done", flush=True)
    df = pd.DataFrame(rows)
    write_results(df, f"{OUT}/k2_importance_by_seed.csv")
    agg = df.groupby(["experiment", "group"]).agg(["mean", "std"]).drop(columns="seed")
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    write_results(agg.reset_index(), f"{OUT}/k2_importance.csv")
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(agg[[c for c in agg.columns if c.endswith("_mean")]].round(3).to_string())


def _bin(x):
    """Bin index per flow; -1 = no value (one-packet flow / no handshake)."""
    return np.where(np.isfinite(x), np.searchsorted(BINS, np.nan_to_num(x), side="right"), -1)


def _match_weights(b, att, ben):
    """Weights making each class's bin distribution equal the other's: attacks reweighted to the benign
    bin mix (for detection) and benign to the attack mix (for FAR). Bins one class lacks get weight 0."""
    w_att, w_ben = np.zeros(len(b)), np.zeros(len(b))
    for v in np.unique(b[att | ben]):
        na, nb = (att & (b == v)).sum(), (ben & (b == v)).sum()
        if na and nb:
            w_att[att & (b == v)] = (nb / ben.sum()) / (na / att.sum())
            w_ben[ben & (b == v)] = (na / att.sum()) / (nb / ben.sum())
    return w_att, w_ben


def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)]) if c[-1] > 0 else np.nan


def _metrics(d, alert, stage, exit_k, t_dec, n_pk, w_att, w_ben, alpha, rng):
    att, ben = w_att > 0, w_ben > 0
    packets = np.where(stage == 1, exit_k, n_pk).astype(float)
    early = (stage == 1) & (exit_k <= 2)
    early3 = (stage == 1) & (exit_k <= 3)
    # episodes on attacks kept with probability w / max(w) (so the kept mix follows the weights)
    keep = att & (rng.random(len(alert)) < w_att / max(w_att.max(), 1e-12))
    ep = m5.episode_ttd({**d, "y": np.where(keep, 1, 0)}, alert, t_dec)
    return {"detection": np.average(alert[att], weights=w_att[att]),
            "far": np.average(alert[ben], weights=w_ben[ben]),
            "far_over_alpha": np.average(alert[ben], weights=w_ben[ben]) / alpha,
            "decided_k_le_2_attack": np.average(early[att], weights=w_att[att]),
            "decided_k_le_3_attack": np.average(early3[att], weights=w_att[att]),
            "packets_median_attack": _wmedian(packets[att], w_att[att]),
            "episode_detection": float(ep["ttd_s"].notna().mean()) if len(ep) else np.nan,
            "episode_ttd_median_s": float(ep["ttd_s"].median()) if len(ep) else np.nan,
            "attack_coverage": float(att.sum() / max((d["y"] == 1).sum(), 1)),
            "n_benign": int(ben.sum()),
            # effective sample sizes (sum w)^2 / sum w^2: small = a few flows carry the matched estimate
            "ess_attack": float(w_att.sum() ** 2 / (w_att ** 2).sum()) if att.any() else 0.0,
            "ess_benign": float(w_ben.sum() ** 2 / (w_ben ** 2).sum()) if ben.any() else 0.0}


N_BOOT = 2000


def _cluster_ci(df, d, alert, stage, exit_k, ben, alpha, seed):
    """95% bootstrap CIs resampling clusters, not flows: benign test flows by host pair (src > dst; only
    60-76 LAN -> LAN pairs exist) and attack flows by episode (one family, gaps <= 600 s). Calibration is
    held fixed, so the CI covers which host pairs / episodes the test period happened to contain."""
    att = d["y"] == 1
    pair = (df["src_ip"].astype(str) + ">" + df["dst_ip"].astype(str)).to_numpy()
    _, pid = np.unique(pair[ben], return_inverse=True)
    b_stats = np.stack([np.bincount(pid, minlength=pid.max() + 1),
                        np.bincount(pid, weights=alert[ben].astype(float), minlength=pid.max() + 1)], 1)
    eps = _episodes(d["first"], d["family"], d["y"], 600 * 10**6)
    early2, early3 = (stage == 1) & (exit_k <= 2), (stage == 1) & (exit_k <= 3)
    a_stats = np.array([[len(e), alert[e].sum(), early2[e].sum(), early3[e].sum()] for _, e in eps], float)
    rng = np.random.default_rng(seed * 1000 + 59)
    cb = rng.multinomial(len(b_stats), np.full(len(b_stats), 1 / len(b_stats)), size=N_BOOT) @ b_stats
    ca = rng.multinomial(len(a_stats), np.full(len(a_stats), 1 / len(a_stats)), size=N_BOOT) @ a_stats
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
    out = {"n_benign_host_pairs": len(b_stats), "n_attack_episodes": len(a_stats)}
    for name, x in (("far_over_alpha", cb[:, 1] / cb[:, 0] / alpha), ("detection", ca[:, 1] / ca[:, 0]),
                    ("decided_k_le_2_attack", ca[:, 2] / ca[:, 0]), ("decided_k_le_3_attack", ca[:, 3] / ca[:, 0])):
        out[f"{name}_ci_lo"], out[f"{name}_ci_hi"] = q(x)
    return out


def _lan_benign_only(split):
    """Benign flows restricted to LAN -> LAN in every split (attacks untouched)."""
    return {s: df[(df["y"].to_numpy() == 1) | (path(df) == "int->int")].reset_index(drop=True)
            for s, df in split.items()}


def _cem_keep(b, y, rng):
    """Coarsened exact matching on bins b (-1 = no value, dropped): in every bin both classes are thinned to
    the same benign : attack ratio rho (the pooled ratio over common bins), keeping as many flows as rho allows,
    so attacks and benign end up with identical bin distributions."""
    keep = np.zeros(len(b), bool)
    vals = [v for v in np.unique(b[b >= 0]) if ((b == v) & (y == 1)).any() and ((b == v) & (y == 0)).any()]
    if not vals:
        return keep
    na = np.array([((b == v) & (y == 1)).sum() for v in vals])
    nb = np.array([((b == v) & (y == 0)).sum() for v in vals])
    rho = nb.sum() / na.sum()
    for v, a, n in zip(vals, na, nb):
        ka = min(a, int(np.floor(n / rho)))
        kb = min(n, int(np.floor(ka * rho)))
        for cls, k in ((1, ka), (0, kb)):
            idx = np.flatnonzero((b == v) & (y == cls))
            keep[rng.choice(idx, k, replace=False)] = True
    return keep


def _rtt_matched(split, seed):
    """Calibration and test restricted to TCP-handshake flows, CEM-matched on SYN -> SYN-ACK RTT bins
    within each split (train / val untouched: the models are not refitted)."""
    out = dict(split)
    for i, s in enumerate(("calib", "test")):
        df = split[s]
        keep = _cem_keep(_bin(handshake_rtt(df)), df["y"].to_numpy(), np.random.default_rng(seed * 1000 + 31 + i))
        out[s] = df[keep].reset_index(drop=True)
    return out


def _eval_ctx(ctx, exp, seed, variant_set, rows):
    test, df = ctx["test"], ctx["split"]["test"]
    y = test["y"]
    n_pk = df["n_pkts"].to_numpy()
    p = path(df)
    att0, ben0 = (y == 1).astype(float), (y == 0).astype(float)
    if variant_set == "recalibrated":
        variants = {"benign LAN->LAN, recalibrated on LAN->LAN benign": (att0, ben0)}
    elif variant_set == "rtt_matched":
        variants = {"TCP handshakes, RTT-matched (CEM), recalibrated on matched benign": (att0, ben0)}
    else:
        rtt = handshake_rtt(df)
        hs = np.isfinite(rtt)
        variants = {"all flows": (att0, ben0),
                    "benign LAN->LAN only (as calibrated)": (att0, ben0 * (p == "int->int")),
                    "matched on packet-1->2 gap": _match_weights(_bin(gap12(df)), y == 1, y == 0),
                    "matched on SYN->SYN-ACK RTT (TCP handshakes)": _match_weights(_bin(rtt), hs & (y == 1),
                                                                                  hs & (y == 0)),
                    "benign LAN->LAN, matched on gap": _match_weights(_bin(gap12(df)), y == 1,
                                                                      (y == 0) & (p == "int->int"))}
    for alpha in ALPHAS:
        lam_by, _ = m5.lambdas(ctx, alpha)
        for method in METHODS:
            alert, stage, exit_k, t_dec = m5.decide(ctx, method, lam_by[method])
            for name, (wa, wb) in variants.items():
                rng = np.random.default_rng(seed * 1000 + 17)
                unit = set(np.unique(wa)) <= {0.0, 1.0} and set(np.unique(wb)) <= {0.0, 1.0}
                ci = _cluster_ci(df, test, alert, stage, exit_k, wb > 0, alpha, seed) if unit else {}
                rows.append({**ci, "experiment": exp, "resolution": VARIANTS.get(exp, ("?", "?"))[0],
                             "flow_table": VARIANTS.get(exp, ("?", "?"))[1], "timing_at_k_le_2": timing_treatment(exp),
                             "seed": seed, "alpha": alpha, "method": method, "variant": name,
                             **_metrics(test, alert, stage, exit_k, t_dec, n_pk, wa, wb, alpha, rng)})


def evaluate(exps, parts=("as_scored", "recalibrated", "rtt_matched")):
    """parts: as scored (original calibration), recalibrated on LAN -> LAN benign, recalibrated on the
    RTT-matched set. A run of only rtt_matched writes its own file (matched_eval_rtt_<exp>)."""
    orig = m5.load_all
    patch = {"as_scored": orig, "recalibrated": lambda c: _lan_benign_only(orig(c)),
             "rtt_matched": lambda c: _rtt_matched(orig(c), c["seed"])}
    for exp in exps:
        rows = []
        for seed in seeds(exp):
            cfg = cfg_for(exp, seed)
            for part in parts:
                m5.load_all = patch[part]
                _eval_ctx(m5.build_context(cfg, log=lambda *_: None), exp, seed, part, rows)
            m5.load_all = orig
            print(f"[eval] {exp} s{seed} done", flush=True)
        tag = "rtt_" if tuple(parts) == ("rtt_matched",) else ""
        write_results(pd.DataFrame(rows), f"{OUT}/by_seed/matched_eval_{tag}{exp}.csv")
    summarise_eval()


def counts(exp="cic2017_main", seed=42):
    """LAN -> LAN benign flows, host pairs and activity episodes (one host pair, gaps <= episode_gap_s) per
    split, attack flows / episodes, and the size of the RTT-matched (CEM) calibration and test sets."""
    cfg = cfg_for(exp, seed)
    split = load_all(cfg)
    gap_us = int(cfg["splits"]["episode_gap_s"] * 1e6)
    matched = _rtt_matched(split, seed)
    rows = []
    for s, df in split.items():
        y, p = df["y"].to_numpy(), path(df)
        hs = np.isfinite(handshake_rtt(df))
        lan = (y == 0) & (p == "int->int")
        pair = (df["src_ip"].astype(str) + ">" + df["dst_ip"].astype(str)).to_numpy()
        n_ep = sum(1 + int((np.diff(np.sort(df["first_ts_us"].to_numpy()[lan & (pair == q)])) > gap_us).sum())
                   for q in np.unique(pair[lan]))
        att_eps = _episodes(df["first_ts_us"].to_numpy(), df["family"].to_numpy(), y, gap_us)
        m = matched[s]
        rows.append({"experiment": exp, "split": s, "benign_flows": int((y == 0).sum()),
                     "benign_lan_lan_flows": int(lan.sum()), "benign_lan_lan_tcp_handshake": int((lan & hs).sum()),
                     "benign_lan_lan_host_pairs": int(len(np.unique(pair[lan]))), "benign_lan_lan_episodes": n_ep,
                     "attack_flows": int((y == 1).sum()), "attack_episodes": len(att_eps),
                     "benign_tcp_handshake": int(((y == 0) & hs).sum()), "attack_tcp_handshake": int(((y == 1) & hs).sum()),
                     "rtt_matched_benign": int((m["y"] == 0).sum()) if s in ("calib", "test") else np.nan,
                     "rtt_matched_attack": int((m["y"] == 1).sum()) if s in ("calib", "test") else np.nan})
    out = pd.DataFrame(rows)
    write_results(out, f"{OUT}/lan_counts.csv")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))


def _tables(prefix):
    """Base paths of the results tables starting with prefix (write_results may split one into .obj*.csv)."""
    return sorted({re.sub(r"(\.(obj1|obj2|shared))?\.csv$", ".csv", f) for f in glob.glob(prefix + "*.csv")})


def summarise_eval():
    """Mean +/- std over seeds from every per-experiment file (so batches can run separately)."""
    df = pd.concat([read_results(f) for f in _tables(f"{OUT}/by_seed/matched_eval_")])
    df = df.assign(**{c: df[c] if c in df else np.nan for c in ("decided_k_le_3_attack",)})
    keys = ["experiment", "resolution", "flow_table", "timing_at_k_le_2", "variant", "alpha", "method"]
    met = ["detection", "far", "far_over_alpha", "decided_k_le_2_attack", "decided_k_le_3_attack",
           "packets_median_attack",
           "episode_detection", "episode_ttd_median_s", "attack_coverage", "n_benign", "ess_attack", "ess_benign",
           "n_benign_host_pairs", "n_attack_episodes"] + [f"{m}_ci_{e}" for m in ("far_over_alpha", "detection",
           "decided_k_le_2_attack", "decided_k_le_3_attack") for e in ("lo", "hi")]
    df = df.assign(**{c: df[c] if c in df else np.nan for c in met})
    agg = df.groupby(keys)[met].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys)["seed"].nunique()
    write_results(agg.reset_index(), f"{OUT}/matched_eval.csv")
    pd.set_option("display.width", 250, "display.max_rows", 400)
    v = agg.reset_index()
    print(v[v["method"] == "crc_rolling"][keys[:6] + ["n_seeds", "detection_mean", "far_over_alpha_mean",
                                                      "decided_k_le_2_attack_mean", "packets_median_attack_mean",
                                                      "episode_ttd_median_s_mean", "ess_attack_mean",
                                                      "ess_benign_mean"]]
          .round(4).to_string(index=False))


def episodes(exps):
    rows = []
    for exp in exps:
        for seed in seeds(exp):
            ctx = m5.build_context(cfg_for(exp, seed), log=lambda *_: None)
            d = ctx["test"]
            eps = _episodes(d["first"], d["family"], d["y"], int(ctx["cfg"]["splits"]["episode_gap_s"] * 1e6))
            for alpha in ALPHAS:
                lam_by, _ = m5.lambdas(ctx, alpha)
                for method in METHODS:
                    alert, _, _, t_dec = m5.decide(ctx, method, lam_by[method])
                    for i, (n, ep) in enumerate(eps):
                        hit = ep[alert[ep]]
                        start = d["first"][ep].min()
                        rows.append({"experiment": exp, "resolution": VARIANTS.get(exp, ("?", "?"))[0],
                                     "flow_table": VARIANTS.get(exp, ("?", "?"))[1], "seed": seed,
                                     "alpha": alpha, "method": method, "family": d["family"][ep[0]],
                                     "episode": i, "start_us": int(start), "n_flows": int(n),
                                     "duration_s": (d["last"][ep].max() - start) / 1e6,
                                     "flow_detection": float(alert[ep].mean()), "detected": bool(len(hit)),
                                     "ttd_s": (t_dec[hit].min() - start) / 1e6 if len(hit) else np.nan})
            print(f"[episodes] {exp} s{seed} done", flush=True)
    df = pd.DataFrame(rows)
    write_results(df, f"{OUT}/episodes_by_seed.csv")
    keys = ["experiment", "resolution", "flow_table", "alpha", "method", "family"]
    per_seed = df.groupby(keys + ["seed"]).agg(
        n_episodes=("episode", "size"), detected=("detected", "sum"),
        missed_flows=("n_flows", lambda s: int(s[~df.loc[s.index, "detected"]].sum())),
        missed_max_flows=("n_flows", lambda s: int(s[~df.loc[s.index, "detected"]].max())
                          if (~df.loc[s.index, "detected"]).any() else 0),
        missed_max_duration_s=("duration_s", lambda s: float(s[~df.loc[s.index, "detected"]].max())
                               if (~df.loc[s.index, "detected"]).any() else 0.0),
        total_flows=("n_flows", "sum")).reset_index()
    per_seed["episode_detection"] = per_seed["detected"] / per_seed["n_episodes"]
    agg = per_seed.groupby(keys).agg(n_episodes=("n_episodes", "mean"), detected=("detected", "mean"),
                                     episode_detection=("episode_detection", "mean"),
                                     missed_flows=("missed_flows", "mean"), total_flows=("total_flows", "mean"),
                                     missed_max_flows=("missed_max_flows", "max"),
                                     missed_max_duration_s=("missed_max_duration_s", "max")).reset_index()
    write_results(agg, f"{OUT}/episodes.csv")
    pd.set_option("display.width", 250, "display.max_rows", 400)
    print(agg[agg["method"] == "crc_rolling"].round(3).to_string(index=False))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if cmd == "dist":
        dist(args or ["cic2017_main"])
    elif cmd == "importance":
        importance(args or BASE_MODELS)
    elif cmd == "eval":
        evaluate(args or EVAL_DEFAULT)
    elif cmd == "eval_rtt":
        evaluate(args or EVAL_DEFAULT, parts=("rtt_matched",))
    elif cmd == "counts":
        counts(*(args[:1] or ["cic2017_main"]))
    elif cmd == "eval_summary":
        summarise_eval()
    elif cmd == "episodes":
        episodes(args or BASE_MODELS)
