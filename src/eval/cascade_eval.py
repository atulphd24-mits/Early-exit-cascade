"""
Offline cascade runs (see src/cascade/offline_eval.py for the decision rule).

run_offline : evaluate the trained Stage 1 (per_k) + Stage 2 of this experiment / seed.
run_loao    : leave-one-attack-out. For each attack family F, F is removed from train, val AND
              calibration (a true zero-day: no model or threshold has seen it), both stages are
              retrained, and the cascade is evaluated on the full test split. Reported per F:
              detection of the held-out family (cascade, by packet k, Stage 2 alone), the
              end-to-end FAR, and detection of the families that were seen.
"""

import json
import os
import time

import numpy as np
import pandas as pd

from src.cascade.offline_eval import evaluate_cascade
from src.eval.stage2_eval import load_all
from src.models.stage1_lgbm import PrefixData, Stage1
from src.models.stage2_hybrid import Stage2, stage2_features
from src.eval.objectives import write_results


def _write(out, res):
    os.makedirs(out, exist_ok=True)
    json.dump({k: float(v) for k, v in res["summary"].items()}, open(os.path.join(out, "summary.json"), "w"), indent=2)
    write_results(res["per_family"], os.path.join(out, "per_family.csv"), index=True, index_label="family")
    write_results(res["by_k"], os.path.join(out, "per_family_by_k.csv"), index=True, index_label="family")


def run_offline(cfg, log=print):
    res_dir = os.path.join(cfg["paths"]["results"], cfg["name"])
    split = load_all(cfg)
    s1 = Stage1.load(os.path.join(res_dir, "stage1", "models", "per_k"))
    s2 = Stage2.load(os.path.join(res_dir, "stage2", "model"), score=cfg["stage2"].get("score", "fused"))
    res = evaluate_cascade(s1, s2, split, cfg)
    _write(os.path.join(res_dir, "cascade_offline"), res)
    pd.set_option("display.width", 220)
    log(json.dumps({k: round(float(v), 6) for k, v in res["summary"].items()}, indent=1))
    log(res["per_family"].round(4).to_string())
    log(res["by_k"][[1, 2, 3, 5, 10, 20]].round(3).to_string())
    return res


def _train(cfg, split, log):
    fc, k_max = cfg["features"], cfg["flows"]["k_max"]
    fset = fc.get("set", "all")
    s1c, s2c = cfg["stage1"], cfg["stage2"]
    pdat = {s: PrefixData(split[s], k_max, fc["use_dst_port"], fc.get("drop", []), fset) for s in ("train", "val")}
    s1 = Stage1("per_k", k_max, s1c["params"], s1c["per_k"]["train_cap"], s1c["per_k"]["val_cap"],
                s1c["min_per_family"], s1c["early_stopping"], cfg["seed"]).fit(pdat["train"], pdat["val"], lambda *_: None)
    X = {s: stage2_features(split[s], fset) for s in ("train", "val")}
    s2 = Stage2(s2c["params"], s2c["autoencoder"], s2c["fusion"], s2c.get("weight", 0.7), s2c["early_stopping"],
                cfg["seed"]).fit(X["train"], split["train"]["y"].to_numpy(), X["val"], split["val"]["y"].to_numpy(),
                                 s2c["ae_train_cap"], lambda *_: None)
    return s1, s2


def stage2_components_on_held_out(cfg, s2, held, fam):
    """Does the autoencoder help on unseen attacks? For the held-out family: detection at the same
    conformal false-alarm budget (benign calibration flows, randomised ties) and threshold-free ROC AUC
    against test benign flows, for the Stage 2 hybrid (fused), LightGBM alone and autoencoder alone."""
    from sklearn.metrics import roc_auc_score

    from src.conformal.split import ALERT, ClassConditionalConformal
    fset = cfg["features"].get("set", "all")
    comp = {s: s2.components(stage2_features(held[s], fset)) for s in ("calib", "test")}
    scores = {s: {"lgbm_only": comp[s][0], "ae_only": comp[s][1], "hybrid": s2.fuse(*comp[s])} for s in comp}
    yc, yt = held["calib"]["y"].to_numpy(), held["test"]["y"].to_numpy()
    ft = held["test"]["family"].to_numpy()
    tgt, ben = ft == fam, yt == 0
    rows = []
    for alpha in cfg.get("loao", {}).get("alphas", [0.001, 0.01]):
        for name in ("hybrid", "lgbm_only", "ae_only"):
            sc, st = scores["calib"][name], scores["test"][name]
            alert = ClassConditionalConformal("random", cfg["seed"] * 1000 + 800).fit(sc, yc, alpha, 0.0).decide(st) == ALERT
            rows.append({"score": name, "alpha": alpha, "n_held_out": int(tgt.sum()),
                         "detection_held_out": float(alert[tgt].mean()), "far": float(alert[ben].mean()),
                         "roc_auc_held_out_vs_benign": float(roc_auc_score(np.r_[np.ones(tgt.sum()), np.zeros(ben.sum())],
                                                                         np.r_[st[tgt], st[ben]]))})
    return rows


def run_loao(cfg, families=None, log=print):
    out = os.path.join(cfg["paths"]["results"], cfg["name"], "loao")
    os.makedirs(out, exist_ok=True)
    split = load_all(cfg)
    fams = families or sorted(f for f in split["test"].loc[split["test"]["y"] == 1, "family"].unique())
    rows, all_comp = [], []
    for fam in fams:
        t0 = time.time()
        held = {s: (split[s][split[s]["family"] != fam].reset_index(drop=True) if s != "test" else split[s])
                for s in split}
        s1, s2 = _train(cfg, held, log)
        s1.save(os.path.join(out, fam, "models", "stage1"))
        s2.save(os.path.join(out, fam, "models", "stage2"))
        res = evaluate_cascade(s1, s2, held, cfg)
        _write(os.path.join(out, fam), res)
        comp_rows = stage2_components_on_held_out(cfg, s2, held, fam)
        write_results(pd.DataFrame(comp_rows), os.path.join(out, fam, "stage2_components.csv"))
        all_comp += [{"held_out": fam, **r} for r in comp_rows]
        write_results(pd.DataFrame(all_comp), os.path.join(out, "stage2_components.csv"))
        pf, bk = res["per_family"], res["by_k"]
        seen = pf.drop(index=[fam, *[i for i in pf.index if i.lower() == "benign"]], errors="ignore")
        row = {"held_out": fam, "n_test_held_out": int(pf.at[fam, "n"]),
               "detection_held_out": pf.at[fam, "detection"], "stage2_alone_held_out": pf.at[fam, "stage2_alone"],
               "escalated_held_out": pf.at[fam, "escalated"],
               **{f"stage1_by_k{k}": bk.at[fam, k] for k in (1, 2, 5, 20)},
               "cascade_far": res["summary"]["cascade_far"],
               "cascade_far_over_alpha": res["summary"]["cascade_far_over_alpha"],
               "detection_seen_families": float(np.average(seen["detection"], weights=seen["n"])),
               "minutes": (time.time() - t0) / 60}
        rows.append(row)
        log(f"[loao] {fam}: held-out detection {row['detection_held_out']:.3f} "
            f"(n={row['n_test_held_out']}), FAR/alpha {row['cascade_far_over_alpha']:.3f}, "
            f"{row['minutes']:.1f} min", )
        write_results(pd.DataFrame(rows), os.path.join(out, "summary.csv"))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    log(df.round(4).to_string(index=False))
    return df
