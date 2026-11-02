"""
Mean +/- std over seeds for the offline cascade (and Stage 1 / Stage 2 headline numbers).

  python scripts/aggregate_seeds.py cic2017_main cic2017_keepamb cic2017_dport
Reads results/<exp>/seed*/{cascade_offline,stage1,stage2}; writes results/seed_summary/*.csv.
"""

import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402


def collect(exp):
    rows, fams, byk = [], [], []
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*"))):
        seed = int(d.rsplit("seed", 1)[1])
        co = os.path.join(d, "cascade_offline")
        if not os.path.exists(os.path.join(co, "summary.json")):
            continue
        s = json.load(open(os.path.join(co, "summary.json")))
        e = read_results(os.path.join(d, "stage1", "exits_per_k.csv"))
        m2 = read_results(os.path.join(d, "stage2", "metrics.csv"))
        f2 = m2[(m2["subset"] == "all_test") & (m2["score"] == "fused")].iloc[0]
        s.update({"stage1_exit_far_over_alpha_mean": (e["static_far"] / e["alpha_k"]).mean(),
                  "stage1_lat_mean_us": e["lat_mean_us"].mean(), "stage1_lat_p99_us": e["lat_p99_us"].mean(),
                  "stage2_far_over_alpha": f2["far"] / f2["alpha"], "stage2_lat_mean_us": f2["lat_total_mean_us"],
                  "stage2_lat_p99_us": f2["lat_total_p99_us"]})
        rows.append({"experiment": exp, "seed": seed, **s})
        pf = read_results(os.path.join(co, "per_family.csv"), index_col="family")
        fams.append(pf.assign(experiment=exp, seed=seed).reset_index())
        bk = read_results(os.path.join(co, "per_family_by_k.csv"), index_col="family")
        byk.append(bk.assign(experiment=exp, seed=seed).reset_index())
    return pd.DataFrame(rows), pd.concat(fams) if fams else None, pd.concat(byk) if byk else None


def mean_std(df, keys, cols):
    g = df.groupby(keys)[cols]
    m, s = g.mean(), g.std()
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{a:.4g} ± {b:.2g}" for a, b in zip(m[c], s[c])]
    out["n_seeds"] = g.size()
    return out


def main(exps):
    out = os.path.join("results", "seed_summary")
    os.makedirs(out, exist_ok=True)
    parts = [collect(e) for e in exps]
    runs = pd.concat([p[0] for p in parts], ignore_index=True)
    write_results(runs, os.path.join(out, "runs.csv"))
    cols = [c for c in runs.columns if c not in ("experiment", "seed")]
    summary = mean_std(runs, ["experiment"], cols)
    write_results(summary.T, os.path.join(out, "summary.csv"), index=True, index_label="metric")
    fam = pd.concat([p[1] for p in parts if p[1] is not None])
    fam_ms = mean_std(fam, ["experiment", "family"], ["detection", "escalated", "stage2_alone"])
    write_results(fam_ms, os.path.join(out, "per_family.csv"), index=True)
    byk = pd.concat([p[2] for p in parts if p[2] is not None])
    kcols = [c for c in byk.columns if c not in ("family", "experiment", "seed")]
    write_results(byk.groupby(["experiment", "family"])[kcols].mean(), os.path.join(out, "per_family_by_k_mean.csv"), index=True)
    write_results(byk.groupby(["experiment", "family"])[kcols].std(), os.path.join(out, "per_family_by_k_std.csv"), index=True)
    pd.set_option("display.width", 250)
    print(summary.T.to_string())
    print(fam_ms["detection"].unstack(0).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["cic2017_main", "cic2017_keepamb", "cic2017_dport"])
