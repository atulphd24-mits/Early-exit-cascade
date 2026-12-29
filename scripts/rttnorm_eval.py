"""
Timing ablation on CIC-IDS2017 with the Paper 4 settings (Stage 2 = LightGBM only, static CRC): no timing at k <= 2
(main) vs timing from k = 3 in units of each flow's own RTT. Saved models, no training; uses the evaluation functions of
scripts/rtt_check.py. The model with raw timing at every k is taken from the saved results/rtt_check/matched_eval.csv.

  python scripts/rttnorm_eval.py      -> results/rttnorm_eval/by_seed.csv, results/paper4/tables/T12_rttnorm_ablation.csv

"matched on SYN->SYN-ACK RTT": attack and benign flows reweighted to the same handshake RTT mix, thresholds NOT recalibrated.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, REPO)
import pandas as pd  # noqa: E402

import scripts.rtt_check as R  # noqa: E402
import src.eval.m5_eval as m5  # noqa: E402
from src.eval.objectives import read_results  # noqa: E402

OUT, TABLE = "results/rttnorm_eval", "results/paper4/tables/T12_rttnorm_ablation.csv"
EXPS, SEEDS = ("cic2017_dedup_notiming_k2", "cic2017_dedup_rttnorm"), (42, 1, 2, 3, 4)
MET = ["detection", "detection_ci_lo", "detection_ci_hi", "far_over_alpha", "episode_detection", "decided_k_le_3_attack"]
KEEP = ("all flows", "matched on SYN->SYN-ACK RTT (TCP handshakes)",
        "TCP handshakes, RTT-matched (CEM), recalibrated on matched benign")


def evaluate():
    orig, rows = m5.load_all, []
    parts = (("as_scored", orig), ("rtt_matched", lambda c: R._rtt_matched(orig(c), c["seed"])))
    for exp in EXPS:
        for seed in SEEDS:
            cfg = R.cfg_for(exp, seed)
            assert cfg["stage2"]["score"] == "lgbm"
            for part, load in parts:
                m5.load_all = load
                R._eval_ctx(m5.build_context(cfg, log=lambda *_: None), exp, seed, part, rows)
            m5.load_all = orig
            print(exp, seed, "done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/by_seed.csv", index=False)


def table():
    d = pd.read_csv(f"{OUT}/by_seed.csv")
    keys = ["experiment", "variant", "alpha"]
    d = d[(d["method"] == "crc") & d["variant"].isin(KEEP)]
    g = d.groupby(keys)[MET].mean().join(d.groupby(keys)["seed"].nunique().rename("n_seeds")).reset_index()
    raw = read_results("results/rtt_check/matched_eval.csv")
    raw = raw[(raw["experiment"] == "cic2017_main") & (raw["method"] == "crc") & raw["variant"].isin(KEEP)]
    raw = raw.rename(columns={f"{m}_mean": m for m in MET})[keys + MET + ["n_seeds"]]
    g = pd.concat([g, raw], ignore_index=True)
    g.insert(1, "timing", g["experiment"].map({"cic2017_main": "raw timing at every k", EXPS[0]: "none at k<=2 (main)",
                                              EXPS[1]: "none at k<=2; RTT units from k=3"}))
    g.sort_values(["variant", "alpha", "experiment"]).to_csv(TABLE, index=False, float_format="%.6g")
    print(g.round(4).to_string())


if __name__ == "__main__":
    if "--table-only" not in sys.argv:
        evaluate()
    table()
