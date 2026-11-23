"""
Sensitivity of Stage 2 detection to the RST part of the duplicate rule (seed 42): default table (TCP RSTs
deduplicated within 10 us, cic2017_main) vs RSTs never deduplicated (cic2017_rst_nodedup), per family on the
test split. Writes results/dedup_audit/rst_sensitivity.csv.

  python scripts/rst_sensitivity.py [seed]
"""

import os
import sys

import pandas as pd

RUNS = {"rst_10us": "cic2017_main", "rst_never": "cic2017_rst_nodedup"}


def main(seed=42):
    parts = []
    for tag, exp in RUNS.items():
        d = pd.read_csv(f"results/{exp}/seed{seed}/stage2/per_family_all_test.csv").set_index("family")
        parts.append(d[["n_test", "lgbm", "autoencoder", "fused"]].add_suffix(f"_{tag}"))
    df = pd.concat(parts, axis=1)
    for m in ("lgbm", "autoencoder", "fused"):
        df[f"{m}_diff"] = df[f"{m}_rst_never"] - df[f"{m}_rst_10us"]
    df.insert(0, "seed", seed)
    df.to_csv("results/dedup_audit/rst_sensitivity.csv")
    pd.set_option("display.width", 220)
    print(df.round(4).to_string())


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
