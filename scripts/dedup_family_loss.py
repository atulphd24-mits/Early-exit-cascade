"""
Packets per family before / after duplicate-frame removal on CIC-IDS2017 (flow-table n_pkts, all splits).

  python scripts/dedup_family_loss.py [threshold_pct]

Compares the captured table (cic2017_g5), the 100 us rule for every frame (cic2017_g5_dd100) and the
current rule (100 us, TCP RSTs only within 10 us: cic2017_g5_dd100r10). Flags every family that loses more
than threshold_pct (default 0.5) of its packets under the current rule. Writes results/dedup_audit/family_loss.csv.
"""

import os
import sys

import pandas as pd

TABLES = {"captured": "data/processed/cic2017_g5", "dd100_all_frames": "data/processed/cic2017_g5_dd100",
          "dd100_rst10": "data/processed/cic2017_g5_dd100r10"}


def main(threshold=0.5):
    cols = {}
    for name, d in TABLES.items():
        path = os.path.join(d, "flows_labelled.parquet")
        if os.path.exists(path):
            cols[name] = pd.read_parquet(path, columns=["family", "n_pkts"]).groupby("family")["n_pkts"].sum()
    df = pd.DataFrame(cols).fillna(0).astype("int64")
    for name in df.columns[1:]:
        df[f"lost_{name}"] = df["captured"] - df[name]
        df[f"lost_pct_{name}"] = 100 * df[f"lost_{name}"] / df["captured"]
    df.index.name = "family"
    os.makedirs("results/dedup_audit", exist_ok=True)
    df.to_csv("results/dedup_audit/family_loss.csv")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string())
    last = df.columns[-1]
    over = df[(df[last] > threshold) & (df.index != "Benign")]
    print(f"\nfamilies losing > {threshold}% under {last.removeprefix('lost_pct_')}: "
          + (", ".join(f"{f} {v:.2f}%" for f, v in over[last].items()) if len(over) else "none"))
    return len(over)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)
