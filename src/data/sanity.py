"""Data sanity report: class counts per split, flows reaching each k, label-join quality."""

import json
import os

import pandas as pd
from src.eval.objectives import write_results


def sanity_report(df, k_max, out_dir, join_report=None, parse_reports=None, fragments=None):
    os.makedirs(out_dir, exist_ok=True)
    d = df.assign(split=df["split"].fillna("dropped_embargo"))

    by_family = pd.crosstab(d["family"], d["split"], margins=True)
    by_class = pd.crosstab(d["y"].map({0: "benign", 1: "attack"}), d["split"], margins=True)
    reach = pd.DataFrame({k: (d["n_pkts"] >= k).groupby(d["split"]).sum() for k in range(1, k_max + 1)}).T
    reach.index.name = "k"
    attack_ratio = d.groupby("split")["y"].mean().rename("attack_fraction")
    span = d.groupby("split")["first_ts_us"].agg(["min", "max"]).apply(
        lambda c: pd.to_datetime(c, unit="us")).rename(columns={"min": "first_flow", "max": "last_flow"})

    write_results(by_family, os.path.join(out_dir, "counts_by_family.csv"), index=True)
    write_results(by_class, os.path.join(out_dir, "counts_by_class.csv"), index=True)
    write_results(reach, os.path.join(out_dir, "flows_reaching_k.csv"), index=True)
    missing = sorted({f for f in d.loc[d["y"] == 1, "family"].unique()
                      for s in ("train", "val", "calib", "test")
                      if s not in by_family.columns or by_family.at[f, s] == 0})

    lines = ["# Data sanity report", ""]
    if parse_reports:
        lines += ["## PCAP parsing", "", pd.DataFrame(parse_reports).to_markdown(index=False), ""]
    if join_report:
        lines += ["## Label join", "", f"- clock offset: {join_report['offset_hours']} h",
                  f"- direct match rate: {join_report['direct_match_rate']:.4f} of {join_report['n_flows']:,} flows",
                  f"- labelled by 5-tuple inheritance: {join_report['n_inherited_by_key']:,}",
                  f"- outside the label source's time coverage (dropped): "
                  f"{join_report['n_outside_label_coverage']:,} {join_report['outside_coverage_by_day']}",
                  f"- final labelled rate: {join_report['match_rate']:.4f} (rest dropped)",
                  f"- tolerance: {join_report['tolerance_s']} s", ""]
    if fragments is not None:
        table, n, dropped = fragments
        lines += ["## Residual teardown fragments (TCP, no SYN, no payload, <= 3 packets)", "",
                  f"{n:,} flows; {'excluded from everything below' if dropped else 'kept'}.", "",
                  table.to_markdown(), ""]
    lines += ["## Classes per split", "", by_class.to_markdown(), "",
              attack_ratio.to_frame().to_markdown(), "", "## Time span per split", "",
              span.to_markdown(), "", "## Families per split", "", by_family.to_markdown(), ""]
    if missing:
        lines += [f"**WARNING** attack families missing from a split: {missing}", ""]
    lines += ["## Flows with at least k packets", "", reach.to_markdown(), ""]
    with open(os.path.join(out_dir, "sanity.md"), "w") as f:
        f.write("\n".join(lines))
    if join_report:
        with open(os.path.join(out_dir, "label_join.json"), "w") as f:
            json.dump(join_report, f, indent=2, default=str)
    return "\n".join(lines)
