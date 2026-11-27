"""
Single entry point for every experiment.

  python scripts/run_experiment.py --config configs/cic2017_main.yaml --stage prepare

Stages are added milestone by milestone (prepare -> stage1 -> stage2 -> cascade -> ...).
"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import data_dir, load_config, set_seed  # noqa: E402
from src.data.ambiguous import ambiguous_mask, ambiguous_report  # noqa: E402
from src.data.ciciot import parquet_name, prepare_ciciot, select_pcaps  # noqa: E402
from src.data.fragments import fragment_mask, fragment_report  # noqa: E402
from src.data.labels import binarize, join_labels, load_label_csvs  # noqa: E402
from src.data.pcap_flows import pcap_to_parquet  # noqa: E402
from src.data.sanity import sanity_report  # noqa: E402
from src.data.splits import make_splits  # noqa: E402
from src.eval.stage1_eval import run_stage1  # noqa: E402
from src.eval.stage2_eval import run_stage2  # noqa: E402
from src.eval.ties_eval import run_ties  # noqa: E402
from src.eval.cascade_eval import run_loao, run_offline  # noqa: E402
from src.eval.m5_eval import run_m5  # noqa: E402
from src.eval.m6_eval import run_m6  # noqa: E402
from src.eval.m7_eval import run_m7  # noqa: E402
from src.eval.timing_eval import run_timing  # noqa: E402
from src.eval.netflow_eval import run_netflow  # noqa: E402
from src.eval.external_baselines import run_external  # noqa: E402
from src.cascade.replay import run_replay  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402


def _parse_one(args):
    pcap, out, fc = args
    return pcap_to_parquet(pcap, out, fc["k_max"], fc["idle_timeout_s"], fc["active_timeout_s"],
                           fc["tcp_termination"], post_close_grace_s=fc.get("post_close_grace_s", 0),
                           dedup_window_us=fc.get("dedup_window_us", 0),
                           dedup_rst_window_us=fc.get("dedup_rst_window_us"), keep_mac=fc.get("keep_mac", False))


def parse_captures(cfg, force=False):
    """Parse every capture in pcap_dir into a cached flow Parquet; returns (jobs, reports).
    Hidden files are skipped, so partially copied captures (rsync temp files) are ignored."""
    p, fc = cfg["paths"], cfg["flows"]
    base = data_dir(cfg)
    flow_dir = os.path.join(base, "flows")
    os.makedirs(flow_dir, exist_ok=True)

    if cfg.get("dataset") == "ciciot2023":   # one folder per class; files chosen by src/data/ciciot.select_pcaps
        man = select_pcaps(cfg)
        pcaps = man.loc[man["selected"], "path"].tolist()
        name = lambda pc: parquet_name(pc)[:-len(".parquet")]
    elif p.get("pcap_recursive"):   # <pcap_dir>/<capture>/<file>.pcap
        pcaps = sorted(glob.glob(os.path.join(p["pcap_dir"], "*", "*.pcap*")))
        name = lambda pc: f"{os.path.basename(os.path.dirname(pc))}__{os.path.basename(pc).split('.pcap')[0]}"
    else:
        pcaps = sorted(glob.glob(os.path.join(p["pcap_dir"], "*.pcap*")))
        name = lambda pc: os.path.basename(pc).split(".pcap")[0]
    if not pcaps:
        raise FileNotFoundError(f"no pcaps in {p['pcap_dir']}")
    jobs = [(pc, os.path.join(flow_dir, name(pc) + ".parquet"), fc) for pc in pcaps]
    # re-parse when the capture is newer than its cached flows (e.g. a file that was still downloading)
    todo = [j for j in jobs if force or not os.path.exists(j[1]) or os.path.getmtime(j[0]) > os.path.getmtime(j[1])]
    reports_path = os.path.join(base, "parse_reports.json")
    reports = json.load(open(reports_path)) if os.path.exists(reports_path) and not force else []
    if todo:
        print(f"[parse] {len(todo)} capture(s) with {min(len(todo), fc['n_workers'])} workers", flush=True)
        # write to a temp name first so an interrupted parse never leaves a "cached" partial file
        tmp_jobs = [(pc, out + ".tmp", c) for pc, out, c in todo]
        with ProcessPoolExecutor(min(len(todo), fc["n_workers"])) as ex:
            for (pc, out, _), rep in zip(todo, ex.map(_parse_one, tmp_jobs)):
                os.replace(out + ".tmp", out)
                reports = [r for r in reports if r["pcap"] != pc] + [rep]
                json.dump(reports, open(reports_path, "w"), indent=2)
                print(f"[parse] done {rep}", flush=True)
    return jobs, reports


def prepare(cfg, force=False):
    p, fc = cfg["paths"], cfg["flows"]
    base = data_dir(cfg)
    jobs, reports = parse_captures(cfg, force)
    if cfg.get("dataset") == "ciciot2023":     # folder labels + device matching, no label CSVs
        prepare_ciciot(cfg)
        return
    flows = pd.concat([pd.read_parquet(out) for _, out, _ in jobs], ignore_index=True)
    labels = load_label_csvs(p["labels"])
    lc = cfg["labels"]
    flows, join_report = join_labels(flows, labels, lc["tolerance_s"],
                                     inherit_by_key=lc.get("inherit_by_key", True))
    print(f"[prepare] label match rate {join_report['match_rate']:.4f} "
          f"(clock offset {join_report['offset_hours']} h)")
    df = binarize(flows, lc["benign_label"], lc["attempted"])
    cfg["splits"].setdefault("tz_offset_h", join_report["offset_hours"])
    df["split"] = make_splits(df, cfg)
    df = df.sort_values("first_ts_us", kind="stable").reset_index(drop=True)

    # residual teardown fragments: diagnostic of the post-close grace period, then excluded
    out_dir = os.path.join(p["results"], cfg["name"], "sanity")
    os.makedirs(out_dir, exist_ok=True)
    fr = cfg.get("fragments", {})
    mask = fragment_mask(df, fr.get("max_pkts", 3))
    frag = fragment_report(df, mask)
    write_results(frag, os.path.join(out_dir, "fragments_by_family_split.csv"), index=True, index_label="family")
    print(f"[prepare] residual teardown fragments: {int(mask.sum()):,} of {len(df):,} flows "
          f"(grace {fc.get('post_close_grace_s', 0)} s)")
    if fr.get("drop", True):
        df = df[~mask].reset_index(drop=True)
        print(f"[prepare] excluded {int(mask.sum()):,} fragments")
    # ambiguous labels: flagged here, dropped by the loaders if labels.ambiguous.drop
    amb_cfg = lc.get("ambiguous", {})
    df["ambiguous"] = ambiguous_mask(df, amb_cfg.get("attacker_ips", []), cfg["splits"].get("episode_gap_s", 600))
    amb = ambiguous_report(df, df["ambiguous"])
    write_results(amb, os.path.join(out_dir, "ambiguous_by_split.csv"), index=True)
    print(f"[prepare] ambiguous benign flows touching {amb_cfg.get('attacker_ips')} inside attack windows: "
          f"{int(df['ambiguous'].sum()):,}\n{amb.to_string()}")
    df.to_parquet(os.path.join(base, "flows_labelled.parquet"), compression="zstd")
    print(sanity_report(df, fc["k_max"], out_dir, join_report, reports,
                        fragments=(frag, int(mask.sum()), fr.get("drop", True))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=["parse", "prepare", "stage1", "stage2", "ties", "offline", "loao", "m5", "replay", "m6", "m7", "timing", "netflow", "external"])
    ap.add_argument("--force", action="store_true", help="redo cached work (parsing, trained models)")
    ap.add_argument("--seed", type=int, help="override the seed; results go to results/<name>/seed<N>/")
    ap.add_argument("--family", action="append", help="loao: only these held-out families")
    ap.add_argument("--max-flows", type=int, help="replay: only the first N test flows (smoke runs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if os.environ.get("EEC_THREADS"):  # cap training threads when sharing the machine
        n = int(os.environ["EEC_THREADS"])
        cfg["stage1"]["params"]["n_jobs"] = cfg["stage2"]["params"]["n_jobs"] = n
        cfg["stage2"]["autoencoder"]["threads"] = n
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}/seed{args.seed}"
    set_seed(cfg["seed"])
    if args.stage == "parse":
        parse_captures(cfg, args.force)
    elif args.stage == "prepare":
        prepare(cfg, args.force)
    elif args.stage == "stage1":
        run_stage1(cfg, args.force)
    elif args.stage == "stage2":
        run_stage2(cfg, args.force)
    elif args.stage == "ties":
        run_ties(cfg)
    elif args.stage == "offline":
        run_offline(cfg)
    elif args.stage == "loao":
        run_loao(cfg, args.family)
    elif args.stage == "m5":
        run_m5(cfg)
    elif args.stage == "m6":
        run_m6(cfg)
    elif args.stage == "m7":
        run_m7(cfg)
    elif args.stage == "timing":
        run_timing(cfg)
    elif args.stage == "external":
        run_external(cfg)
    elif args.stage == "netflow":
        run_netflow(cfg)
    elif args.stage == "replay":
        run_replay(cfg, max_flows=args.max_flows)


if __name__ == "__main__":
    main()
