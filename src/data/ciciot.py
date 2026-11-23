"""
CIC-IoT-2023 (Neto et al. 2023): labels, attack-flow cap and the flow table (flows_labelled.parquet).

The dataset ships one PCAP folder per class (33 attacks + Benign_Final); every packet of an attack folder is
labelled with the folder name, background traffic of the ~100 other IoT devices included. Two labelling rules:

  rule (a)  every flow takes its folder's label (the dataset's and Guida et al.'s labelling,
            src/cic_iot2023/labeling.py in github.com/micheleguidaa/early-nids-artifact). Used ONLY for the
            per-file leakage check (scripts/ciciot_leakage.py).
  rule (b)  a flow of an attack folder is an attack flow iff one endpoint is an attacking device and the other a
            victim: for the web attacks the three Raspberry Pi web servers of the victims list, for every other
            class any unicast IoT device (the victims list names devices, not addresses). Attacker flows to the
            gateway or to multicast / broadcast addresses, and for the web attacks to non-victim devices, are
            background of the attacking device (NTP, DNS, mDNS, Chromecast / Hue discovery) and are EXCLUDED.
            Every other flow is benign background. Benign_Final is benign throughout. Used for every reported
            result.

Devices are matched by Ethernet address, not IP: the floods spoof IP sources, but the testbed is one switched
LAN (192.168.137.0/24 behind a Windows ICS gateway), so the source MAC is the sending device. Guida et al.'s
repository has no address matching for CIC-IoT-2023 (its tables/exclusion covers CIC-IDS2017/2018 only), so the
attacking devices are identified from the data (prepare writes the evidence, packets sent per Raspberry Pi
address and class, to results/<name>/sanity/ciciot_devices.csv):

  - Raspberry Pi OUIs (dc:a6:32, e4:5f:01) that are NOT on the victims list (README_Victims_List.pdf lists
    DC:A6:32:C9:E6:F4, DC:A6:32:C9:E4:C6, DC:A6:32:C9:E5:02 as the web-attack / HTTP-flood victims), and
  - send millions of packets in the DDoS folders and < 100 packets each in Benign_Final (dc:a6:32:dc:27:d5, the
    web attacker, also has ordinary traffic in Benign_Final; it is benign there by the folder rule).

Volume: DDoS / DoS / Mirai folders hold up to ~1M flows per 2 GB file (spoofed random ports). As in Guida et al.
(DEFAULT_FLOOD_CAP = 100,000 flows per class, random), each such class keeps at most `attack_cap_per_class`
ATTACK flows, drawn uniformly at random with a fixed seed (the table is built once, not per training seed).
Benign flows (Benign_Final and background in attack folders) are never subsampled, so the false-alarm side is
complete; the kept attack flows stay in time order.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

from src.data.fragments import fragment_mask

BENIGN_FOLDER = "Benign_Final"
GATEWAY_MAC = "3c:18:a0:41:c3:a0"          # 192.168.137.1, Windows ICS gateway of the testbed
VICTIM_PI_MACS = frozenset({"dc:a6:32:c9:e6:f4", "dc:a6:32:c9:e4:c6", "dc:a6:32:c9:e5:02"})
ATTACKER_MACS = frozenset({
    "dc:a6:32:c9:e4:90", "dc:a6:32:c9:e4:ab", "dc:a6:32:c9:e4:d5", "dc:a6:32:c9:e5:a4",
    "dc:a6:32:c9:e5:ef", "dc:a6:32:dc:27:d5", "e4:5f:01:55:90:c4",
})
# classes whose victims are only the three Raspberry Pi web servers (victims list, "Web-based")
WEB_CLASSES = frozenset({"Backdoor_Malware", "BrowserHijacking", "CommandInjection", "SqlInjection",
                         "Uploading_Attack", "XSS"})
# capped classes: Guida et al.'s DDoS / DoS / Mirai groups (CLASS_TO_GROUP)
CAPPED_PREFIXES = ("DDoS-", "DoS-", "Mirai-")
PI_OUIS = ("dc:a6:32", "e4:5f:01", "b8:27:eb", "d8:3a:dd", "28:cd:c1", "2c:cf:67")   # Raspberry Pi Ltd
META = ["first_ts_us", "src_mac", "dst_mac", "proto", "n_pkts", "ff_fwd_syn", "ff_bwd_syn",
        "ff_fwd_payload_bytes", "ff_bwd_payload_bytes"]


def _multicast(mac):
    """Group (multicast / broadcast) Ethernet address: low bit of the first octet."""
    return pd.Series(mac).str.slice(0, 2).apply(lambda h: int(h, 16) & 1 == 1).to_numpy()


def label_rule_b(folder, src_mac, dst_mac):
    """'attack' / 'benign' / 'excluded' per flow of one folder (see module docstring)."""
    src_mac, dst_mac = np.asarray(src_mac, dtype=object), np.asarray(dst_mac, dtype=object)
    out = np.full(len(src_mac), "benign", dtype=object)
    if folder == BENIGN_FOLDER:
        return out
    s_att, d_att = np.isin(src_mac, list(ATTACKER_MACS)), np.isin(dst_mac, list(ATTACKER_MACS))
    involved = s_att | d_att
    other = np.where(s_att, dst_mac, src_mac)
    if folder in WEB_CLASSES:
        victim = np.isin(other, list(VICTIM_PI_MACS))
    else:
        victim = ~_multicast(other) & (other != GATEWAY_MAC) & ~np.isin(other, list(ATTACKER_MACS))
    out[involved & victim] = "attack"
    out[involved & ~victim] = "excluded"
    return out


def flow_files(cfg):
    """[(folder, file stem, parquet path)] of the parsed captures, in capture-time order within each folder."""
    from src.config import data_dir
    paths = sorted(glob.glob(os.path.join(data_dir(cfg), "flows", "*__*.parquet")))
    out = []
    for p in paths:
        folder, stem = os.path.basename(p)[:-len(".parquet")].split("__", 1)
        out.append((folder, stem, p))
    return out


def _capped(folder):
    return folder.startswith(CAPPED_PREFIXES)


def build_table(cfg, log=print):
    """Two passes: (1) label every flow from a few columns and draw the attack-flow cap; (2) read the kept rows
    of every file. Returns (flows DataFrame, per-class label report, packets sent per Raspberry Pi and class)."""
    cc = cfg.get("ciciot", {})
    cap, seed = cc.get("attack_cap_per_class", 100_000), cc.get("cap_seed", 0)
    files = flow_files(cfg)
    meta, devices = [], []
    for i, (folder, stem, p) in enumerate(files):
        m = pd.read_parquet(p, columns=META)
        pi = m["src_mac"].str.startswith(PI_OUIS)
        devices.append(m[pi].groupby("src_mac")["n_pkts"].sum().rename(folder))
        meta.append(pd.DataFrame({"file_id": i, "row": np.arange(len(m)), "capture": folder, "pcap": stem,
                                  "label_b": label_rule_b(folder, m["src_mac"], m["dst_mac"]),
                                  "fragment": fragment_mask(m).to_numpy(), "n_pkts": m["n_pkts"].to_numpy()}))
    meta = pd.concat(meta, ignore_index=True)
    devices = pd.concat(devices, axis=1).T.groupby(level=0).sum().T.fillna(0).astype(np.int64)
    devices.insert(0, "role", ["victim" if m in VICTIM_PI_MACS else "attacker" if m in ATTACKER_MACS else "other"
                               for m in devices.index])
    keep = np.ones(len(meta), bool)
    rng = np.random.default_rng(seed)
    for folder in meta["capture"].unique():
        att = np.flatnonzero((meta["capture"] == folder).to_numpy() & (meta["label_b"] == "attack").to_numpy())
        if cap and _capped(folder) and len(att) > cap:
            drop = np.setdiff1d(att, rng.choice(att, cap, replace=False))
            keep[drop] = False
    meta["kept"] = keep

    g = meta.groupby("capture")
    report = pd.DataFrame({
        "pcap_files": g["pcap"].nunique(),
        "flows": g.size(),
        "attack_rule_b": g["label_b"].apply(lambda s: (s == "attack").sum()),
        "benign_background": g["label_b"].apply(lambda s: (s == "benign").sum()),
        "excluded": g["label_b"].apply(lambda s: (s == "excluded").sum()),
    })
    report["exclusion_rate"] = report["excluded"] / report["flows"]
    report["attack_share_rule_b"] = report["attack_rule_b"] / report["flows"]
    # rule (a) calls every flow of an attack folder an attack: the share rule (b) disagrees with
    report["rule_a_label_noise"] = np.where(report.index == BENIGN_FOLDER, 0.0,
                                            1 - report["attack_share_rule_b"])
    report["attack_kept_after_cap"] = meta[meta["kept"]].groupby("capture")["label_b"].apply(
        lambda s: (s == "attack").sum())
    report["teardown_fragments"] = g["fragment"].sum()            # diagnostic only, not dropped (floods)
    report["attack_packets_rule_b"] = meta[meta["label_b"] == "attack"].groupby("capture")["n_pkts"].sum()
    report = report.fillna(0)
    log(f"[ciciot] {len(meta):,} flows in {len(files)} files; kept {int(keep.sum()):,} after the attack cap "
        f"({cap:,} attack flows per DDoS/DoS/Mirai class)")

    parts = []
    for i, (folder, stem, p) in enumerate(files):
        mi = meta[(meta["file_id"] == i).to_numpy() & keep]
        d = pd.read_parquet(p).iloc[mi["row"].to_numpy()]
        d["capture"], d["pcap"] = folder, stem
        d["label_a"] = folder
        d["label_b"] = mi["label_b"].to_numpy()
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    attack = df["label_b"] == "attack"
    df["family"] = np.where(attack, df["capture"], "BENIGN")
    df["y"] = attack.astype(np.int8)
    df["ambiguous"] = (df["label_b"] == "excluded").to_numpy()   # dropped by the loaders (labels.ambiguous.drop)
    return df, report, devices


def prepare_ciciot(cfg, log=print):
    """Label (rule b, rule a kept as label_a), cap, split within each capture, write flows_labelled.parquet and
    results/<name>/sanity/ciciot_labels.csv (per-class exclusion rate)."""
    from src.config import data_dir
    from src.data.splits import make_splits
    from src.eval.objectives import write_results
    df, report, devices = build_table(cfg, log)
    df["split"] = make_splits(df, cfg)
    df = df.sort_values("first_ts_us", kind="stable").reset_index(drop=True)
    out_dir = os.path.join(cfg["paths"]["results"], cfg["name"], "sanity")
    os.makedirs(out_dir, exist_ok=True)
    write_results(report, os.path.join(out_dir, "ciciot_labels.csv"), index=True, index_label="class")
    write_results(devices, os.path.join(out_dir, "ciciot_devices.csv"), index=True, index_label="src_mac")
    split = df[~df["ambiguous"]].groupby(["capture", df["split"].fillna("dropped_embargo"), "y"]).size()
    split = split.unstack(["split", "y"], fill_value=0)
    write_results(split, os.path.join(out_dir, "ciciot_split_counts.csv"), index=True, index_label="class")
    df.to_parquet(os.path.join(data_dir(cfg), "flows_labelled.parquet"), compression="zstd")
    json.dump({"attacker_macs": sorted(ATTACKER_MACS), "victim_pi_macs": sorted(VICTIM_PI_MACS),
               "gateway_mac": GATEWAY_MAC, "attack_cap_per_class": cfg.get("ciciot", {}).get(
                   "attack_cap_per_class", 100_000)},
              open(os.path.join(out_dir, "ciciot_label_rule.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    log(report.to_string())
    log(split.to_string())
    return df
