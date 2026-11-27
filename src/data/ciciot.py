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

Files (decision 2026-11-26): every Benign_Final file; for each DDoS / DoS / Mirai class the first two files in
recording order (a badly truncated file is replaced by the next intact one), i.e. the first ~4 GB of that
recording, as in Guida et al.'s early-stop parsing; every file of the other classes; MITM-ArpSpoofing excluded
(ARP, no IP flows). The manifest is results/<name>/sanity/ciciot_manifest.csv.

Attack cap (Guida et al.'s DEFAULT_FLOOD_CAP = 100,000): on the TRAIN split only, each DDoS / DoS / Mirai class
keeps at most `attack_cap_per_class` attack flows (val: the same share of its size), drawn uniformly with a fixed
seed. Calibration and test keep the capture's natural attack : benign ratio unless `test_calib_attack_cap` is
set: then at most that many attack flows per such class and split, drawn uniformly (so uniformly across time);
the keep fraction per class is reported (`<split>_attack_keep_frac`). Benign flows are never subsampled.
"""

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
    return pd.Series(mac, dtype=object).str[1].isin(list("13579bdf")).to_numpy()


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


LAN_PREFIX = "192.168.137."
GATEWAY_IP = "192.168.137.1"
BAD_TRUNCATION_BYTES = 65_536      # a file whose record chain breaks earlier than this before EOF is "badly truncated"


def _first_ts(path):
    """Timestamp of the first packet (pcap record header), for ordering the tcpdump files of a folder."""
    import struct
    with open(path, "rb") as f:
        h = f.read(40)
    if len(h) < 40:
        return np.nan
    fmt = "<II" if h[:4] in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">II"
    sec, frac = struct.unpack(fmt, h[24:32])
    return sec + frac * (1e-9 if h[:4] in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d") else 1e-6)


def select_pcaps(cfg):
    """Manifest of the PCAPs to parse: every folder except ciciot.exclude_classes; Benign_Final and uncapped
    classes: all files; capped classes (DDoS / DoS / Mirai): the first `files_per_capped_class` files in recording
    order (first-packet time), skipping badly truncated files (ciciot.integrity_file, from scripts/pcap_integrity.py)
    in favour of the next intact one. Returns a DataFrame with one row per file and `selected` / `reason`."""
    cc, root = cfg.get("ciciot", {}), cfg["paths"]["pcap_dir"]
    exclude = set(cc.get("exclude_classes", []))
    n_capped = cc.get("files_per_capped_class", 2)
    integ = {}
    if cc.get("integrity_file") and os.path.exists(cc["integrity_file"]):
        for r in json.load(open(cc["integrity_file"])):
            integ[os.path.relpath(r["path"], root)] = r
    rows = []
    for folder in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        files = [os.path.join(root, folder, f) for f in os.listdir(os.path.join(root, folder))
                 if f.endswith(".pcap") and not f.startswith(".")]
        files.sort(key=_first_ts)
        taken = 0
        for order, path in enumerate(files):
            r = integ.get(os.path.relpath(path, root), {})
            status, missing = r.get("status", "unchecked"), r.get("bytes_after_chain", 0)
            bad = status != "ok" and status != "unchecked" and missing > BAD_TRUNCATION_BYTES
            if folder in exclude:
                sel, why = False, "class excluded"
            elif bad:
                sel, why = False, f"badly truncated ({status}, {missing:,} bytes unreadable)"
            elif _capped(folder) and taken >= n_capped:
                sel, why = False, f"capped class: first {n_capped} intact files only"
            else:
                sel, why = True, "parsed"
                taken += 1
            rows.append({"class": folder, "file": os.path.basename(path), "order": order,
                         "first_packet_utc": pd.to_datetime(_first_ts(path), unit="s"),
                         "size_bytes": os.path.getsize(path), "integrity": status,
                         "packets_checked": r.get("packets", np.nan), "selected": sel, "reason": why,
                         "path": path})
    return pd.DataFrame(rows)


def parquet_name(path):
    return f"{os.path.basename(os.path.dirname(path))}__{os.path.basename(path).split('.pcap')[0]}.parquet"


def flow_files(cfg):
    """[(folder, file stem, parquet path)] of the selected captures, in recording order within each folder."""
    from src.config import data_dir
    man = select_pcaps(cfg)
    man = man[man["selected"]]
    return [(r["class"], r["file"].split(".pcap")[0], os.path.join(data_dir(cfg), "flows", parquet_name(r["path"])))
            for _, r in man.iterrows()]


def _capped(folder):
    return folder.startswith(CAPPED_PREFIXES)


LABEL_CODES = {"benign": 0, "attack": 1, "excluded": 2}


def _file_stats(folder, m, lab):
    """Per-file counts for the label checks (rule b match, attacker MACs in benign files, gateway rewriting)."""
    s_att, d_att = m["src_mac"].isin(ATTACKER_MACS).to_numpy(), m["dst_mac"].isin(ATTACKER_MACS).to_numpy()
    src_lan = m["src_ip"].str.startswith(LAN_PREFIX).to_numpy() & (m["src_ip"] != GATEWAY_IP).to_numpy()
    dst_lan = m["dst_ip"].str.startswith(LAN_PREFIX).to_numpy() & (m["dst_ip"] != GATEWAY_IP).to_numpy()
    gw_s, gw_d = (m["src_mac"] == GATEWAY_MAC).to_numpy(), (m["dst_mac"] == GATEWAY_MAC).to_numpy()
    # LAN addresses the attacking devices used (unspoofed, 192.168.137.x) and whether they also appear behind
    # another MAC (would mean the gateway or a switch rewrote the Ethernet source)
    att_ips = set(m.loc[s_att & src_lan, "src_ip"].unique())
    ip_other_mac = m["src_ip"].isin(att_ips).to_numpy() & ~s_att
    return {"class": folder, "flows": len(m), "attack_rule_b": int((lab == 1).sum()),
            "excluded": int((lab == 2).sum()), "benign_background": int((lab == 0).sum()),
            "attacker_mac_involved": int((s_att | d_att).sum()),
            "lan_ip_behind_gateway_mac": int((gw_s & src_lan).sum() + (gw_d & dst_lan).sum()),
            "attacker_lan_ip_behind_other_mac": int(ip_other_mac.sum()),
            "fragments": 0}


def _read_rows(path, rows):
    """Rows `rows` (sorted positions) of a parquet file, read one row group at a time so a 26M-flow file is
    never fully in memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    f, out, start = pq.ParquetFile(path), [], 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(rows, [start, start + n])
        if hi > lo:
            out.append(f.read_row_group(g).take(pa.array(rows[lo:hi] - start)))
        start += n
    return (pa.concat_tables(out) if out else f.schema_arrow.empty_table()).to_pandas()


def build_table(cfg, log=print):
    """Pass 1 (few columns): rule (b) labels, label checks, split within each capture, train-only attack cap.
    Pass 2: read the kept rows of every file. Returns (flows, per-class report, Raspberry Pi packet table)."""
    from src.data.splits import within_capture_blocks
    cc, sc = cfg.get("ciciot", {}), cfg["splits"]
    cap, seed = cc.get("attack_cap_per_class", 100_000), cc.get("cap_seed", 0)
    files = flow_files(cfg)
    meta, devices, stats = [], [], []
    for i, (folder, stem, p) in enumerate(files):
        m = pd.read_parquet(p, columns=META + ["src_ip", "dst_ip"])
        lab = pd.Series(label_rule_b(folder, m["src_mac"], m["dst_mac"])).map(LABEL_CODES).to_numpy(np.int8)
        st = _file_stats(folder, m, lab)
        frag = fragment_mask(m).to_numpy()
        st["fragments"] = int(frag.sum())
        stats.append(st)
        pi = m["src_mac"].str.startswith(PI_OUIS)
        devices.append(m[pi].groupby("src_mac")["n_pkts"].sum().rename(folder))
        meta.append(pd.DataFrame({"file_id": np.int32(i), "row": np.arange(len(m), dtype=np.int32),
                                  "ts": m["first_ts_us"].to_numpy(), "label": lab,
                                  "n_pkts": m["n_pkts"].to_numpy(np.int32)}))
        del m
    capture = np.concatenate([np.full(len(x), files[i][0], dtype=object) for i, x in enumerate(meta)])
    meta = pd.concat(meta, ignore_index=True)
    meta["capture"] = pd.Categorical(capture)
    del capture
    meta["split"] = within_capture_blocks(meta["ts"].to_numpy(), meta["capture"].astype(str).to_numpy(),
                                          sc["fractions"], sc.get("embargo_s", 60))
    devices = pd.concat(devices, axis=1).T.groupby(level=0).sum().T.fillna(0).astype(np.int64)
    devices.insert(0, "role", ["victim" if m in VICTIM_PI_MACS else "attacker" if m in ATTACKER_MACS else "other"
                               for m in devices.index])

    # attack cap: TRAIN at cap (val proportionally, it is the training side's early-stopping set). Calibration
    # and test keep every flow (natural ratio) unless test_calib_attack_cap is set: then at most that many attack
    # flows per class and split, drawn uniformly across the split's time span (the keep fraction is reported)
    keep = meta["split"].notna().to_numpy().copy()        # writable (pandas copy-on-write gives a read-only view)
    rng = np.random.default_rng(seed)
    fr = sc["fractions"]
    tc = cc.get("test_calib_attack_cap")
    caps = {"train": cap, "val": int(round(cap * fr["val"] / fr["train"])) if cap else None,
            "calib": tc, "test": tc}
    for folder in meta["capture"].cat.categories:
        if not _capped(folder):
            continue
        in_f = (meta["capture"] == folder).to_numpy() & (meta["label"] == 1).to_numpy()
        for split, c in caps.items():
            att = np.flatnonzero(in_f & (meta["split"] == split).to_numpy())
            if c and len(att) > c:
                keep[np.setdiff1d(att, rng.choice(att, c, replace=False))] = False
    meta["kept"] = keep

    S = pd.DataFrame(stats).groupby("class").sum()
    k = meta[keep]
    report = pd.DataFrame({"pcap_files": pd.Series([f[0] for f in files]).value_counts()}).join(S)
    report["attack_share_rule_b"] = report["attack_rule_b"] / report["flows"]
    report["exclusion_rate"] = report["excluded"] / report["flows"]
    report["attacker_mac_involved_share"] = report["attacker_mac_involved"] / report["flows"]
    report["rule_a_label_noise"] = np.where(report.index == BENIGN_FOLDER, 0.0, 1 - report["attack_share_rule_b"])
    report["attack_packets_rule_b"] = meta[meta["label"] == 1].groupby("capture", observed=True)["n_pkts"].sum()
    for split in ("train", "val", "calib", "test"):
        for y, name in ((1, "attack"), (0, "benign")):
            report[f"{split}_{name}_kept"] = k[(k["split"] == split).to_numpy() & (k["label"] == y).to_numpy()
                                               ].groupby("capture", observed=True).size()
        avail = meta[(meta["split"] == split).to_numpy() & (meta["label"] == 1).to_numpy()
                     ].groupby("capture", observed=True).size()
        report[f"{split}_attack_available"] = avail
        report[f"{split}_attack_keep_frac"] = report[f"{split}_attack_kept"] / avail
    report["low_sample_test"] = report["test_attack_kept"].fillna(0) < 100
    report.loc[BENIGN_FOLDER, "low_sample_test"] = False
    report = report.fillna(0)
    log(f"[ciciot] {len(meta):,} flows in {len(files)} files; kept {int(keep.sum()):,} (attack cap {cap:,} per "
        f"DDoS/DoS/Mirai class on train, {caps['val']:,} on val; calibration / test "
        f"{'at most ' + format(tc, ',') + ' attack flows per class and split' if tc else 'natural'})")

    parts = []
    for i, (folder, stem, p) in enumerate(files):
        mi = k[(k["file_id"] == i).to_numpy()]
        d = _read_rows(p, mi["row"].to_numpy())
        d["capture"], d["pcap"], d["label_a"] = folder, stem, folder
        d["label_b"] = pd.Series(mi["label"].to_numpy()).map({v: n for n, v in LABEL_CODES.items()}).to_numpy()
        d["split"] = mi["split"].to_numpy()
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    attack = (df["label_b"] == "attack").to_numpy()
    df["family"] = np.where(attack, df["capture"], "BENIGN")
    df["y"] = attack.astype(np.int8)
    df["ambiguous"] = (df["label_b"] == "excluded").to_numpy()   # dropped by the loaders (labels.ambiguous.drop)
    return df, report, devices


def prepare_ciciot(cfg, log=print):
    """Label (rule b, rule a kept as label_a), cap, split within each capture, write flows_labelled.parquet and
    results/<name>/sanity/ciciot_labels.csv (per-class exclusion rate)."""
    from src.config import data_dir
    from src.eval.objectives import write_results
    df, report, devices = build_table(cfg, log)
    df = df.sort_values("first_ts_us", kind="stable").reset_index(drop=True)
    out_dir = os.path.join(cfg["paths"]["results"], cfg["name"], "sanity")
    os.makedirs(out_dir, exist_ok=True)
    write_results(report, os.path.join(out_dir, "ciciot_labels.csv"), index=True, index_label="class")
    man = select_pcaps(cfg)
    write_results(man.drop(columns="path"), os.path.join(out_dir, "ciciot_manifest.csv"), index=False)
    write_results(devices, os.path.join(out_dir, "ciciot_devices.csv"), index=True, index_label="src_mac")
    split = df[~df["ambiguous"]].groupby(["capture", df["split"].fillna("dropped_embargo"), "y"]).size()
    split = split.unstack(["split", "y"], fill_value=0)
    write_results(split, os.path.join(out_dir, "ciciot_split_counts.csv"), index=True, index_label="class")
    df.to_parquet(os.path.join(data_dir(cfg), "flows_labelled.parquet"), compression="zstd")
    json.dump({"attacker_macs": sorted(ATTACKER_MACS), "victim_pi_macs": sorted(VICTIM_PI_MACS),
               "gateway_mac": GATEWAY_MAC, "attack_cap_per_class": cfg.get("ciciot", {}).get(
                   "attack_cap_per_class", 100_000),
               "test_calib_attack_cap": cfg.get("ciciot", {}).get("test_calib_attack_cap")},
              open(os.path.join(out_dir, "ciciot_label_rule.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    log(report.to_string())
    log(split.to_string())
    return df
