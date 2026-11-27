import numpy as np

from src.data.ciciot import GATEWAY_MAC, label_rule_b

ATT, VIC, DEV = "dc:a6:32:dc:27:d5", "dc:a6:32:c9:e6:f4", "9c:8e:cd:1d:ab:9f"
MCAST, OTHER = "01:00:5e:00:00:fb", "ac:17:02:05:34:27"


def test_rule_b_flood_class():
    src = [ATT, DEV, ATT, ATT, OTHER, VIC]
    dst = [DEV, ATT, GATEWAY_MAC, MCAST, DEV, ATT]
    got = label_rule_b("DDoS-SYN_Flood", src, dst)
    assert list(got) == ["attack", "attack", "excluded", "excluded", "benign", "attack"]


def test_rule_b_web_class_needs_listed_victim():
    got = label_rule_b("CommandInjection", [ATT, ATT, VIC, OTHER], [VIC, DEV, ATT, VIC])
    assert list(got) == ["attack", "excluded", "attack", "benign"]


def test_benign_folder_is_benign():
    assert (label_rule_b("Benign_Final", [ATT], [VIC]) == np.array(["benign"])).all()


def _fake_pcap(path, ts):
    import struct
    with open(path, "wb") as f:
        f.write(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20 + struct.pack("<IIII", ts, 0, 0, 0))


def test_select_pcaps_capped_order_and_truncation_fallback(tmp_path):
    import json
    from src.data.ciciot import select_pcaps
    root = tmp_path / "PCAP"
    for cls, files in {"DDoS-SYN_Flood": {"DDoS-SYN_Flood.pcap": 10, "DDoS-SYN_Flood1.pcap": 20,
                                          "DDoS-SYN_Flood10.pcap": 40, "DDoS-SYN_Flood2.pcap": 30},
                       "Benign_Final": {"BenignTraffic.pcap": 1, "BenignTraffic1.pcap": 2, "BenignTraffic2.pcap": 3},
                       "MITM-ArpSpoofing": {"MITM-ArpSpoofing.pcap": 5}}.items():
        (root / cls).mkdir(parents=True)
        for name, ts in files.items():
            _fake_pcap(root / cls / name, ts)
    integ = tmp_path / "integ.json"
    json.dump([{"path": str(root / "DDoS-SYN_Flood" / "DDoS-SYN_Flood1.pcap"), "status": "corrupt record at byte 9",
                "bytes_after_chain": 10_000_000, "packets": 5}], open(integ, "w"))
    cfg = {"paths": {"pcap_dir": str(root)},
           "ciciot": {"files_per_capped_class": 2, "exclude_classes": ["MITM-ArpSpoofing"],
                      "integrity_file": str(integ)}}
    m = select_pcaps(cfg)
    sel = m[m["selected"]]
    # recording order (not name order), the truncated second file replaced by the next intact one
    assert list(sel[sel["class"] == "DDoS-SYN_Flood"]["file"]) == ["DDoS-SYN_Flood.pcap", "DDoS-SYN_Flood2.pcap"]
    assert len(sel[sel["class"] == "Benign_Final"]) == 3
    assert not (sel["class"] == "MITM-ArpSpoofing").any()
