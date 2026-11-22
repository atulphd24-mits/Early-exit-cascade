"""
Audit of the capture-side duplicate-frame filter (flows.dedup_window_us, src/data/pcap_flows.py).

  python scripts/dedup_audit.py <pcap> [window_us]

The filter drops a frame byte-identical (whole frame: MACs, IP ID, TCP seq / ack, checksums, payload) to
one seen within window_us. This replays the same rule over one capture and classifies every dropped frame
by path (LAN 192.168.10.0/24 vs other, attacker 172.16.0.1 involved), protocol, TCP flags and payload,
so genuine but byte-identical packets (e.g. two RSTs answering two segments with the same ack number,
IP ID 0) can be told apart from mirror-port copies. Writes results/dedup_audit/<pcap name>.csv.
"""

import collections
import os
import socket
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.pcap_flows import _open_reader, parse_packet  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402

ATTACKER = "172.16.0.1"


def _path(src, dst):
    lan = lambda a: a.startswith("192.168.10.")
    if ATTACKER in (src, dst):
        return "attacker 172.16.0.1 <-> LAN" if (lan(src) or lan(dst)) else "attacker other"
    return {(True, True): "LAN->LAN", (True, False): "LAN->ext", (False, True): "ext->LAN"}.get(
        (lan(src), lan(dst)), "ext->ext")


def audit(pcap, window_us=100):
    seen, last_prune = {}, 0
    total, dropped = collections.Counter(), collections.Counter()
    with open(pcap, "rb") as f:
        reader = _open_reader(f)
        lt = reader.datalink()
        for ts, buf in reader:
            ts_us = int(round(ts * 1e6))
            if ts_us - last_prune > 10 * window_us and len(seen) > 100_000:
                seen = {h: t for h, t in seen.items() if ts_us - t <= window_us}
                last_prune = ts_us
            h = hash(bytes(buf))
            prev = seen.get(h)
            seen[h] = ts_us
            try:
                p = parse_packet(buf, lt)
            except Exception:
                p = None
            if p is None:
                key = ("non-IP / unparsed", "-", "-", "-")
            else:
                proto, src, _, dst, _, _, pay, flags, _, _ = p
                ip = lambda a: socket.inet_ntop(socket.AF_INET if len(a) == 4 else socket.AF_INET6, a)
                pname = {6: "tcp", 17: "udp", 1: "icmp"}.get(proto, str(proto))
                fl = "-" if proto != 6 else ("RST" if flags & 4 else "SYN" if flags & 2 else "FIN" if flags & 1
                                              else "data" if pay else "pure ACK")
                key = (_path(ip(src), ip(dst)), pname, fl, "payload" if pay else "no payload")
            total[key] += 1
            if prev is not None and ts_us - prev <= window_us:
                dropped[key] += 1
    rows = [{"pcap": os.path.basename(pcap), "path": k[0], "proto": k[1], "tcp_kind": k[2], "payload": k[3],
             "frames": total[k], "dropped": dropped[k], "dropped_pct": 100 * dropped[k] / total[k]}
            for k in total]
    df = pd.DataFrame(rows).sort_values("dropped", ascending=False)
    write_results(df, f"results/dedup_audit/{os.path.splitext(os.path.basename(pcap))[0]}.csv")
    pd.set_option("display.width", 200, "display.max_rows", 100)
    print(df[df["dropped"] > 0].round(3).to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    audit(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
