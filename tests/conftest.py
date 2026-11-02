import os
import socket
import sys

import dpkt
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

A, B, C = "10.0.0.1", "10.0.0.2", "10.0.0.3"
T0 = 1_499_000_000.0  # 2017-07-02, seconds


def tcp(src, dst, sport, dport, flags, payload=b"", win=8192):
    seg = dpkt.tcp.TCP(sport=sport, dport=dport, flags=flags, win=win, data=payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src), dst=socket.inet_aton(dst), p=6, data=seg)
    ip.len = 20 + len(bytes(seg))
    return bytes(dpkt.ethernet.Ethernet(src=b"\x00" * 6, dst=b"\x00" * 6, data=ip))


def udp(src, dst, sport, dport, payload=b""):
    dg = dpkt.udp.UDP(sport=sport, dport=dport, data=payload)
    dg.ulen = 8 + len(payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src), dst=socket.inet_aton(dst), p=17, data=dg)
    ip.len = 20 + len(bytes(dg))
    return bytes(dpkt.ethernet.Ethernet(src=b"\x00" * 6, dst=b"\x00" * 6, data=ip))


F = dpkt.tcp
# (time offset s, frame); a TCP session A:1234 -> B:80, a UDP flow, and a flow split by idle timeout
PACKETS = [
    (0.000000, tcp(A, B, 1234, 80, F.TH_SYN, win=1000)),
    (0.000150, tcp(B, A, 80, 1234, F.TH_SYN | F.TH_ACK, win=2000)),
    (0.000300, tcp(A, B, 1234, 80, F.TH_ACK)),
    (0.001000, udp(C, B, 5353, 53, b"q" * 30)),
    (0.002000, tcp(A, B, 1234, 80, F.TH_PUSH | F.TH_ACK, b"x" * 100)),
    (0.002500, udp(B, C, 53, 5353, b"r" * 60)),
    (0.003000, tcp(B, A, 80, 1234, F.TH_PUSH | F.TH_ACK, b"y" * 500)),
    (0.004000, tcp(A, B, 1234, 80, F.TH_FIN | F.TH_ACK)),
    (0.004100, tcp(B, A, 80, 1234, F.TH_FIN | F.TH_ACK)),
    (0.004200, tcp(A, B, 1234, 80, F.TH_ACK)),           # after both FINs -> new 1-packet flow
    (1.000000, udp(C, A, 7000, 7001, b"a")),
    (200.000000, udp(C, A, 7000, 7001, b"b")),           # > 120 s idle -> new flow
]


@pytest.fixture
def synthetic_pcap(tmp_path):
    path = tmp_path / "toy.pcap"
    with open(path, "wb") as f:
        w = dpkt.pcap.Writer(f)
        for dt, frame in PACKETS:
            w.writepkt(frame, ts=T0 + dt)
    return path
