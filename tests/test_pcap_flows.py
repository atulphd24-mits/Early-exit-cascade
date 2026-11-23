import dpkt
import numpy as np
import pandas as pd

from src.data.pcap_flows import pcap_to_parquet


def _flows(path, tmp_path, **kw):
    out = tmp_path / "flows.parquet"
    rep = pcap_to_parquet(str(path), str(out), k_max=5, progress=False, **kw)
    return pd.read_parquet(out).sort_values("first_ts_us").reset_index(drop=True), rep


def test_flow_boundaries(synthetic_pcap, tmp_path):
    df, rep = _flows(synthetic_pcap, tmp_path)
    assert rep["packets"] == 12 and rep["skipped_packets"] == 0
    # TCP session (7 pkts, ends on bidirectional FIN), UDP dns, trailing ACK, udp, udp after idle
    assert sorted(df["n_pkts"]) == [1, 1, 1, 2, 7]
    tcp = df[(df.proto == 6) & (df.n_pkts == 7)].iloc[0]
    assert (tcp.src_ip, tcp.src_port, tcp.dst_ip, tcp.dst_port) == ("10.0.0.1", 1234, "10.0.0.2", 80)
    assert tcp.end_reason == "fin"
    assert len(df[df.dst_port == 7001]) == 2  # split by the 120 s idle timeout


def test_first_packets_exact(synthetic_pcap, tmp_path):
    df, _ = _flows(synthetic_pcap, tmp_path)
    tcp = df[(df.proto == 6) & (df.n_pkts == 7)].iloc[0]
    t = [tcp[f"t_{i}"] for i in range(1, 6)]
    assert t == [0, 150, 300, 2000, 3000]                  # microseconds from the first packet
    assert [tcp[f"dir_{i}"] for i in range(1, 6)] == [0, 1, 0, 0, 1]
    assert [tcp[f"pay_{i}"] for i in range(1, 6)] == [0, 0, 0, 100, 500]
    assert [tcp[f"size_{i}"] for i in range(1, 6)] == [40, 40, 40, 140, 540]
    assert [tcp[f"flags_{i}"] for i in range(1, 6)] == [0x02, 0x12, 0x10, 0x18, 0x18]
    assert tcp["win_1"] == 1000 and tcp["win_2"] == 2000
    assert tcp["ff_fwd_init_win"] == 1000 and tcp["ff_bwd_init_win"] == 2000


def test_full_flow_stats(synthetic_pcap, tmp_path):
    df, _ = _flows(synthetic_pcap, tmp_path)
    tcp = df[(df.proto == 6) & (df.n_pkts == 7)].iloc[0]
    assert tcp.ff_fwd_pkts == 4 and tcp.ff_bwd_pkts == 3
    assert tcp.ff_fwd_payload_bytes == 100 and tcp.ff_bwd_payload_bytes == 500
    assert tcp.ff_duration_us == 4100
    assert tcp.ff_fwd_syn == 1 and tcp.ff_bwd_syn == 1 and tcp.ff_fwd_fin == 1 and tcp.ff_bwd_fin == 1
    assert np.isclose(tcp.ff_iat_max, 1700)                 # 300 -> 2000 us


def test_termination_none_keeps_one_flow(synthetic_pcap, tmp_path):
    df, _ = _flows(synthetic_pcap, tmp_path, tcp_termination="none")
    assert (df[df.proto == 6].n_pkts == 8).any()


def _write(tmp_path, packets, name="g.pcap"):
    import dpkt
    from conftest import T0
    path = tmp_path / name
    with open(path, "wb") as f:
        w = dpkt.pcap.Writer(f)
        for dt, frame in packets:
            w.writepkt(frame, ts=T0 + dt)
    return path


def test_grace_attaches_late_packets(synthetic_pcap, tmp_path):
    df, _ = _flows(synthetic_pcap, tmp_path, post_close_grace_s=5.0)
    tcp = df[df.proto == 6]
    assert list(tcp.n_pkts) == [8]                   # trailing ACK joined the closed connection
    assert tcp.iloc[0].late_pkts == 1 and tcp.iloc[0].end_reason == "fin"
    df0, _ = _flows(synthetic_pcap, tmp_path, post_close_grace_s=0.0)
    assert sorted(df0[df0.proto == 6].n_pkts) == [1, 7]  # grace 0 = old behaviour


def test_grace_expiry_and_new_syn(tmp_path):
    from conftest import A, B, F, tcp
    pk = [(0.0, tcp(A, B, 1, 80, F.TH_SYN)), (0.001, tcp(B, A, 80, 1, F.TH_SYN | F.TH_ACK)),
          (0.002, tcp(A, B, 1, 80, F.TH_RST)),
          (0.5, tcp(B, A, 80, 1, F.TH_ACK)),            # late, inside 1 s grace -> attached
          (0.6, tcp(A, B, 1, 80, F.TH_SYN)),            # port reuse: pure SYN opens a new flow
          (0.601, tcp(B, A, 80, 1, F.TH_RST | F.TH_ACK)),
          (5.0, tcp(B, A, 80, 1, F.TH_ACK))]            # 4.4 s after that RST: outside grace -> own flow
    df, _ = _flows(_write(tmp_path, pk), tmp_path, post_close_grace_s=1.0)
    assert list(df.n_pkts) == [4, 2, 1]
    assert list(df.late_pkts) == [1, 0, 0]
    assert list(df.end_reason) == ["rst", "rst", "eof"]


def _udp_frame(payload, sport=5000):
    udp = dpkt.udp.UDP(sport=sport, dport=53, data=payload)
    udp.ulen = len(udp)
    ip = dpkt.ip.IP(src=b"\x0a\x00\x00\x01", dst=b"\x0a\x00\x00\x02", p=17, data=udp, id=7)
    ip.len = len(ip)
    return bytes(dpkt.ethernet.Ethernet(src=b"\x02" * 6, dst=b"\x04" * 6, type=0x0800, data=ip))


def test_dedup_drops_only_close_identical_frames(tmp_path):
    path = tmp_path / "dup.pcap"
    with open(path, "wb") as f:
        w = dpkt.pcap.Writer(f)
        w.writepkt(_udp_frame(b"query"), 100.000000)
        w.writepkt(_udp_frame(b"query"), 100.000005)   # mirror copy: dropped
        w.writepkt(_udp_frame(b"query"), 100.500000)   # same bytes 0.5 s later, a resend: kept
        w.writepkt(_udp_frame(b"other"), 100.500010)   # different bytes: kept
    raw, _ = _flows(path, tmp_path)
    dd, rep = _flows(path, tmp_path, dedup_window_us=100)
    assert raw["n_pkts"].sum() == 4 and dd["n_pkts"].sum() == 3
    assert rep["duplicate_frames_dropped"] == 1


def _rst_frame():
    tcp = dpkt.tcp.TCP(sport=80, dport=40000, seq=1, ack=2, flags=dpkt.tcp.TH_RST | dpkt.tcp.TH_ACK, off=5)
    ip = dpkt.ip.IP(src=bytes([172, 16, 0, 1]), dst=bytes([192, 168, 10, 51]), p=6, id=0, data=tcp)
    ip.len = len(ip)
    return bytes(dpkt.ethernet.Ethernet(src=b"\x00" * 6, dst=b"\x01" * 6, data=ip))


def test_dedup_rst_uses_its_own_window(tmp_path):
    path = tmp_path / "rst.pcap"
    with open(path, "wb") as f:
        w = dpkt.pcap.Writer(f)
        w.writepkt(_rst_frame(), 200.000000)
        w.writepkt(_rst_frame(), 200.000005)   # identical RST 5 us later: a mirror copy, dropped
        w.writepkt(_rst_frame(), 200.000050)   # identical RST 45 us later: a second genuine RST, kept
    dd, rep = _flows(path, tmp_path, dedup_window_us=100, dedup_rst_window_us=10)
    assert rep["duplicate_frames_dropped"] == 1 and rep["duplicate_rst_dropped"] == 1
    assert rep["duplicate_rst_kept"] == 1 and dd["n_pkts"].sum() == 2
    _, rep_all = _flows(path, tmp_path, dedup_window_us=100)
    assert rep_all["duplicate_frames_dropped"] == 2
    dd0, rep0 = _flows(path, tmp_path, dedup_window_us=100, dedup_rst_window_us=0)
    assert rep0["duplicate_frames_dropped"] == 0 and dd0["n_pkts"].sum() == 3


def test_keep_mac_records_first_frame_addresses(tmp_path):
    path = tmp_path / "mac.pcap"
    with open(path, "wb") as f:
        w = dpkt.pcap.Writer(f)
        w.writepkt(_udp_frame(b"a"), 1.0)
        w.writepkt(_udp_frame(b"b"), 1.1)
    plain, _ = _flows(path, tmp_path)
    assert "src_mac" not in plain.columns
    df, _ = _flows(path, tmp_path, keep_mac=True)
    assert df["src_mac"].iloc[0] == "02:02:02:02:02:02" and df["dst_mac"].iloc[0] == "04:04:04:04:04:04"
