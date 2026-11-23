"""
PCAP -> bidirectional flows, one row per flow:
  * the first K_MAX packets of the flow (relative time in us, IP length, payload length,
    direction, TCP flags, header length, TCP window), from which Stage 1 builds prefix features;
  * running full-flow statistics for Stage 2 (CICFlowMeter-like, computed over every packet).

Why not NFStream: it only stores millisecond packet times, and most LAN inter-arrival times are
below 1 ms. Here dpkt only reads pcap records and headers are parsed with struct (much faster
than building dpkt objects); timestamps are kept in microseconds.

Flow semantics follow CICFlowMeter so labels can be joined: the forward direction is the
first packet's sender; a flow ends after `idle_timeout_s` of silence, `active_timeout_s` after
its first packet, or on TCP termination (`tcp_termination`: "none", "fin" = first FIN,
"rst_or_bidir_fin" = RST or FINs seen in both directions). After termination the flow stays
open for `post_close_grace_s`: late packets of the same 5-tuple (the final ACK, retransmitted
FIN/RST, RSTs answering stray segments) attach to it instead of becoming payload-less 1-3 packet
"teardown fragment" flows, unless they are a pure SYN, which opens a new connection. Grace 0
reproduces CICFlowMeter, where every late packet starts a new flow.
"""

import socket
import struct

import dpkt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PACKET_FIELDS = ("t", "size", "pay", "dir", "flags", "hdr", "win")
FLAG_NAMES = ("fin", "syn", "rst", "psh", "ack", "urg", "ece", "cwr")  # TCP flag bit order
ACTIVITY_TIMEOUT_US = 5_000_000  # CICFlowMeter's active/idle split

# per-direction running-stat slots
N, S_SUM, S_SQ, S_MIN, S_MAX, P_SUM, P_SQ, P_MIN, P_MAX, H_SUM, I_N, I_SUM, I_SQ, I_MIN, I_MAX, LAST = range(16)


def _new_dir_stats():
    return [0, 0.0, 0.0, np.inf, -np.inf, 0.0, 0.0, np.inf, -np.inf, 0.0, 0, 0.0, 0.0, np.inf, -np.inf, -1]


class _Flow:
    __slots__ = ("src_b", "src", "sport", "dst", "dport", "proto", "first", "last", "k_max", "pk", "st",
                 "flags", "a_n", "a_sum", "a_sq", "a_min", "a_max", "fin_seen", "init_win",
                 "act_start", "act", "idle", "closed_at", "close_reason", "n_late", "mac")

    def __init__(self, ts, src_b, src, sport, dst, dport, proto, k_max):
        self.src_b = src_b                            # raw source address, for direction checks
        self.src, self.sport, self.dst, self.dport, self.proto = src, sport, dst, dport, proto
        self.first = self.last = ts
        self.k_max = k_max
        self.pk = []                                  # first k_max packet tuples
        self.st = (_new_dir_stats(), _new_dir_stats())
        self.flags = ([0] * 8, [0] * 8)
        self.a_n, self.a_sum, self.a_sq, self.a_min, self.a_max = 0, 0.0, 0.0, np.inf, -np.inf
        self.fin_seen = [False, False]
        self.init_win = [-1, -1]
        self.act_start = ts
        self.act = []                                  # active-period lengths (us)
        self.idle = []                                 # idle-gap lengths (us)
        self.closed_at = None                          # FIN/RST time while in the grace period
        self.close_reason = None
        self.n_late = 0                                # packets attached during the grace period
        self.mac = None                                # (src, dst) Ethernet address of the first frame (keep_mac)

    def add(self, ts, d, size, pay, flags, hdr, win):
        if len(self.pk) < self.k_max:
            self.pk.append((ts - self.first, size, pay, d, flags, hdr, win))
        if self.st[0][N] + self.st[1][N] > 0:  # not the first packet
            gap = ts - self.last
            self.a_n += 1
            self.a_sum += gap
            self.a_sq += gap * gap
            self.a_min = min(self.a_min, gap)
            self.a_max = max(self.a_max, gap)
            if gap > ACTIVITY_TIMEOUT_US:
                self.act.append(self.last - self.act_start)
                self.idle.append(gap)
                self.act_start = ts
        s = self.st[d]
        if s[LAST] >= 0:
            g = ts - s[LAST]
            s[I_N] += 1
            s[I_SUM] += g
            s[I_SQ] += g * g
            s[I_MIN] = min(s[I_MIN], g)
            s[I_MAX] = max(s[I_MAX], g)
        s[LAST] = ts
        s[N] += 1
        s[S_SUM] += size
        s[S_SQ] += size * size
        s[S_MIN] = min(s[S_MIN], size)
        s[S_MAX] = max(s[S_MAX], size)
        s[P_SUM] += pay
        s[P_SQ] += pay * pay
        s[P_MIN] = min(s[P_MIN], pay)
        s[P_MAX] = max(s[P_MAX], pay)
        s[H_SUM] += hdr
        if flags:
            fc = self.flags[d]
            for b in range(8):
                if flags >> b & 1:
                    fc[b] += 1
        if self.init_win[d] < 0 and win >= 0:
            self.init_win[d] = win
        self.last = ts

    def row(self, end_reason):
        k_max = self.k_max
        r = {"src_ip": self.src, "src_port": self.sport, "dst_ip": self.dst, "dst_port": self.dport,
             "proto": self.proto, "first_ts_us": self.first, "last_ts_us": self.last,
             "n_pkts": self.st[0][N] + self.st[1][N], "end_reason": end_reason, "late_pkts": self.n_late}
        pk = self.pk + [None] * (k_max - len(self.pk))
        for j, name in enumerate(PACKET_FIELDS):
            for i, p in enumerate(pk, 1):
                r[f"{name}_{i}"] = -1 if p is None else p[j]
        # full-flow statistics (Stage 2 input)
        r["ff_duration_us"] = self.last - self.first
        r.update(_moments("ff_iat", self.a_n, self.a_sum, self.a_sq, self.a_min, self.a_max))
        for d, tag in ((0, "fwd"), (1, "bwd")):
            s = self.st[d]
            r[f"ff_{tag}_pkts"] = s[N]
            r[f"ff_{tag}_bytes"] = s[S_SUM]
            r[f"ff_{tag}_payload_bytes"] = s[P_SUM]
            r[f"ff_{tag}_header_bytes"] = s[H_SUM]
            r.update(_moments(f"ff_{tag}_size", s[N], s[S_SUM], s[S_SQ], s[S_MIN], s[S_MAX]))
            r.update(_moments(f"ff_{tag}_payload", s[N], s[P_SUM], s[P_SQ], s[P_MIN], s[P_MAX]))
            r.update(_moments(f"ff_{tag}_iat", s[I_N], s[I_SUM], s[I_SQ], s[I_MIN], s[I_MAX]))
            for b, flag in enumerate(FLAG_NAMES):
                r[f"ff_{tag}_{flag}"] = self.flags[d][b]
            r[f"ff_{tag}_init_win"] = self.init_win[d]
        act = self.act + [self.last - self.act_start]
        r.update(_list_stats("ff_active", act))
        r.update(_list_stats("ff_idle", self.idle))
        return r


def _moments(prefix, n, total, sq, lo, hi):
    if n == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan,
                f"{prefix}_min": np.nan, f"{prefix}_max": np.nan}
    mean = total / n
    return {f"{prefix}_mean": mean, f"{prefix}_std": max(sq / n - mean * mean, 0.0) ** 0.5,
            f"{prefix}_min": lo, f"{prefix}_max": hi}


def _list_stats(prefix, values):
    if not values:
        return {f"{prefix}_mean": np.nan, f"{prefix}_max": np.nan, f"{prefix}_min": np.nan}
    return {f"{prefix}_mean": float(np.mean(values)), f"{prefix}_max": float(max(values)),
            f"{prefix}_min": float(min(values))}


def _open_reader(f):
    try:
        return dpkt.pcap.Reader(f)
    except ValueError:
        f.seek(0)
        return dpkt.pcapng.Reader(f)


def _ip_offset(buf, linktype):
    """Byte offset of the IP header and its version, or (None, None) for non-IP frames."""
    if linktype == dpkt.pcap.DLT_EN10MB:
        off, etype = 14, struct.unpack_from("!H", buf, 12)[0]
        while etype in (0x8100, 0x88A8):  # VLAN / QinQ tags
            etype = struct.unpack_from("!H", buf, off + 2)[0]
            off += 4
    elif linktype == dpkt.pcap.DLT_LINUX_SLL:
        off, etype = 16, struct.unpack_from("!H", buf, 14)[0]
    elif linktype in (dpkt.pcap.DLT_RAW, 101):
        off, etype = 0, 0x0800 if buf[0] >> 4 == 4 else 0x86DD
    else:
        raise ValueError(f"unsupported link type {linktype}")
    if etype == 0x0800:
        return off, 4
    if etype == 0x86DD:
        return off, 6
    return None, None


def parse_packet(buf, linktype):
    """-> (proto, src, sport, dst, dport, ip_len, payload_len, flags, hdr_len, win) or None."""
    off, ver = _ip_offset(buf, linktype)
    if off is None or len(buf) < off + 20:
        return None
    if ver == 4:
        ihl = (buf[off] & 0x0F) * 4
        ip_len, frag, proto = struct.unpack_from("!H2xHxB", buf, off + 2)
        if frag & 0x1FFF:  # non-first fragment: no transport header
            return None
        src, dst = buf[off + 12:off + 16], buf[off + 16:off + 20]
        l4 = off + ihl
    else:
        if len(buf) < off + 40:
            return None
        pl_len, proto = struct.unpack_from("!HB", buf, off + 4)
        ip_len, ihl = pl_len + 40, 40
        src, dst = buf[off + 8:off + 24], buf[off + 24:off + 40]
        l4 = off + 40
    sport = dport = 0
    flags, win, l4_hdr = 0, -1, 0
    if proto == 6 and len(buf) >= l4 + 16:
        sport, dport, doff_flags, win = struct.unpack_from("!HH8xHH", buf, l4)
        l4_hdr = (doff_flags >> 12) * 4
        flags = doff_flags & 0xFF
    elif proto == 17 and len(buf) >= l4 + 4:
        sport, dport = struct.unpack_from("!HH", buf, l4)
        l4_hdr = 8
    elif proto in (6, 17):
        return None
    hdr = ihl + l4_hdr
    return proto, src, sport, dst, dport, ip_len, max(ip_len - hdr, 0), flags, hdr, win


class FlowAssembler:
    def __init__(self, k_max=20, idle_timeout_s=120, active_timeout_s=120,
                 tcp_termination="rst_or_bidir_fin", sweep_every_s=10, post_close_grace_s=0.0):
        self.k_max = k_max
        self.grace = int(post_close_grace_s * 1e6)
        self.idle = int(idle_timeout_s * 1e6)
        self.active = int(active_timeout_s * 1e6)
        self.termination = tcp_termination
        self.sweep_every = int(sweep_every_s * 1e6)
        self.flows = {}
        self.done = []
        self.skipped = 0
        self.n_packets = 0
        self._next_sweep = None
        self._ip_str = {}

    def _ip(self, b):
        s = self._ip_str.get(b)
        if s is None:
            s = socket.inet_ntop(socket.AF_INET if len(b) == 4 else socket.AF_INET6, b)
            if len(self._ip_str) < 1_000_000:
                self._ip_str[b] = s
        return s

    def _finish(self, key, reason):
        flow = self.flows.pop(key)
        row = flow.row(reason)
        mac = getattr(flow, "mac", None)
        if mac is not None:   # Ethernet source / destination of the flow's first frame (keep_mac)
            row["src_mac"], row["dst_mac"] = mac[0].hex(":"), mac[1].hex(":")
        self.done.append(row)

    def _close(self, key, flow, ts_us, reason):
        if self.grace <= 0:
            self._finish(key, reason)
        else:
            flow.closed_at, flow.close_reason = ts_us, reason

    def add(self, ts_us, parsed, mac=None):
        self.n_packets += 1
        if parsed is None:
            self.skipped += 1
            return
        proto, src, sport, dst, dport, ip_len, pay, flags, hdr, win = parsed
        a, b = (src, sport), (dst, dport)
        key = (proto, a, b) if a <= b else (proto, b, a)
        flow = self.flows.get(key)
        if flow is not None and flow.closed_at is not None:
            pure_syn = proto == 6 and flags & 0x02 and not flags & 0x10
            if ts_us - flow.closed_at > self.grace or pure_syn:
                self._finish(key, flow.close_reason)
                flow = None
            else:  # late packet of the just-closed connection
                flow.add(ts_us, 0 if (src == flow.src_b and sport == flow.sport) else 1,
                         ip_len, pay, flags, hdr, win)
                flow.n_late += 1
                self._maybe_sweep(ts_us)
                return
        if flow is not None:
            if ts_us - flow.last > self.idle:
                self._finish(key, "idle")
                flow = None
            elif ts_us - flow.first > self.active:
                self._finish(key, "active")
                flow = None
        if flow is None:
            flow = _Flow(ts_us, src, self._ip(src), sport, self._ip(dst), dport, proto, self.k_max)
            if mac is not None:
                flow.mac = mac
            self.flows[key] = flow
        d = 0 if (src == flow.src_b and sport == flow.sport) else 1
        flow.add(ts_us, d, ip_len, pay, flags, hdr, win)
        if proto == 6 and self.termination != "none":
            if flags & 0x04 and self.termination == "rst_or_bidir_fin":
                self._close(key, flow, ts_us, "rst")
            elif flags & 0x01:
                flow.fin_seen[d] = True
                if self.termination == "fin" or all(flow.fin_seen):
                    self._close(key, flow, ts_us, "fin")
        self._maybe_sweep(ts_us)

    def _maybe_sweep(self, ts_us):
        if self._next_sweep is None:
            self._next_sweep = ts_us + self.sweep_every
        elif ts_us >= self._next_sweep:
            self.sweep(ts_us)
            self._next_sweep = ts_us + self.sweep_every

    def sweep(self, now_us):
        stale = [k for k, f in self.flows.items()
                 if (f.closed_at is not None and now_us - f.closed_at > self.grace)
                 or now_us - f.last > self.idle or now_us - f.first > self.active]
        for k in stale:
            f = self.flows[k]
            if f.closed_at is not None:
                self._finish(k, f.close_reason)
            else:
                self._finish(k, "idle" if now_us - f.last > self.idle else "active")

    def flush(self):
        for k in list(self.flows):
            f = self.flows[k]
            self._finish(k, f.close_reason if f.closed_at is not None else "eof")

    def pop_done(self):
        out, self.done = self.done, []
        return out


def pcap_to_parquet(pcap_path, out_path, k_max=20, idle_timeout_s=120, active_timeout_s=120,
                    tcp_termination="rst_or_bidir_fin", chunk_flows=200_000, progress=True,
                    post_close_grace_s=0.0, dedup_window_us=0, dedup_rst_window_us=None, keep_mac=False):
    """Stream one capture into a Parquet file of flows; returns a small summary dict.
    dedup_window_us > 0 drops a frame byte-identical (whole frame, checksums included) to one seen within
    that window: CIC-IDS2017 holds mirror-port copies a few microseconds apart on internal traffic, which
    real retransmissions are not. TCP RST frames use dedup_rst_window_us instead (None = same window, 0 = RSTs
    never dropped): two
    genuine RSTs answering two segments can be byte-identical, so a tighter window keeps them.
    keep_mac: add src_mac / dst_mac (Ethernet addresses of the first frame) to every flow row; on a switched LAN they
    identify the sending device even when the IP source is spoofed (CIC-IoT-2023 labelling)."""
    rst_window = dedup_window_us if dedup_rst_window_us is None else dedup_rst_window_us
    asm = FlowAssembler(k_max, idle_timeout_s, active_timeout_s, tcp_termination,
                        post_close_grace_s=post_close_grace_s)
    writer = None

    def write(rows):
        nonlocal writer
        if not rows:
            return
        table = pa.Table.from_pylist(rows)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
        writer.write_table(table.cast(writer.schema))

    n_flows = n_dup = n_dup_rst = n_rst_kept = 0
    seen, seen_reset = {}, 0
    with open(pcap_path, "rb") as f:
        reader = _open_reader(f)
        linktype = reader.datalink()
        for ts, buf in reader:
            if dedup_window_us:
                ts_us = int(round(ts * 1e6))
                if ts_us - seen_reset > 10 * dedup_window_us and len(seen) > 100_000:
                    seen = {h: t for h, t in seen.items() if ts_us - t <= dedup_window_us}
                    seen_reset = ts_us
                h = hash(bytes(buf))
                prev = seen.get(h)
                seen[h] = ts_us
                if prev is not None and ts_us - prev <= dedup_window_us:
                    rst = _is_rst(buf, linktype)
                    if not rst or (rst_window > 0 and ts_us - prev <= rst_window):
                        n_dup += 1
                        n_dup_rst += rst
                        continue
                    n_rst_kept += 1
            try:
                parsed = parse_packet(buf, linktype)
            except (struct.error, IndexError):
                parsed = None
            mac = (buf[6:12], buf[0:6]) if keep_mac and linktype == dpkt.pcap.DLT_EN10MB else None
            asm.add(int(round(ts * 1e6)), parsed, mac)
            if len(asm.done) >= chunk_flows:
                rows = asm.pop_done()
                n_flows += len(rows)
                write(rows)
                if progress:
                    print(f"  {pcap_path}: {asm.n_packets:,} packets, {n_flows:,} flows", flush=True)
    asm.flush()
    rows = asm.pop_done()
    n_flows += len(rows)
    write(rows)
    if writer is not None:
        writer.close()
    return {"pcap": str(pcap_path), "packets": asm.n_packets, "skipped_packets": asm.skipped,
            "flows": n_flows, "duplicate_frames_dropped": n_dup,
            "duplicate_rst_dropped": n_dup_rst, "duplicate_rst_kept": n_rst_kept}


def _is_rst(buf, linktype):
    try:
        p = parse_packet(buf, linktype)
    except (struct.error, IndexError):
        return False
    return p is not None and p[0] == 6 and bool(p[7] & 4)


def packet_arrays(df, k_max):
    """Stack the per-position columns into {field: (n_flows, k_max) array}; missing = -1."""
    return {name: df[[f"{name}_{i}" for i in range(1, k_max + 1)]].to_numpy(np.float64)
            for name in PACKET_FIELDS}
