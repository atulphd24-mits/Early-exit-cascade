"""
Incremental (per-packet, O(1) update) Stage 1 features for the streaming replay.

prefix_features() recomputes everything from the packet arrays in batch; a live flow meter
instead keeps running counts / sums / sums of squares / extrema and the last timestamp per
direction, updates them once per packet and reads the feature vector off them. This class does
exactly that and reproduces prefix_features() (same formulas, including the empty-group and k = 1
NaN conventions); tests/test_incremental.py checks the two agree on random flows at every k.
"""

import math

import numpy as np

from src.data.pcap_flows import FLAG_NAMES

NAN = float("nan")


class _Acc:
    __slots__ = ("n", "s", "q", "lo", "hi")

    def __init__(self):
        self.n, self.s, self.q, self.lo, self.hi = 0, 0.0, 0.0, math.inf, -math.inf

    def add(self, x):
        self.n += 1
        self.s += x
        self.q += x * x
        if x < self.lo:
            self.lo = x
        if x > self.hi:
            self.hi = x

    def out(self, d, prefix):
        if self.n == 0:
            d[prefix + "_sum"], d[prefix + "_mean"], d[prefix + "_std"] = 0.0, NAN, NAN
            d[prefix + "_min"], d[prefix + "_max"] = NAN, NAN
            return
        mean = self.s / self.n
        var = self.q / self.n - mean * mean
        d[prefix + "_sum"], d[prefix + "_mean"] = self.s, mean
        d[prefix + "_std"] = math.sqrt(var) if var > 0 else 0.0
        d[prefix + "_min"], d[prefix + "_max"] = self.lo, self.hi


class FlowFeatures:
    """Running Stage 1 features of one flow; add() one packet, then vector(k) after packet k.
    columns: the model's feature names, or {k: names} when they differ by k (e.g. no timing at k <= 2)."""

    def __init__(self, columns, proto, k_max, dst_port=None):
        self.columns, self.proto, self.k_max, self.dst_port = columns, proto, k_max, dst_port
        self.k = 0
        self.acc = {f"{f}_{d}": _Acc() for f in ("size", "pay") for d in ("all", "fwd", "bwd")}
        self.iat = {d: _Acc() for d in ("all", "fwd", "bwd")}
        self.hdr_sum, self.hdr_max = 0.0, -math.inf
        self.t0 = self.t_last = None
        self.last_dir_t = [None, None]
        self.flags = [[0, 0, 0] for _ in FLAG_NAMES]   # all, fwd, bwd
        self.n_dir = [0, 0]
        self.init_win = [NAN, NAN]
        self.pos = {}

    def add(self, t, size, pay, d, flags, hdr, win):
        self.k += 1
        k, d = self.k, int(d)
        dn = "fwd" if d == 0 else "bwd"
        for f, v in (("size", size), ("pay", pay)):
            self.acc[f"{f}_all"].add(v)
            self.acc[f"{f}_{dn}"].add(v)
        self.hdr_sum += hdr
        self.hdr_max = max(self.hdr_max, hdr)
        gap = NAN
        if self.t_last is None:
            self.t0 = t
        else:
            gap = t - self.t_last
            self.iat["all"].add(gap)
        self.t_last = t
        if self.last_dir_t[d] is not None:
            self.iat[dn].add(t - self.last_dir_t[d])
        self.last_dir_t[d] = t
        fl = int(flags)
        for b in range(8):
            if fl >> b & 1:
                self.flags[b][0] += 1
                self.flags[b][1 + d] += 1
        if self.n_dir[d] == 0:
            self.init_win[d] = win if win >= 0 else NAN
        self.n_dir[d] += 1
        self.pos[k] = (size * (1.0 if d == 0 else -1.0), float(d), pay, gap, float(fl))

    def vector(self):
        k = self.k
        f = {"k": float(k), "proto": float(self.proto)}
        if self.dst_port is not None:
            f["dst_port"] = float(self.dst_port)
        f["n_fwd"], f["n_bwd"] = float(self.n_dir[0]), float(self.n_dir[1])
        f["fwd_frac"] = self.n_dir[0] / k
        for name, a in self.acc.items():
            a.out(f, name)
        f["hdr_all_mean"], f["hdr_all_max"] = self.hdr_sum / k, self.hdr_max
        dur = float(self.t_last - self.t0)
        f["duration_us"] = dur
        if k == 1:
            for s in ("sum", "mean", "std", "min", "max"):
                f["iat_all_" + s] = NAN
        else:
            self.iat["all"].out(f, "iat_all")
        self.iat["fwd"].out(f, "iat_fwd")
        self.iat["bwd"].out(f, "iat_bwd")
        if dur > 0:
            f["bytes_per_s"] = f["size_all_sum"] / dur * 1e6
            f["pkts_per_s"] = k / dur * 1e6
            f["pay_per_s"] = f["pay_all_sum"] / dur * 1e6
        else:
            f["bytes_per_s"] = f["pkts_per_s"] = f["pay_per_s"] = NAN
        f["bwd_fwd_bytes"] = f["size_bwd_sum"] / f["size_fwd_sum"] if f["size_fwd_sum"] > 0 else NAN
        f["bwd_fwd_pay"] = f["pay_bwd_sum"] / f["pay_fwd_sum"] if f["pay_fwd_sum"] > 0 else NAN
        for b, flag in enumerate(FLAG_NAMES):
            f[flag + "_all"], f[flag + "_fwd"], f[flag + "_bwd"] = (float(x) for x in self.flags[b])
        f["init_win_fwd"], f["init_win_bwd"] = self.init_win  # packet 1 defines "forward"
        for i in range(1, self.k_max + 1):
            p = self.pos.get(i)
            if p is None:
                p = (NAN, NAN, NAN, NAN, NAN)
            f[f"pos_size_{i}"], f[f"pos_dir_{i}"], f[f"pos_pay_{i}"], f[f"pos_iat_{i}"], f[f"pos_flags_{i}"] = p
        cols = self.columns[k] if isinstance(self.columns, dict) else self.columns
        return np.array([f[c] for c in cols], dtype=np.float32)
