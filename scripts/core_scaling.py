"""
Item 1, core scaling: the main cascade (cic2017_dedup_notiming_k2, seed 42) replayed on the CIC-IDS2017 test split,
sharded by a hash of the 5-tuple over N worker processes (N = 1, 4, 12), each pinned to its own physical core
(one hyperthread per core, the sibling left idle), LightGBM / torch with one thread inside each worker, 3 repeats.

Each worker runs the exact event loop of src/cascade/replay.py (union-bound decision at alpha = timing.replay_alpha,
the same pre-drawn uniforms) on its shard: per packet the flow's running features are updated, Stage 1 scores
them and the conformal rule decides; flows still waiting get a Stage 2 event at their detected end. Workers start
together (barrier) and time on CLOCK_MONOTONIC; throughput = flows (packet events) / (last worker end - first
worker start). Latency per packet event = per-event time (features + model + decision) on its core.
Scaling efficiency = throughput(N) / (N * throughput(1)), with throughput(1) the mean over its repeats.

Setup (loading, batch scores, references, per-flow arrays) is done once in the parent and shared with the forked
workers copy-on-write; it is not timed. Decisions are checked against the vectorised rule (agreement).
CPU model, load (sampled every 2 s), commit hash and the pinning are recorded per run.

  python scripts/core_scaling.py [--workers 1 4 12] [--repeats 3] [--max-flows N (smoke)]

Writes results/core_scaling/{core_scaling_runs,core_scaling_summary}.csv (obj2).
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"           # before numpy / lightgbm / torch load
os.environ["MKL_NUM_THREADS"] = "1"

import argparse  # noqa: E402
import heapq  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cascade.incremental import FlowFeatures  # noqa: E402
from src.cascade.replay import _pval  # noqa: E402
from src.config import data_dir, load_config  # noqa: E402
from src.conformal.allocation import allocate  # noqa: E402
from src.conformal.crc import cascade_decide  # noqa: E402
from src.data.ambiguous import drop_ambiguous  # noqa: E402
from src.eval.m5_eval import build_scores  # noqa: E402
from src.eval.objectives import write_results  # noqa: E402
from src.eval.stage2_eval import load_all  # noqa: E402
from src.eval.timing_env import LoadMonitor  # noqa: E402
from src.models.stage1_lgbm import PrefixData, Stage1  # noqa: E402
from src.models.stage2_hybrid import Stage2, stage2_features  # noqa: E402

CONFIG, SEED = "configs/cic2017_dedup_notiming_k2.yaml", 42
FIELDS = ("t", "size", "pay", "dir", "flags", "hdr", "win")
G = {}                                         # set in the parent before fork, read by the workers


def physical_core_cpus():
    """One logical CPU per physical core (the lowest-numbered hyperthread), in core order."""
    cpus = set()
    for c in sorted(os.sched_getaffinity(0)):
        sib = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
        first = int(sib.replace("-", ",").split(",")[0])
        cpus.add(first)
    return sorted(cpus)


def setup(max_flows=None):
    cfg = load_config(CONFIG)
    cfg["seed"], cfg["name"] = SEED, f"{cfg['name']}/seed{SEED}"
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    fc, cc = cfg["flows"], cfg["conformal"]
    k_max, share = fc["k_max"], cc["alpha_stage2_share"]
    alpha = cfg["timing"]["replay_alpha"]
    fset = cfg["features"].get("set", "all")
    split = load_all(cfg)
    # source port for the 5-tuple, in load_all's test order
    m = drop_ambiguous(pd.read_parquet(os.path.join(data_dir(cfg), "flows_labelled.parquet"),
                                       columns=["split", "src_port"] + (["ambiguous"] if "ambiguous" in
                                                                        split["test"].columns else [])), cfg)
    src_port = m.loc[m["split"] == "test", "src_port"].to_numpy()
    assert len(src_port) == len(split["test"])
    if max_flows:
        split["test"] = split["test"].iloc[:max_flows].reset_index(drop=True)
        src_port = src_port[:max_flows]
    s1 = Stage1.load(os.path.join(res, "stage1", "models", "per_k"))
    s2 = Stage2.load(os.path.join(res, "stage2", "model"), score=cfg["stage2"].get("score", "fused"))
    sc = build_scores(cfg, s1, s2, split)
    cal, test = sc["calib"], sc["test"]
    d_k, _ = allocate(cc["delta"], k_max, cc["allocation"], 0.0)
    ben, att = cal["y"] == 0, cal["y"] == 1
    n = len(test["y"])
    rng = np.random.default_rng(SEED * 1000 + 900)       # the uniforms of src/cascade/replay.py
    U, Ua, U2 = rng.random((n, k_max)), rng.random((n, k_max)), rng.random(n)
    g = {"k_max": k_max, "alpha": alpha, "w": np.full(k_max, (1 - share) / k_max), "w2": share, "d_k": d_k,
         "ref_b": [np.sort(cal["S"][ben & ~np.isnan(cal["S"][:, k]), k]) for k in range(k_max)],
         "ref_a": [np.sort(1 - cal["S"][att & ~np.isnan(cal["S"][:, k]), k]) for k in range(k_max)],
         "ref2": np.sort(cal["fused"][ben]), "U": U, "Ua": Ua, "U2": U2, "s1": s1, "s2": s2, "test": test}
    # vectorised decisions with the same uniforms (agreement check)
    P = np.full((n, k_max), np.nan)
    Dm = np.zeros((n, k_max), bool)
    for k in range(k_max):
        mk = ~np.isnan(test["S"][:, k])
        P[mk, k] = _pval(g["ref_b"][k], test["S"][mk, k], U[mk, k])
        Dm[mk, k] = _pval(g["ref_a"][k], 1 - test["S"][mk, k], Ua[mk, k]) <= d_k[k + 1]
    p2 = _pval(g["ref2"], test["fused"], U2)
    g["v_alert"], g["v_stage"], _ = cascade_decide(P, Dm, test["n_reach"], g["w"], alpha, p2, g["w2"])
    df = split["test"]
    g["arr"] = PrefixData(df, k_max, cfg["features"]["use_dst_port"], cfg["features"].get("drop", []), fset).arrays
    g["cols"] = {k: s1.booster(k).feature_name() for k in range(1, k_max + 1)}
    g["proto"] = df["proto"].to_numpy()
    g["X2"] = stage2_features(df, fset).to_numpy(np.float32)
    g["end_delay"] = np.select([np.isin(test["end"], ["fin", "rst"]), test["end"] == "idle"],
                               [int(fc["post_close_grace_s"] * 1e6), int(fc["idle_timeout_s"] * 1e6)], 0)
    key = (df["src_ip"].astype(str) + "|" + df["dst_ip"].astype(str) + "|" + pd.Series(src_port).astype(str) + "|"
           + df["dst_port"].astype(str) + "|" + df["proto"].astype(str))
    g["hash"] = np.array([zlib.crc32(s.encode()) for s in key], np.uint64)
    return g


def replay_shard(rows):
    """The event loop of src/cascade/replay.py over the flows `rows`; returns decisions and per-event times (ns)."""
    k_max, alpha, w, w2, d_k = G["k_max"], G["alpha"], G["w"], G["w2"], G["d_k"]
    ref_b, ref_a, ref2, U, Ua, U2 = G["ref_b"], G["ref_a"], G["ref2"], G["U"], G["Ua"], G["U2"]
    s1, s2, test, arr, cols, proto, X2 = G["s1"], G["s2"], G["test"], G["arr"], G["cols"], G["proto"], G["X2"]
    end_delay = G["end_delay"]
    heap = [(int(test["first"][i]), 0, int(i), 1) for i in rows]
    heapq.heapify(heap)
    state, alert, stage = {}, {}, {}
    ev1, ev2 = [], []
    while heap:
        t_us, kind, i, k = heapq.heappop(heap)
        if kind == 0:
            t0 = time.perf_counter_ns()
            st = state.get(i)
            if st is None:
                st = state[i] = FlowFeatures(cols, proto[i], k_max)
            st.add(*(arr[f][i, k - 1] for f in FIELDS))
            x = st.vector()[None, :]
            s = s1.predict(k, x, num_threads=1)[0]
            p = _pval(ref_b[k - 1], np.array([s]), U[i:i + 1, k - 1])[0]
            dis = _pval(ref_a[k - 1], np.array([1 - s]), Ua[i:i + 1, k - 1])[0] <= d_k[k]
            if p <= alpha * w[k - 1]:
                decided, al = True, True
            elif dis:
                decided, al = True, False
            else:
                decided, al = False, False
            ev1.append(time.perf_counter_ns() - t0)
            if decided:
                alert[i], stage[i] = al, 1
                state.pop(i, None)
            elif k < test["n_reach"][i]:
                heapq.heappush(heap, (int(test["first"][i] + test["t"][i, k]), 0, i, k + 1))
            else:
                heapq.heappush(heap, (int(test["last"][i] + end_delay[i]), 1, i, k))
        else:
            state.pop(i, None)
            t0 = time.perf_counter_ns()
            sc2 = s2.score(X2[i:i + 1], num_threads=1)[0]
            al = _pval(ref2, np.array([sc2]), U2[i:i + 1])[0] <= alpha * w2
            ev2.append(time.perf_counter_ns() - t0)
            alert[i], stage[i] = al, 2
    return alert, stage, np.array(ev1, np.int64), np.array(ev2, np.int64)


def worker(shard, n_shards, cpu, barrier, q):
    os.sched_setaffinity(0, {cpu})
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    rows = np.flatnonzero(G["hash"] % np.uint64(n_shards) == shard)
    barrier.wait()
    t0 = time.monotonic()
    alert, stage, ev1, ev2 = replay_shard(rows)
    t1 = time.monotonic()
    q.put({"shard": shard, "cpu": cpu, "start": t0, "end": t1, "flows": len(rows), "alert": alert, "stage": stage,
           "ev1": ev1, "ev2": ev2})


def run(n_workers, cpus):
    ctx = mp.get_context("fork")
    barrier, q = ctx.Barrier(n_workers), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(s, n_workers, cpus[s], barrier, q)) for s in range(n_workers)]
    with LoadMonitor(idle_load=float("inf")) as mon:
        for p in procs:
            p.start()
        out = [q.get() for _ in procs]
        for p in procs:
            p.join()
    assert all(p.exitcode == 0 for p in procs)
    wall = max(o["end"] for o in out) - min(o["start"] for o in out)
    alert = {i: a for o in out for i, a in o["alert"].items()}
    stage = {i: s for o in out for i, s in o["stage"].items()}
    idx = np.fromiter(alert, int)
    agree = float(np.mean((np.fromiter(alert.values(), bool) == G["v_alert"][idx])
                          & (np.fromiter((stage[i] for i in idx), int) == G["v_stage"][idx])))
    ev1 = np.concatenate([o["ev1"] for o in out]) / 1e3
    ev2 = np.concatenate([o["ev2"] for o in out]) / 1e3
    flows = sum(o["flows"] for o in out)
    shard_walls = [o["end"] - o["start"] for o in out]
    mc = mon.columns()
    return {"workers": n_workers, "cpus": " ".join(map(str, cpus[:n_workers])), "flows": flows,
            "packet_events": len(ev1), "stage2_events": len(ev2), "wall_seconds": wall,
            "throughput_flows_per_s": flows / wall, "throughput_packet_events_per_s": len(ev1) / wall,
            "packet_event_latency_mean_us": ev1.mean(), "packet_event_latency_p99_us": np.percentile(ev1, 99),
            "stage2_event_latency_mean_us": ev2.mean() if len(ev2) else np.nan,
            "stage2_event_latency_p99_us": np.percentile(ev2, 99) if len(ev2) else np.nan,
            "shard_flows_min": min(o["flows"] for o in out), "shard_flows_max": max(o["flows"] for o in out),
            "shard_wall_min_s": min(shard_walls), "shard_wall_max_s": max(shard_walls),
            "agreement_with_vectorised": agree,
            **{c: mc[c] for c in ("git_commit", "cpu_model", "n_cpus", "n_physical_cores", "cpu_governor",
                                  "load_avg_1min_start", "load_avg_1min_end", "load_avg_1min_max", "timing_run_s")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 4, 12])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-flows", type=int, help="smoke runs only")
    ap.add_argument("--out", default="results/core_scaling")
    a = ap.parse_args()
    cpus = physical_core_cpus()
    assert max(a.workers) <= len(cpus), f"only {len(cpus)} physical cores"
    t = time.time()
    G.update(setup(a.max_flows))
    print(f"[scaling] setup {time.time() - t:.0f} s, {len(G['hash']):,} test flows, physical-core CPUs {cpus}",
          flush=True)
    rows = []
    for r in range(a.repeats):
        for n in a.workers:
            row = {"repeat": r + 1, **run(n, cpus)}
            rows.append(row)
            print(f"[scaling] repeat {r + 1} workers {n}: {row['throughput_flows_per_s']:,.0f} flows/s, "
                  f"{row['throughput_packet_events_per_s']:,.0f} events/s, mean {row['packet_event_latency_mean_us']:.0f}"
                  f" us, p99 {row['packet_event_latency_p99_us']:.0f} us, agreement {row['agreement_with_vectorised']:.4f}, "
                  f"load max {row['load_avg_1min_max']}", flush=True)
    runs = pd.DataFrame(rows)
    base1 = runs.loc[runs["workers"] == 1, "throughput_flows_per_s"].mean() if (runs["workers"] == 1).any() else np.nan
    runs["scaling_efficiency"] = runs["throughput_flows_per_s"] / (runs["workers"] * base1)
    num = ["throughput_flows_per_s", "throughput_packet_events_per_s", "packet_event_latency_mean_us",
           "packet_event_latency_p99_us", "stage2_event_latency_mean_us", "stage2_event_latency_p99_us",
           "wall_seconds", "scaling_efficiency", "load_avg_1min_max"]
    summ = runs.groupby("workers")[num].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reset_index()
    for c in ("git_commit", "cpu_model", "cpus", "flows", "packet_events"):
        summ[c] = runs.groupby("workers")[c].first().to_numpy()
    if not a.max_flows:
        write_results(runs, os.path.join(a.out, "core_scaling_runs.csv"))
        write_results(summ, os.path.join(a.out, "core_scaling_summary.csv"))
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
