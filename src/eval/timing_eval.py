"""
Timing-only re-measurement (run on an idle server; see scripts/run_timing_when_idle.sh).

Nothing is retrained or rescored for accuracy; this stage only re-measures, on one thread:
  replay_timing.csv   streaming replay of the whole test set: Stage 1 per-packet latency (mean / P99),
                      Stage 2 latency, throughput (flows/s)
  model_latency.csv   single-flow model calls: Stage 1 at k = 1, 5, 10, 20; Stage 2 parts
  baseline_cpu.csv    Milestone 7 CPU per flow and throughput for the cascade and every baseline
  correlation.csv     Milestone 6 correlation cost per alert
Every row carries cpu_model, n_cpus, the 1-minute load at start / end / maximum during the run and
timing_status ("idle" only if the load stayed below timing.idle_load throughout).
"""

import os
import time

import numpy as np
import pandas as pd

from src.baselines.simple import fixed_k_scores
from src.cascade.replay import run_replay
from src.correlation.dedup import StreamingCorrelator
from src.eval.m5_eval import build_context, decide, lambdas
from src.eval.m7_eval import cascade_cpu, fixed_k_cpu, full_flow_cpu, micro_costs
from src.eval.objectives import write_results
from src.eval.stage1_eval import latency_us
from src.eval.stage2_eval import latency as stage2_latency
from src.eval.timing_env import LoadMonitor
from src.models.stage1_lgbm import PrefixData
from src.models.stage2_hybrid import stage2_features


def run_timing(cfg, log=print):
    res = os.path.join(cfg["paths"]["results"], cfg["name"])
    out = os.path.join(res, "timing")
    os.makedirs(out, exist_ok=True)
    tc, fc = cfg["timing"], cfg["features"]
    with LoadMonitor(idle_load=tc["idle_load"]) as mon:
        replay = run_replay(cfg, alpha=tc["replay_alpha"], log=lambda *_: None, write=False)
        ctx = build_context(cfg, lambda *_: None)
        split, s1, s2, test = ctx["split"], ctx["s1"], ctx["s2"], ctx["test"]
        fset = fc.get("set", "all")
        pdat = PrefixData(split["test"], cfg["flows"]["k_max"], fc["use_dst_port"], fc.get("drop", []), fset)

        lat_rows = []
        for k in (1, 5, 10, 20):
            X, _ = pdat.at(k)
            mean, p99 = latency_us(s1, X, k, n=tc["n_latency"], seed=cfg["seed"])
            lat_rows.append({"model": "stage1_lgbm", "k": k, "lat_mean_us": mean, "lat_p99_us": p99})
        s2l = stage2_latency(s2, stage2_features(split["test"], fset), n=tc["n_latency"])
        for part in ("lgbm", "ae", "total"):
            lat_rows.append({"model": f"stage2_{part}", "k": np.nan, "lat_mean_us": s2l[f"lat_{part}_mean_us"],
                             "lat_p99_us": s2l[f"lat_{part}_p99_us"]})

        cost = micro_costs(ctx, cfg, n=tc["n_cost_flows"], seed=cfg["seed"])
        n_pk = split["test"]["n_pkts"].to_numpy()
        cpu_rows, corr_rows = [], []
        for alpha in tc["alphas"]:
            lam_by, _ = lambdas(ctx, alpha)
            for method in ("union", "crc", "crc_rolling", "crc_weighted"):
                alert, stage, exit_k, t_dec = decide(ctx, method, lam_by[method])
                cpu = cascade_cpu(cost, stage, exit_k)
                cpu_rows.append({"baseline": "cascade", "variant": method, "alpha": alpha,
                                 "cpu_us_per_flow_mean": cpu.mean(), "cpu_us_per_flow_p99": np.percentile(cpu, 99),
                                 "throughput_flows_per_s": 1e6 / cpu.mean()})
                if method == "crc_weighted":   # correlation cost on this method's alerts, primary key
                    a = np.flatnonzero(alert)
                    key = (split["test"]["src_ip"].astype(str).to_numpy()[a] + "|" +
                           split["test"]["dst_ip"].astype(str).to_numpy()[a])
                    order = np.argsort(t_dec[a], kind="stable")
                    ts, ks = t_dec[a][order].tolist(), key[order].tolist()
                    for w_s in cfg["m6"]["windows_s"]:
                        sc = StreamingCorrelator(int(w_s * 1e6))
                        t0 = time.perf_counter_ns()
                        for tj, kj in zip(ts, ks):
                            sc.add(tj, kj)
                        corr_rows.append({"method": method, "alpha": alpha, "key": "src_dst", "window_s": w_s,
                                          "n_alerts": len(a),
                                          "correlation_us_per_alert": (time.perf_counter_ns() - t0) / 1e3 / max(len(a), 1)})
            for k in cfg["m7"]["fixed_k"]:
                _, kk = fixed_k_scores(test, k)
                cpu = fixed_k_cpu(cost, kk)
                cpu_rows.append({"baseline": "fixed_k", "variant": f"k={k}", "alpha": alpha,
                                 "cpu_us_per_flow_mean": cpu.mean(), "cpu_us_per_flow_p99": np.percentile(cpu, 99),
                                 "throughput_flows_per_s": 1e6 / cpu.mean()})
        for name, us in (("full_flow_lgbm", cost["full_flow_lgbm_us"]), ("stage2_alone", cost["stage2_us"])):
            cpu = full_flow_cpu(cost, n_pk, us)
            cpu_rows.append({"baseline": name, "variant": "-", "alpha": np.nan, "cpu_us_per_flow_mean": cpu.mean(),
                             "cpu_us_per_flow_p99": np.percentile(cpu, 99), "throughput_flows_per_s": 1e6 / cpu.mean()})
        cpu_rows.append({"baseline": "parts", "variant": "feature_update_per_packet_us", "alpha": np.nan,
                         "cpu_us_per_flow_mean": cost["add_us"], "cpu_us_per_flow_p99": np.nan,
                         "throughput_flows_per_s": np.nan})

    env = mon.columns()
    replay_s = pd.Series({**{k: v for k, v in replay.items() if not isinstance(v, str)}, **env}).rename("value").to_frame()
    write_results(replay_s, os.path.join(out, "replay_timing.csv"), index=True, index_label="metric")
    for name, rows in (("model_latency", lat_rows), ("baseline_cpu", cpu_rows), ("correlation", corr_rows)):
        write_results(pd.DataFrame(rows).assign(**env), os.path.join(out, f"{name}.csv"))
    log(f"[timing] {env}")
    log(f"[timing] replay: Stage 1 {replay['stage1_event_mean_us']:.1f} us mean / "
        f"{replay['stage1_event_p99_us']:.1f} us P99 per packet, {replay['throughput_flows_per_s']:.0f} flows/s")
    return env
