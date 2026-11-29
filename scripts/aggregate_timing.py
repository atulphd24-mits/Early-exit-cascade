"""Idle-server timing across seeds (results/<exp>/seed*/timing): mean +/- std, with the CPU model and
the load range recorded. Writes results/timing_summary/*.csv. Rows from runs that were not idle are
kept but flagged (timing_status)."""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402

ENV = ["machine_label", "git_commit", "cpu_model", "n_cpus", "n_physical_cores", "cpu_max_mhz", "cpu_governor", "ram_gb", "os_kernel",
       "python", "lightgbm", "numpy", "torch", "torch_threads", "omp_num_threads", "cpu_affinity", "timing_status",
       "load_avg_1min_start", "load_avg_1min_end", "load_avg_1min_max", "timing_run_s"]


def collect(exp, name):
    out = []
    for d in sorted(glob.glob(os.path.join("results", exp, "seed*", "timing"))):
        seed = int(d.split("seed")[1].split(os.sep)[0])
        p = os.path.join(d, f"{name}.csv")
        if os.path.exists(p) or any(os.path.exists(p[:-4] + f".{o}.csv") for o in ("obj1", "obj2", "shared")):
            out.append(read_results(p).assign(seed=seed))
    return pd.concat(out) if out else None


def one_machine(df, what):
    """Latency is only comparable on one stated machine: refuse to average across machines."""
    cols = [c for c in ("machine_label", "cpu_model", "git_commit") if c in df.columns]
    found = df[cols].drop_duplicates()
    if len(found) > 1:
        raise ValueError(f"{what}: timing rows from more than one machine or code version, move the others away first:\n{found}")
    return df


def summarise(df, keys, metrics):
    agg = df.groupby(keys)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys)["seed"].nunique()
    agg["n_idle_runs"] = df.groupby(keys)["timing_status"].apply(lambda s: int((s == "idle").sum()))
    for c in ("machine_label", "cpu_model", "n_physical_cores", "cpu_governor"):
        if c in df.columns:
            agg[c] = df[c].iloc[0]
    agg["load_avg_1min_max_over_runs"] = df.groupby(keys)["load_avg_1min_max"].max()
    return agg


def main(exp="cic2017_main"):
    # cic2017_main keeps results/timing_summary/; any other experiment gets results/timing_summary_<exp>/
    out = os.path.join("results", "timing_summary" if exp == "cic2017_main" else f"timing_summary_{exp}")
    os.makedirs(out, exist_ok=True)
    r = collect(exp, "replay_timing")
    if r is not None:
        one_machine(r[r["metric"].isin(["machine_label", "cpu_model", "git_commit"])].pivot_table(
            index="seed", columns="metric", values="value", aggfunc="first"), "replay_timing")
        wide = r.pivot_table(index="seed", columns="metric", values="value", aggfunc="first")
        num = wide.drop(columns=[c for c in ENV if c in wide.columns]).apply(pd.to_numeric, errors="coerce")
        s = pd.DataFrame({"mean": num.mean(), "std": num.std()})
        s["cpu_model"] = wide["cpu_model"].iloc[0]
        s["n_idle_runs"] = int((wide["timing_status"] == "idle").sum())
        s["load_avg_1min_max_over_runs"] = pd.to_numeric(wide["load_avg_1min_max"]).max()
        write_results(s.rename_axis("metric"), os.path.join(out, "replay_timing.csv"), index=True)
        print(s.loc[[m for m in ("stage1_event_mean_us", "stage1_event_p99_us", "stage2_event_mean_us",
                                 "stage2_event_p99_us", "throughput_flows_per_s") if m in s.index]].round(1).to_string())
    for name, keys, metrics in (("model_latency", ["model", "k"], ["lat_mean_us", "lat_p99_us"]),
                                ("baseline_cpu", ["baseline", "variant", "alpha"],
                                 ["cpu_us_per_flow_mean", "cpu_us_per_flow_p99", "throughput_flows_per_s"]),
                                ("correlation", ["method", "alpha", "key", "window_s"], ["correlation_us_per_alert"])):
        df = collect(exp, name)
        if df is None:
            continue
        one_machine(df, name)
        df[keys] = df[keys].fillna(-1)
        agg = summarise(df, keys, metrics)
        write_results(agg, os.path.join(out, f"{name}.csv"), index=True)
        print(agg.round(2).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
