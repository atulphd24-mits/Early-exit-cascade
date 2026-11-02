"""Mark every existing results CSV that holds timing numbers (latency, CPU, throughput, correlation
cost) but no timing_status as measured on the shared server: timing_status = provisional_shared,
CPU model recorded, load unknown (it was not logged at the time). Idempotent."""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.objectives import read_results, write_results  # noqa: E402
from src.eval.timing_env import provisional_columns  # noqa: E402

TIMING = re.compile(r"^lat_|_us$|_us_|throughput|cpu_us|cpu_seconds|wall_seconds")
done = 0
bases = {re.sub(r"\.(obj1|obj2|shared)\.csv$", ".csv", p) for p in glob.glob("results/**/*.csv", recursive=True)}
for base in sorted(bases):
    if "/timing/" in base:
        continue
    df = read_results(base, keep_objective=False)
    if base.endswith("replay_timing.csv"):
        if "timing_status" in set(df["metric"]):
            continue
        extra = [{"metric": k, "value": v} for k, v in provisional_columns().items()]
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
        write_results(df, base)
        done += 1
        continue
    if "timing_status" in df.columns or not any(TIMING.search(c) for c in df.columns):
        continue
    write_results(df.assign(**provisional_columns()), base)
    done += 1
print(f"tagged {done} tables as provisional_shared")
