"""
Tables T13 and T14 of results/paper4 from the outputs of fixed_k_lgbm_cic.py, fixed_k_lgbm_ciciot.py and
cpu_vs_full_flow.py (results/fixed_k_lgbm/).

  python scripts/fixed_k_lgbm_tables.py
"""
import os
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN, TAB = "results/fixed_k_lgbm", "results/paper4/tables"
NAME = {"cascade crc": "Cascade, static CRC", "cascade, static pooled CRC": "Cascade, static CRC", "RF k=3": "Fixed-k RF, k = 3",
        "Guida k=3": "Fixed-k RF, k = 3", "RF val max": "Fixed-k RF, k on validation (max detection)",
        "Guida, k on validation (max detection)": "Fixed-k RF, k on validation (max detection)",
        "LGBM val max": "Fixed-k LightGBM, k on validation (max detection)",
        "LGBM val smallest": "Fixed-k LightGBM, k on validation (smallest k)",
        "LGBM oracle": "Fixed-k LightGBM, oracle k (upper bound)"}


def nm(s):
    return NAME.get(s, s.replace("LGBM k=", "Fixed-k LightGBM, k = ") if isinstance(s, str) else s)


boot, byk, cur = [], [], []
for f, ds in (("cic", "CIC-IDS2017"), ("iot", "CIC-IoT-2023")):
    b = pd.read_csv(f"{IN}/{f}_boot.csv")
    if f == "iot":
        b["ref"] = b["ref"].replace("cascade", "cascade, static pooled CRC")
    b["ref"], b["cmp"] = b["ref"].map(nm), b["cmp"].map(nm)
    boot.append(b.assign(dataset=ds))
    k = pd.read_csv(f"{IN}/{f}_by_k.csv").groupby(["alpha", "k"])[["val", "test", "far"]].mean().reset_index()
    byk.append(k.rename(columns={"val": "detection_validation", "test": "detection_test"}).assign(dataset=ds))
    c = pd.read_csv(f"{IN}/{f}_curve.csv")
    cur.append(c.rename(columns={n: nm(n) for n in c}).assign(dataset=ds))
b = pd.concat(boot)
b = b.rename(columns={"kind": "row", "ref": "method", "cmp": "minus", "lo": "ci95_low", "hi": "ci95_high"})
b[["dataset", "row", "alpha", "method", "minus", "metric", "value", "ci95_low", "ci95_high"]].to_csv(
    f"{TAB}/T13a_fixed_k_lightgbm.csv", index=False, float_format="%.6g")
k = pd.concat(byk)
k[["dataset", "alpha", "k", "detection_validation", "detection_test", "far"]].to_csv(f"{TAB}/T13b_fixed_k_lightgbm_by_k.csv", index=False,
                                                                                   float_format="%.6g")
c = pd.concat(cur)
c[["dataset"] + [x for x in c if x != "dataset"]].to_csv(f"{TAB}/T13c_matched_far_lightgbm.csv", index=False, float_format="%.6g")
u = pd.read_csv(f"{IN}/cpu.csv")
u["cascade_over_full_flow"] = u["cascade_us"] / u["ff_total_us"]
u = u.rename(columns={"casc_events": "cascade_packets_scored_per_flow", "casc_s2": "cascade_stage2_share", "ff_total_us": "full_flow_us",
                      "ff_update_us": "full_flow_update_us", "ff_beyond20_us": "full_flow_update_beyond_packet_20_us",
                      "ff_readout_us": "full_flow_readout_us", "ff_model_us": "full_flow_model_us", "late_pkt_us": "update_per_packet_us",
                      "fixed3_us": "fixed_k3_lightgbm_us", "npk_mean": "packets_per_flow_mean", "npk_median": "packets_per_flow_median"})
u = u.drop(columns=["agree", "det", "load"])
m = u.drop(columns="seed").mean()
m["cascade_over_full_flow"] = m["cascade_us"] / m["full_flow_us"]
pd.concat([u.astype({"seed": str}), pd.DataFrame([{"seed": "mean", **m}])]).to_csv(f"{TAB}/T14_cpu_cost.csv", index=False, float_format="%.6g")
print("T13a, T13b, T13c, T14 written")
