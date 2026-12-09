"""
Redraw every figure from the saved results CSVs (no retraining, no rescoring).

  python scripts/make_figures.py --objective obj1|obj2|all

Figures go to results/figures/<objective>/<run>__<name>.{pdf,png}; each figure's objective is
registered in src/eval/objectives.FIGURES (Paper 4: obj1 = detection / false alarms;
obj2 = response time / early exit; shared = both folders).
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval import plots  # noqa: E402
from src.eval.objectives import read_results  # noqa: E402

ROOT = "results"


def _exists(path):
    return os.path.exists(path) or any(os.path.exists(path[:-4] + f".{o}.csv") for o in ("obj1", "obj2", "shared"))


def stage1_figures():
    from src.eval.stage1_eval import plot_stage1
    n = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "**", "stage1"), recursive=True)):
        res = {m: read_results(os.path.join(d, f"exits_{m}.csv")) for m in ("per_k", "single")
               if _exists(os.path.join(d, f"exits_{m}.csv"))}
        if res:
            plot_stage1(res, os.path.join(d, "figures"))
            n += 1
    return n


def stage2_figures():
    from src.eval.stage2_eval import _plot_per_family
    n = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "**", "stage2"), recursive=True)):
        p = os.path.join(d, "per_family_all_test.csv")
        if _exists(p):
            _plot_per_family(read_results(p, index_col="family"), os.path.join(d, "figures"))
            n += 1
    return n


def ties_figures():
    from src.eval.ties_eval import replot
    n = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "**", "ties"), recursive=True)):
        if _exists(os.path.join(d, "far_pooled.csv")):
            replot(os.path.dirname(d))
            n += 1
    return n


def m5_figures():
    """Every M5 summary: results/m5_summary (cic2017_main) and results/m5_summary_<exp> (e.g. the main model)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from aggregate_m5 import _figures
    n = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "m5_summary*"))):
        if not _exists(os.path.join(d, "overall.csv")):
            continue
        tab = read_results(os.path.join(d, "overall.csv")).set_index(["method", "alpha"])
        per_day = read_results(os.path.join(d, "per_day.csv")).set_index(["method", "alpha", "day"])
        _figures(tab, per_day, os.path.join(d, "figures"))
        n += 1
    return n


def ciciot_figures():
    """CIC-IoT-2023: detection at matched observed FAR, cascade (static pooled CRC, rolling) vs Guida et al."""
    p = os.path.join(ROOT, "ciciot2023", "report", "matched_far_curve.csv")
    if not _exists(p):
        return 0
    c = read_results(p)
    fig, ax = plots.plt.subplots(figsize=(4.6, 3.2))
    lines = [("cascade, static pooled CRC", "cascade_detection", "Cascade, static pooled CRC", "-"),
             ("cascade, rolling CRC (chained), full label feedback (upper bound)", "cascade_detection", "Cascade, rolling CRC (upper bound)", "--"),
             ("cascade, static pooled CRC", "Guida k=3: detection", "Guida k = 3", "-"),
             ("cascade, static pooled CRC", "Guida k=5: detection", "Guida k = 5", "-"),
             ("cascade, static pooled CRC", "Guida, k on validation (max detection): detection",
              "Guida, k on validation", "-")]
    for i, (cas, col, lab, ls) in enumerate(lines):
        g = c[c["cascade"] == cas].sort_values("cascade_far")
        ax.plot(g["cascade_far"], g[col], ls, color=plots.SERIES[i], marker=plots.MARKERS[i], markersize=3, lw=1.3,
                label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Observed FAR on test (matched)")
    ax.set_ylabel("Detection (attack flows, 5 seeds)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    plots.save(fig, os.path.join(ROOT, "ciciot2023", "report", "figures"), "ciciot_matched_far")
    return 1


def scaling_figures():
    """Core scaling: throughput and per-event P99 latency vs worker processes (one per physical core)."""
    p = os.path.join(ROOT, "core_scaling", "core_scaling_summary.csv")
    if not _exists(p):
        return 0
    s = read_results(p).sort_values("workers")
    fig, (a1, a2) = plots.plt.subplots(1, 2, figsize=(7.0, 2.8))
    w = s["workers"].to_numpy()
    a1.errorbar(w, s["throughput_flows_per_s_mean"] / 1e3, yerr=s["throughput_flows_per_s_std"] / 1e3,
                color=plots.SERIES[0], marker="o", lw=1.3, capsize=2, label="measured")
    a1.plot(w, w * s["throughput_flows_per_s_mean"].iloc[0] / 1e3, ":", color=plots.INK_2, lw=1, label="linear")
    a1.set_xlabel("Worker processes (physical cores)")
    a1.set_ylabel("Throughput (k flows / s)")
    a1.set_xticks(w)
    a1.legend(fontsize=7, frameon=False)
    a2.errorbar(w, s["packet_event_latency_p99_us_mean"], yerr=s["packet_event_latency_p99_us_std"],
                color=plots.SERIES[1], marker="s", lw=1.3, capsize=2, label="P99")
    a2.plot(w, s["packet_event_latency_mean_us_mean"], color=plots.SERIES[2], marker="^", lw=1.3, label="mean")
    a2.set_xlabel("Worker processes (physical cores)")
    a2.set_ylabel("Latency per packet event (us)")
    a2.set_xticks(w)
    a2.set_ylim(bottom=0)
    a2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    plots.save(fig, os.path.join(ROOT, "core_scaling", "figures"), "core_scaling")
    return 1


def m6_figures():
    """Every M6 summary: results/m6_summary (cic2017_main) and results/m6_summary_<exp> (e.g. the main model)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from aggregate_m6 import _figures
    n = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "m6_summary*"))):
        if _exists(os.path.join(d, "correlation.csv")):
            _figures(read_results(os.path.join(d, "correlation.csv")), os.path.join(d, "figures"))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["obj1", "obj2", "all"], default="all")
    args = ap.parse_args()
    plots.ACTIVE_OBJECTIVES = {"obj1", "obj2", "shared"} if args.objective == "all" else {args.objective, "shared"}
    counts = {f.__name__: f() for f in (stage1_figures, stage2_figures, ties_figures, m5_figures, m6_figures, ciciot_figures,
                                             scaling_figures)}
    print(f"[figures] objective={args.objective}: {counts}")
    for o in ("obj1", "obj2"):
        files = glob.glob(os.path.join(ROOT, "figures", o, "*.png"))
        print(f"  results/figures/{o}/: {len(files)} figures")


if __name__ == "__main__":
    main()
