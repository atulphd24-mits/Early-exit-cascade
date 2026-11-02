"""
Redraw every figure from the saved results CSVs (no retraining, no rescoring).

  python scripts/make_figures.py --objective obj1|obj2|all

Figures go to results/figures/<objective>/<run>__<name>.{pdf,png}; each figure's objective is
registered in src/eval/objectives.FIGURES (obj1 = Paper 2, detection / false alarms;
obj2 = Paper 3, response time / early exit; shared = both folders).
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
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from aggregate_m5 import _figures
    d = os.path.join(ROOT, "m5_summary")
    if not _exists(os.path.join(d, "overall.csv")):
        return 0
    tab = read_results(os.path.join(d, "overall.csv")).set_index(["method", "alpha"])
    per_day = read_results(os.path.join(d, "per_day.csv")).set_index(["method", "alpha", "day"])
    _figures(tab, per_day, os.path.join(d, "figures"))
    return 1


def m6_figures():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from aggregate_m6 import _figures
    d = os.path.join(ROOT, "m6_summary")
    if not _exists(os.path.join(d, "correlation.csv")):
        return 0
    _figures(read_results(os.path.join(d, "correlation.csv")), os.path.join(d, "figures"))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["obj1", "obj2", "all"], default="all")
    args = ap.parse_args()
    plots.ACTIVE_OBJECTIVES = {"obj1", "obj2", "shared"} if args.objective == "all" else {args.objective, "shared"}
    counts = {f.__name__: f() for f in (stage1_figures, stage2_figures, ties_figures, m5_figures, m6_figures)}
    print(f"[figures] objective={args.objective}: {counts}")
    for o in ("obj1", "obj2"):
        files = glob.glob(os.path.join(ROOT, "figures", o, "*.png"))
        print(f"  results/figures/{o}/: {len(files)} figures")


if __name__ == "__main__":
    main()
