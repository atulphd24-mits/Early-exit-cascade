"""Shared figure style (from soc_framework/make_figures.py). Palette validated with the dataviz
validator: slots pass CVD and normal-vision separation; aqua is below 3:1 contrast, so every
series also carries a marker and a direct label, and each figure has a CSV table beside it."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # blue, orange, aqua, yellow, magenta, green: fixed order
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, INK_2, GRID = "#1f1f1e", "#5f5e5a", "#e4e3dd"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


# objectives drawn in this process (scripts/make_figures.py --objective narrows it)
ACTIVE_OBJECTIVES = {"obj1", "obj2", "shared"}


def _run_tag(out_dir):
    """results/cic2017_main/seed42/stage1/figures -> ("results", "cic2017_main_seed42_stage1")."""
    parts = os.path.abspath(out_dir).split(os.sep)
    i = len(parts) - 1 - parts[::-1].index("results") if "results" in parts else None
    if i is None:
        return os.path.abspath(out_dir), "run"
    tail = [x for x in parts[i + 1:] if x != "figures"]
    return os.sep.join(parts[:i + 1]), "_".join(tail) or "results"


def save(fig, out_dir, name, objective=None):
    """Save a figure as results/figures/<objective>/<run>__<name>.{pdf,png}; the objective comes
    from src/eval/objectives.FIGURES unless given ("shared" goes to both obj1 and obj2)."""
    from src.eval.objectives import figure_objective
    obj = objective or figure_objective(name)
    if obj not in ACTIVE_OBJECTIVES:
        plt.close(fig)
        return []
    root, run = _run_tag(out_dir)
    written = []
    for o in (["obj1", "obj2"] if obj == "shared" else [obj]):
        d = os.path.join(root, "figures", o)
        os.makedirs(d, exist_ok=True)
        for ext in ("pdf", "png"):
            path = os.path.join(d, f"{run}__{name}.{ext}")
            fig.savefig(path, dpi=300)
            written.append(path)
    plt.close(fig)
    return written


def label_end(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
