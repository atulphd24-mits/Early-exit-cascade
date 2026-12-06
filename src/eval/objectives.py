"""
Objective tagging of results. The codebase feeds one paper (Paper 4) with two objectives; the tags
organise its sections.

  obj1   Paper 4, objective 1 - detection accuracy and false alarms: detection rate, precision, F1, MCC, FPR,
         false alarms per 10k benign, observed FAR vs alpha (and the conformal thresholds /
         lambda that control it), leave-one-attack-out and cross-dataset accuracy.
  obj2   Paper 4, objective 2 - response time: time-to-detect, packets used, latency, throughput, fraction of
         flows exiting at Stage 1 (escalation), early-exit decision shares, delay-vs-FAR frontier.
  shared reported in both: alert reduction ratio; data-description tables (sanity reports).

Every column of a results table is a metric of one objective or a context/key column
(method, alpha, day, family, k, seed, counts, ...). write_results() adds an `objective`
column: a table whose metrics all share one objective keeps its file name; a table mixing
objectives is split into <name>.obj1.csv / <name>.obj2.csv / <name>.shared.csv, each holding the
context columns plus that objective's metrics. read_results() merges the parts back, so the
pipeline can keep reading "<name>.csv". Tables with one metric per ROW (transposed summaries)
are tagged row by row.
"""

import fnmatch
import glob
import os
import re

import pandas as pd

OBJECTIVES = ("obj1", "obj2", "shared")

# first matching rule wins; anything unmatched is context
_RULES = [
    ("obj1", r"false_incident|false_alerts_per_day|type_acc|type_macro_f1|fallback|matched"),
    ("shared", r"alert_reduction|reduction_ratio|compression|incident"),
    ("context", r"^(n|n_.*|.*_n|n_seeds|alpha|alpha_k|delta|delta_k|k|seed|experiment|run|method|mode|day|family|"
                r"held_out|subset|score|calibrated_on|case|set|stage|first|last|window_start_us|n_available|"
                r"minutes|grace_s|flows|flows_parsed|test_flows|labelled_rate|residual_fragments|fragments_excluded|"
                r"attack_frac|test_attack_frac|calib_attack_frac|load_avg.*|.*_note|index|metric|episodes|"
                r"split|y|total|dropped_embargo|train|val|calib|test|all|share_of_family|key|window_s|operating_point|"
                r"target_false_alerts_per_day|target_source|baseline|variant|cpu_model|n_cpus|timing_status|timing_run_s|"
                r"measured_on|n_held_out|score_name|pairing|reference|comparator|n_pairs|note|target_alpha|"
                r"holds_target_every_seed_day)$"),
    ("obj2", r"^lat_|_us$|latency|throughput|cpu_seconds|cpu_us|wall_seconds|ttd|time_to_detect|packets|exit_k|"
             r"escalat|exit_stage1|stage1_by_k|wait_|dismiss_benign|alert_attack|_events$|agreement|frontier|"
             r"^\d+$"),
    ("obj1", r"far|fpr|false_alarm|detection|detected|^dr$|_dr$|precision|^f1|_f1|mcc|roc_auc|pr_auc|miss|"
             r"lambda|crc_|t_alert|t_dismiss|threshold|exceed|_q99|_q999|benign_at|benign_ge|distinct_scores|"
             r"^alerts$|^(lgbm|autoencoder|fused)$|^stage2_alone|^(tp|fp|fn|tn)$"),
]
_COMPILED = [(obj, re.compile(rx)) for obj, rx in _RULES]

# whole-file objectives (file-name glob, objective)
_WHOLE_FILE = [
    ("*/sanity/*", "shared"),
    ("per_family_by_k*.csv", "obj2"),        # columns are k: detection by packet k
    ("lambda_trace*.csv", "obj1"),
    ("*/core_scaling/*", "obj2"),             # sharded replay: throughput / latency vs worker processes
    ("*/importance/*", "obj1"),               # Stage 1 feature importance (gain, SHAP)
    ("far_curve*.csv", "obj1"),               # detection vs observed false alerts/day (matched-FAR comparison)
    ("*/m5_summary/matched_far*", "obj1"),
    ("*/ties/*", "obj1"),                     # FAR vs alpha per tie mode
    ("*/m5_summary/per_family*", "obj1"),     # detection mean / std per family
    ("*/m5_summary/per_day*", "obj1"),
    ("*/m5_summary/worst_day*", "obj1"),
    ("*/m8_summary/heuristic*", "obj1"),       # heuristic stress test: realised FAR per day / setting
    ("*/m8_summary/matched_far*", "obj1"),
    ("*/m8_summary/loao*", "obj1"),
    ("*/m8_summary/online_far*", "obj1"),     # long-run / per-day FAR of static, drift-aware and online methods
    ("*/m8_summary/crc_diag*", "obj1"),
    ("*/netflow/stress*", "obj1"),            # cross-dataset FAR stress test
]
# files whose rows (not columns) are metrics
_ROW_METRIC_FILES = ["*/seed_summary/summary*.csv", "*replay_timing*.csv", "*/m8_summary/paired_tests*",
                     "*/m8_summary/paired_block_bootstrap*"]


def objective_of(name):
    s = str(name).strip()
    for obj, rx in _COMPILED:
        if rx.search(s):
            return obj
    return "context"


def _fnmatch(path, pat):
    return fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(path, "*/" + pat)


def _match(path, patterns):
    return any(_fnmatch(path.replace(os.sep, "/"), pat) for pat in patterns)


def _whole_file(path):
    for pat, obj in _WHOLE_FILE:
        if _fnmatch(path.replace(os.sep, "/"), pat):
            return obj
    return None


def _part_paths(path):
    stem = path[:-4]
    return {o: f"{stem}.{o}.csv" for o in OBJECTIVES}


def _remove_old(path):
    for p in [path, *_part_paths(path).values()]:
        if os.path.exists(p):
            os.remove(p)


def write_results(df, path, index=False, index_label=None):
    """Write a results table with an `objective` column (split by objective if mixed)."""
    df = df.copy()
    if index:
        names = [n if n is not None else (index_label or "index") for n in
                 (df.index.names if isinstance(df.index, pd.MultiIndex) else [df.index.name])]
        df.index = df.index.set_names(names)
        df = df.reset_index()
    df.columns = [str(c) for c in df.columns]
    df = df.drop(columns=["objective"], errors="ignore")
    _remove_old(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    whole = _whole_file(path)
    if whole:
        df.assign(objective=whole).to_csv(path, index=False)
        return [path]
    if _match(path, _ROW_METRIC_FILES):
        key = df.columns[0]
        df.assign(objective=[(o if o != "context" else "shared") for o in df[key].map(objective_of)]).to_csv(path, index=False)
        return [path]

    kinds = {c: objective_of(c) for c in df.columns}
    context = [c for c, o in kinds.items() if o == "context"]
    objs = sorted({o for o in kinds.values() if o != "context"})
    if not objs:  # descriptive table with no metric columns
        df.assign(objective="shared").to_csv(path, index=False)
        return [path]
    if len(objs) == 1:
        df.assign(objective=objs[0]).to_csv(path, index=False)
        return [path]
    written = []
    for o in objs:
        cols = context + [c for c, k in kinds.items() if k == o]
        p = _part_paths(path)[o]
        df[cols].assign(objective=o).to_csv(p, index=False)
        written.append(p)
    return written


def read_results(path, index_col=None, keep_objective=False):
    """Read a table written by write_results (merging objective parts back if it was split)."""
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        parts = [p for p in _part_paths(path).values() if os.path.exists(p)]
        if not parts:
            raise FileNotFoundError(path)
        frames = [pd.read_csv(p).drop(columns=["objective"]) for p in parts]
        keys = [c for c in frames[0].columns if all(c in f.columns for f in frames[1:])]
        df = frames[0]
        for f in frames[1:]:
            df = df.merge(f, on=keys, how="outer", sort=False)
    if not keep_objective:
        df = df.drop(columns=["objective"], errors="ignore")
    if index_col is not None:
        df = df.set_index(df.columns[index_col] if isinstance(index_col, int) else index_col)
    return df


def migrate(root="results"):
    """Tag every existing results CSV in place (idempotent). Returns {path: [written files]} and the
    set of columns that fell through to 'context' (for review)."""
    done, unknown = {}, set()
    paths = [p for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
             if not re.search(r"\.(obj1|obj2|shared)\.csv$", p)]
    for p in sorted(paths):
        if p.replace(os.sep, "/").endswith("grace_comparison/per_family.csv"):
            df = pd.read_csv(p, header=[0, 1], index_col=0)   # (run, metric) two-row header
            df.columns = [f"{run}|{m}" for run, m in df.columns]
            df = df.rename_axis("family").reset_index()
        else:
            df = pd.read_csv(p)
        if "objective" in df.columns:
            continue
        first = df.columns[0]
        if first.startswith("Unnamed"):
            label = ("metric" if _match(p, _ROW_METRIC_FILES) else
                     "family" if "family" in os.path.basename(p) else "index")
            df = df.rename(columns={first: label})
        done[p] = write_results(df, p)
        if not (_whole_file(p) or _match(p, _ROW_METRIC_FILES)):
            unknown |= {c for c in df.columns if objective_of(c) == "context"}
    return done, unknown


# figure registry: figure name prefix -> objective
FIGURES = {
    "stage1_pr_auc_vs_k": "obj2",          # how detection quality grows with packets seen
    "stage1_far_vs_budget": "obj1",
    "stage1_decisions": "obj2",            # alert / dismiss / wait shares per exit
    "stage2_detection_by_family": "obj1",
    "far_vs_alpha_by_day": "obj1",
    "m5_far_vs_alpha": "obj1",
    "m5_far_by_day": "obj1",
    "m5_detection_vs_alpha": "obj1",
    "m5_matched_far": "obj1",
    "m6_alert_reduction": "shared",
    "m8_delay_far_frontier": "obj2",
    "m8_heuristic_far_by_day": "obj1",
    "m8_online_far_by_day": "obj1",
    "m6_false_incidents": "obj1",
    "ciciot_matched_far": "obj1",           # CIC-IoT-2023: detection at matched observed FAR vs Guida et al.
    "core_scaling": "obj2",                 # throughput / latency vs worker processes
}


def figure_objective(name):
    for prefix, obj in FIGURES.items():
        if name.startswith(prefix):
            return obj
    raise KeyError(f"figure {name} has no objective in objectives.FIGURES")
