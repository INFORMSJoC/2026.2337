import os
import glob
import sys
import subprocess
import argparse
import statistics
from pathlib import Path

from record_benchmark import compile_record as compile_solver, solver_command, write_record_summary

from read_archived_logs import read_archived_logs

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.ticker import LogLocator, FuncFormatter

import seaborn as sns

from natsort import natsorted
from scipy.optimize import curve_fit
from scipy.stats import gmean
from scipy.stats import wilcoxon

CLASS_NAMES = {
    1: "Uncorrelated",
    2: "Weakly correlated",
    3: "Strongly correlated",
    4: "Inverse strongly correlated",
    5: "Almost strongly correlated",
    6: "Subset sum",
    9: "Uncorrelated with Similar Weights",
    11: "Uncorrelated span",
    12: "Weakly correlated span",
    13: "Strongly correlated span",
    14: "Multiple strongly correlated",
    15: "Profit ceiling",
    16: "Circle",
}

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SOURCE_DIR = REPO_ROOT / "source"
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


# =====================================================
# Solver execution
# =====================================================

def run_solver(file_path, solver_executable, timelimit, repeat_fast=True, use_parent_name_for_test=False):
    filename = os.path.basename(file_path)
    if use_parent_name_for_test and filename == "test.in":
        filename = os.path.basename(os.path.dirname(file_path))

    def run_once():
        with open(file_path, "r") as fin:
            return subprocess.run(
                solver_command(solver_executable),
                stdin=fin,
                capture_output=True,
                text=True,
                timeout=timelimit
            )

    try:
        result = run_once()
        stdout = (result.stdout or "").strip()
        parts = stdout.split() if stdout else []

        # If valid output and very fast, run 20 times and keep median runtime
        if len(parts) == 4:
            try:
                solver_time = float(parts[3])
                if repeat_fast and solver_time < 0.1:
                    times = [solver_time]
                    total_runs = 1
                    for _ in range(1, total_runs):
                        r = run_once()
                        out = (r.stdout or "").strip().split()
                        if len(out) == 4:
                            times.append(float(out[3]))
                    parts[3] = str(statistics.median(times))
            except Exception:
                pass

        return filename, parts, False

    except subprocess.TimeoutExpired:
        return filename, [], True


def run(
    solver_executable,
    input_directory,
    timelimit=4000,
    log_dir=".",
    repeat_fast=True,
    use_parent_name_for_test=False,
):

    if not os.path.isdir(input_directory):
        print(f"Error: Directory '{input_directory}' not found.")
        sys.exit(1)

    solver_name = os.path.basename(solver_executable)
    dir_name = os.path.basename(os.path.normpath(input_directory))
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{solver_name}_{dir_name}.log")

    test_file = os.path.join(input_directory, "test.in")
    if os.path.isfile(test_file):
        input_files = [test_file]
    else:
        input_files = []
        for root, _, files in os.walk(input_directory):
            for f in files:
                if f == "test.in" or f.endswith(".in") or f.endswith(".txt"):
                    input_files.append(os.path.join(root, f))
        input_files = natsorted(input_files)

    if not input_files:
        print(f"[warn] no input files found under '{input_directory}'.")

    runtimes = []
    gaps = []
    values = []

    count_opt = 0
    count_tle = 0
    count_mle = 0

    k = 0

    # ===============================
    # Resume from existing log
    # ===============================
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                k += 1
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        values.append(int(parts[1]))
                        gaps.append(int(parts[2]))
                        runtimes.append(float(parts[3]))
                    except:
                        pass

                    status = parts[4].upper()
                    if status == "OPT":
                        count_opt += 1
                    elif status == "TLE":
                        count_tle += 1
                    elif status == "MLE":
                        count_mle += 1

    input_files = input_files[k:]

    # ===============================
    # Parse solver output
    # ===============================
    def process_result(filename, parts, py_timeout):
        nonlocal count_opt, count_tle, count_mle
        nonlocal runtimes, gaps, values

        value = -1
        gap = -1
        runtime = timelimit
        status = "ERROR"
        expected = True

        if py_timeout:
            status = "PY_TIMEOUT"
            expected = False

        elif not parts:
            status = "NOOUTPUT"
            expected = False

        elif len(parts) == 4:
            tag = parts[0].upper()
            try:
                value = int(parts[1])
                gap = int(parts[2])
                runtime = float(parts[3])

                if tag == "OPT":
                    status = "OPT"
                    count_opt += 1
                elif tag == "TLE":
                    status = "TLE"
                    count_tle += 1
                elif tag == "MLE":
                    status = "MLE"
                    count_mle += 1
                else:
                    status = "UNKNOWN"
                    expected = False

            except Exception:
                status = "PARSE_ERROR"
                expected = False
        else:
            status = "MALFORMED"
            expected = False

        if not expected:
            print(
                f"[ERROR] {filename}\n"
                f"  raw parts : {parts}\n"
                f"  parsed as : status={status}, value={value}, gap={gap}, time={runtime}"
            )

        runtimes.append(runtime)
        gaps.append(gap)
        values.append(value)

        return f"{filename} {value} {gap} {runtime} {status}\n"

    # ===============================
    # Run instances
    # ===============================
    with open(log_file, "a") as log:
        for file_path in input_files:
            filename, parts, py_timeout = run_solver(
                file_path,
                solver_executable,
                timelimit,
                repeat_fast=repeat_fast,
                use_parent_name_for_test=use_parent_name_for_test,
            )
            log_line = process_result(filename, parts, py_timeout)
            log.write(log_line)
            log.flush()
    return count_opt, count_tle, count_mle, runtimes, gaps, values


def run_problem_interleaved(solvers, input_root, timelimit, log_dir):
    input_files = []
    for root, _, files in os.walk(input_root):
        for f in files:
            if f == "test.in":
                input_files.append(os.path.join(root, f))
    input_files = natsorted(input_files)
    if not input_files:
        print(f"[warn] no problem instances found under '{input_root}'.")
        return []

    os.makedirs(log_dir, exist_ok=True)
    dir_name = os.path.basename(os.path.normpath(input_root))
    log_paths = {s: os.path.join(log_dir, f"{os.path.basename(s)}_{dir_name}.log") for s in solvers}
    processed = {s: set() for s in solvers}
    cached_results = {s: {} for s in solvers}
    idx_per_solver = {s: 0 for s in solvers}

    for solver in solvers:
        lp = log_paths[solver]
        if os.path.exists(lp):
            with open(lp, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        inst_name = parts[0]
                        try:
                            value = int(parts[1])
                            gap = int(parts[2])
                            runtime = float(parts[3])
                        except Exception:
                            value = -1
                            gap = -1
                            runtime = timelimit
                        processed[solver].add(inst_name)
                        cached_results[solver][inst_name] = [
                            solver,
                            inst_name,
                            idx_per_solver[solver],
                            runtime,
                            gap,
                            value,
                        ]
                        idx_per_solver[solver] += 1

    def parse_result(parts, py_timeout):
        value = -1
        gap = -1
        runtime = timelimit
        status = "ERROR"
        if py_timeout:
            return value, gap, runtime, "PY_TIMEOUT"
        if not parts:
            return value, gap, runtime, "NOOUTPUT"
        if len(parts) == 4:
            tag = parts[0].upper()
            try:
                value = int(parts[1])
                gap = int(parts[2])
                runtime = float(parts[3])
                if tag in {"OPT", "TLE", "MLE"}:
                    status = tag
                else:
                    status = "UNKNOWN"
            except Exception:
                status = "PARSE_ERROR"
            return value, gap, runtime, status
        return value, gap, runtime, "MALFORMED"

    ret = []
    for file_path in input_files:
        inst_name = os.path.basename(os.path.dirname(file_path))
        for solver in solvers:
            if inst_name in processed[solver]:
                ret.append(cached_results[solver][inst_name])
                continue
            filename, parts, py_timeout = run_solver(
                file_path,
                solver,
                timelimit,
                repeat_fast=False,
                use_parent_name_for_test=True,
            )
            value, gap, runtime, status = parse_result(parts, py_timeout)
            with open(log_paths[solver], "a") as log:
                log.write(f"{filename} {value} {gap} {runtime} {status}\n")
            ret.append([solver, inst_name, idx_per_solver[solver], runtime, gap, value])
            idx_per_solver[solver] += 1
            print(
                f"[{os.path.basename(solver)}] {filename} "
                f"status={status} val={value} gap={gap} time={runtime}"
            )

    return ret


# =====================================================
# Main experiment
# =====================================================

def run_experiments(log_dir=".", compile_solvers=True, instance_set="pisinger", run_solvers=True, instance_root=None):
    solvers = [os.fspath(SOURCE_DIR / "RECORD")]
    repeat_fast = instance_set != "problem"
    use_parent_name_for_test = instance_set == "problem"

    if instance_set == "problem":
        jooken_dir = Path(instance_root) if instance_root else DATA_DIR / "jooken_instances"
        if not jooken_dir.is_dir():
            raise FileNotFoundError("data/jooken_instances directory not found.")
        dirs = [os.fspath(jooken_dir)]
    else:
        dirs = natsorted([
            d for d in glob.glob(os.fspath((Path(instance_root) if instance_root else DATA_DIR / "knap_instances") / "*"))
            if os.path.isdir(d)
        ])
    if not run_solvers:
        # COMBO is a historical log label here; its executable is never called.
        archived_solvers = solvers + [os.fspath(SOURCE_DIR / "Combo")]
        return read_archived_logs(archived_solvers, dirs, log_dir)

    if compile_solvers:
        for solver in solvers:
            compile_solver(solver)

    if instance_set == "problem":
        return run_problem_interleaved(
            solvers=solvers,
            input_root=os.fspath(jooken_dir),
            timelimit=4000,
            log_dir=log_dir,
        )
    ret = []

    for dir in dirs:
        for solver in solvers:
            count_opt, count_tle, count_mle, times, gaps, values = run(
                solver,
                dir,
                timelimit=4000,
                log_dir=log_dir,
                repeat_fast=repeat_fast,
                use_parent_name_for_test=use_parent_name_for_test,
            )

            total_time = sum(times)

            for i, (t, g, v) in enumerate(zip(times, gaps, values)):
                ret.append([solver, dir, i, t, g, v])

            print(
                solver, dir,
                f"OPT={count_opt}",
                f"TLE={count_tle}",
                f"MLE={count_mle}",
                f"SUM_TIME={total_time:.6f}"
            )
    return ret


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance-root", type=Path, help="Override the benchmark input directory.")
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory where .log files will be written."
    )
    parser.add_argument(
        "--instance-set",
        choices=["pisinger", "problem"],
        default="pisinger",
        help="Which benchmark directory set to run."
    )
    parser.add_argument(
        "--no-compile-solvers",
        "--no-compile",
        dest="no_compile_solvers",
        action="store_true",
        help="Skip solver compilation before running experiments."
    )
    parser.add_argument(
        "--no-run-solvers",
        action="store_true",
        help="Build tables and figures from existing logs without compiling or running solvers."
    )
    return parser.parse_args()


ARGS = parse_args()
log_dir = ARGS.log_dir or os.fspath(
    (RESULTS_DIR if ARGS.no_run_solvers else RESULTS_DIR / "new_runs") / ("jooken_instances_results" if ARGS.instance_set == "problem" else "pisinger_results")
)
OUTPUT_DIR = Path(log_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def output_path(filename):
    return OUTPUT_DIR / filename


ret = run_experiments(
    log_dir=log_dir,
    compile_solvers=not ARGS.no_compile_solvers and not ARGS.no_run_solvers,
    instance_set=ARGS.instance_set,
    run_solvers=not ARGS.no_run_solvers,
    instance_root=ARGS.instance_root,
)

if not ARGS.no_run_solvers:
    write_record_summary(ret, log_dir)
    sys.exit(0)


def build_dataframe(ret):
    df = pd.DataFrame(
        ret,
        columns=["solver", "instance", "id", "time", "gap_abs", "value"]
    )

    df["time"] = df["time"].astype(float)
    df["gap_abs"] = df["gap_abs"].astype(int)
    df["value"] = df["value"].astype(int)
    df["id"] = df["id"].astype(int) + 1

    df["rel_gap"] = df.apply(
        lambda row: row["gap_abs"] / abs(row["value"])
        if row["value"] != 0 else 0.0,
        axis=1
    )

    return df


# =====================================================
# Pivot table
# =====================================================

def build_pivot(df):
    if df.empty:
        raise SystemExit(
            "No run data found. Check instance paths/logs. "
            "For problem instances, use --instance-set problem."
        )

    table = df.pivot(
        index=["instance", "id"],
        columns="solver",
        values=["time", "rel_gap"]
    ).reset_index()

    table.columns = [
        "instance", "id",
        "COMBO_Time", "RECORD_Time", 
        "COMBO_relGap", "RECORD_relGap"
    ]

    knap_meta = table.instance.str.extract(r"knapPI_(\d+)_(\d+)_(\d+)")
    prob_meta = table.instance.str.extract(r"n_(\d+)_c_(\d+)_")

    parsed = pd.DataFrame(index=table.index, columns=["Class", "N_items", "Capacity"], dtype=float)
    knap_mask = knap_meta[0].notna()
    prob_mask = (~knap_mask) & prob_meta[0].notna()

    parsed.loc[knap_mask, "Class"] = knap_meta.loc[knap_mask, 0].astype(int)
    parsed.loc[knap_mask, "N_items"] = knap_meta.loc[knap_mask, 1].astype(int)
    parsed.loc[knap_mask, "Capacity"] = knap_meta.loc[knap_mask, 2].astype(int)

    parsed.loc[prob_mask, "Class"] = 0
    parsed.loc[prob_mask, "N_items"] = prob_meta.loc[prob_mask, 0].astype(int)
    parsed.loc[prob_mask, "Capacity"] = prob_meta.loc[prob_mask, 1].astype(int)

    table = table.loc[knap_mask | prob_mask].copy()
    table[["Class", "N_items", "Capacity"]] = parsed.loc[knap_mask | prob_mask].astype(int).values

    table = table.drop(columns={"instance"})

    return table


# =====================================================
# Statistics
# =====================================================

def add_statistics(table, tol=1.05, drop_gaps=True):

    table["Ratios"] = table.COMBO_Time / table.RECORD_Time

    table["Winner"] = np.where(
        table["Ratios"] <= 1/tol, "COMBO",
        np.where(
            table["Ratios"] >= tol, "RECORD",
            "Tie"
        )
    )

    def gmean(x):
        return np.exp(np.mean(np.log(x))) if len(x) > 0 else 0

    agg_dict = {
        "n_instances":    ("RECORD_Time", "count"),
        "COMBO_Time":     ("COMBO_Time", gmean),
        "COMBO_std":      ("COMBO_Time", "std"),
        "RECORD_Time":    ("RECORD_Time", gmean),
        "RECORD_std":     ("RECORD_Time", "std"),
        "mean_of_ratios": ("Ratios", gmean),
        "COMBO_wins":     ("Winner", lambda x: (x == "COMBO").sum()),
        "RECORD_wins":    ("Winner", lambda x: (x == "RECORD").sum()),
        "Ties":           ("Winner", lambda x: (x == "Tie").sum()),
    }

    if not drop_gaps:
        agg_dict.update({
            "COMBO_relGap_mean":  ("COMBO_relGap", gmean),
            "RECORD_relGap_mean": ("RECORD_relGap", gmean),
        })

    grouped = (
        table.groupby(["Class", "N_items"])
             .agg(**agg_dict)
             .reset_index()
    )

    # seconds → milliseconds
    for col in ["COMBO_Time", "COMBO_std", "RECORD_Time", "RECORD_std"]:
        grouped[col] *= 1000

    grouped = grouped.round(2)
    grouped.columns = grouped.columns.str.replace("_", " ", regex=False)

    return grouped


# =====================================================
# Add Total Row
# =====================================================

def add_total_row(df):

    w = df["n instances"]
    total_row = {}

    sum_cols = ["n instances", "COMBO wins", "RECORD wins", "Ties"]
    weighted_cols = ["COMBO Time", "RECORD Time", "mean of ratios"]

    for col in sum_cols:
        total_row[col] = df[col].sum()

    for col in weighted_cols:
        total_row[col] = (df[col] * w).sum() / w.sum()

    total_row["Class"] = "Total"
    total_row["N items"] = ""

    for col in df.columns:
        if col not in total_row:
            total_row[col] = ""

    return pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)


# =====================================================
# Split + LaTeX
# =====================================================

def generate_latex_tables(grouped, table):
    ordered_classes = [1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 14, 15, 16]
    table_1_classes = ordered_classes[:7]
    table_2_classes = ordered_classes[7:]

    def format_subtable(class_subset, caption, include_total=False, total_values=None):
        subset = grouped[grouped["Class"].isin(class_subset)].copy()
        subset["class_order"] = subset["Class"].map({c: i for i, c in enumerate(class_subset)})
        subset = subset.sort_values(["class_order", "N items"]).drop(columns=["class_order"])

        lines = []
        lines.append(r"\begin{subtable}[t]{0.49\textwidth}")
        lines.append(r"\centering")
        lines.append(r"\renewcommand{\arraystretch}{0.92}")
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{ccc|rrrrrr|r}")
        lines.append(r"\toprule")
        lines.append(r"\multicolumn{3}{c}{} & \multicolumn{3}{c}{\textbf{COMBO}} & \multicolumn{3}{c}{\textbf{RECORD}} & \\")
        lines.append(r"\cmidrule(lr){4-6} \cmidrule(lr){7-9}")
        lines.append(
            r"\textbf{Class} & n & $\#\text{inst}$ & "
            r"\makecell{Avg\\time\\(ms)} & \makecell{Std\\time\\(ms)} & \makecell{Wins} & "
            r"\makecell{Avg\\time\\(ms)} & \makecell{Std\\time\\(ms)} & \makecell{Wins} & "
            r"\makecell{Avg\\ratio} \\"
        )
        lines.append(r"\midrule")

        def bold_if(text, cond):
            return rf"\textbf{{{text}}}" if cond else text

        for class_id in class_subset:
            class_rows = subset[subset["Class"] == class_id].sort_values("N items")
            if class_rows.empty:
                continue
            class_name = CLASS_NAMES.get(class_id, str(class_id))
            class_cell = r"\makecell{" + r"\\".join(class_name.split()) + "}"
            n_rows = len(class_rows)
            for i, (_, row) in enumerate(class_rows.iterrows()):
                n_items = int(row["N items"])
                n_inst = int(row["n instances"])
                combo_time = float(row["COMBO Time"])
                combo_std = float(row["COMBO std"])
                combo_wins = int(row["COMBO wins"])
                arc_time = float(row["RECORD Time"])
                arc_std = float(row["RECORD std"])
                arc_wins = int(row["RECORD wins"])
                ratio = float(row["mean of ratios"])
                class_col = rf"\multirow{{{n_rows}}}{{*}}{{{class_cell}}}" if i == 0 else ""
                combo_time_s = bold_if(f"{combo_time:.2f}", combo_time < (arc_time * 1.05))
                arc_time_s = bold_if(f"{arc_time:.2f}", arc_time < (combo_time * 1.05))
                combo_wins_s = bold_if(f"{combo_wins}", combo_wins >= arc_wins)
                arc_wins_s = bold_if(f"{arc_wins}", arc_wins >= combo_wins)
                ratio_s = bold_if(f"{ratio:.2f}", ratio > 1.05)
                lines.append(
                    f"{class_col} & {n_items} & {n_inst} & "
                    f"{combo_time_s} & {combo_std:.2f} & {combo_wins_s} & "
                    f"{arc_time_s} & {arc_std:.2f} & {arc_wins_s} & {ratio_s} \\\\"
                )
            lines.append(r"\hline")

        if include_total and total_values is not None:
            (
                total_instances,
                total_combo_time_ms,
                total_combo_std_ms,
                total_combo_wins,
                total_arc_time_ms,
                total_arc_std_ms,
                total_arc_wins,
                total_ratio,
            ) = total_values
            lines.append(
                r"\textbf{Total} & -- & "
                f"{total_instances} & {total_combo_time_ms:.2f} & {total_combo_std_ms:.2f} & {total_combo_wins} & "
                f"{total_arc_time_ms:.2f} & {total_arc_std_ms:.2f} & {total_arc_wins} & {total_ratio:.2f} \\\\"
            )
            lines.append(r"\hline")

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"}")
        lines.append(r"\end{subtable}")
        return "\n".join(lines)

    combo_all = table["COMBO_Time"].astype(float)
    arc_all = table["RECORD_Time"].astype(float)
    ratio_all = table["Ratios"].astype(float)
    total_values = (
        int(len(table)),
        float(gmean(combo_all) * 1000.0),
        float(combo_all.std(ddof=1) * 1000.0) if len(combo_all) > 1 else 0.0,
        int((table["Winner"] == "COMBO").sum()),
        float(gmean(arc_all) * 1000.0),
        float(arc_all.std(ddof=1) * 1000.0) if len(arc_all) > 1 else 0.0,
        int((table["Winner"] == "RECORD").sum()),
        float(gmean(ratio_all)),
    )
    latex_1 = format_subtable(table_1_classes, "First 7 classes.")
    latex_2 = format_subtable(table_2_classes, "Remaining 6 classes.", include_total=True, total_values=total_values)
    return latex_1, latex_2

df = build_dataframe(ret)
table = build_pivot(df)
grouped = add_statistics(table, tol=1.05, drop_gaps=True)

latex_table_1, latex_table_2 = generate_latex_tables(grouped, table)

print(r"\begin{table}[htbp]")
print(r"\caption{Comparison between COMBO and RECORD on Pisinger classes. \label{tab::pisinger}}")
print(r"\centering")
print(latex_table_1)
print(r"\hfill")
print(latex_table_2)
print(r"\end{table}")

# =====================================================
# Aggregated df_plot (capacity grouped)
# =====================================================

def build_df_plot(table):
    df_plot = (
        table
        .drop(columns=["RECORD_relGap", "COMBO_relGap", "Winner"])
        .groupby(["N_items", "Class", "Capacity"], as_index=False)
        .agg(lambda x: gmean(x) if x.dtype != "O" else x)
    )

    df_plot["NR"] = np.ceil(
        np.log10(df_plot["Capacity"] * df_plot["N_items"])
    ).astype(int)

    return df_plot


# =====================================================
# Common log tick formatting
# =====================================================

def apply_log_ticks(ax):

    def log_format_major(x, pos):
        return f"{int(x)}" if x >= 1 else f"{x:g}"

    def log_format_minor(x, pos):
        mantissa = x / (10 ** np.floor(np.log10(x)))
        return f"{0.5 if x == 0.5 else int(x)}" if mantissa in [2, 3, 4, 5] else ""

    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_major_formatter(FuncFormatter(log_format_major))
    ax.xaxis.set_minor_formatter(FuncFormatter(log_format_minor))


# =====================================================
# Scatter Plots
# =====================================================

def plot_scatter_ratio(df_plot):

    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        data=df_plot,
        x="COMBO_Time",
        y="Ratios",
        hue="NR",
        style="NR",
        palette="tab10",
        alpha=0.8,
        s=30
    )

    plt.xscale("log")
    plt.yscale("log")
    
    plt.axhline(1, linestyle="--", color="black", linewidth=1, label="y=1")
    plt.axhline(2, linestyle=":",  color="gray",  linewidth=1, label="y=2")
    plt.axhline(0.5, linestyle=":", color="gray", linewidth=1, label="y=0.5")

    plt.xlabel("COMBO Time (s)")
    plt.ylabel("Time Ratio")
    plt.legend(title=r"$\lceil \log_{10}(N \cdot R) \rceil$",
               bbox_to_anchor=(1.05, 1),
               loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path("figure_time_vs_ratio_by_capacity.png"), dpi=300)
    plt.close()


def plot_scatter_time_vs_time(df_plot):

    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        data=df_plot,
        x="RECORD_Time",
        y="COMBO_Time",
        color="#1f77b4",
        s=50,
        alpha=0.85
    )

    plt.xscale("log")
    plt.yscale("log")

    limits = [
        min(df_plot["RECORD_Time"].min(),
            df_plot["COMBO_Time"].min()),
        max(df_plot["RECORD_Time"].max(),
            df_plot["COMBO_Time"].max())
    ]
    plt.plot(limits, limits, linestyle="--", color="black", linewidth=1, label="y=x")
    plt.plot(limits, [2 * limits[0], 2 * limits[1]], linestyle=":", color="gray", linewidth=1, label="y=2x")
    plt.plot(limits, [0.5 * limits[0], 0.5 * limits[1]], linestyle=":", color="gray", linewidth=1, label="y=x/2")

    plt.xlabel("RECORD Time (s)")
    plt.ylabel("COMBO Time (s)")

    plt.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path("figure_combo_vs_record_time.png"), dpi=300)
    plt.close()


# =====================================================
# Histogram (single reusable version)
# =====================================================

def plot_ratio_histogram(ratio,
                         filename,
                         bins_count=30,
                         add_title=False,
                         percentiles=None):

    ratio = ratio[ratio > 0]

    bins = np.logspace(
        np.log10(ratio.min()),
        np.log10(ratio.max()),
        bins_count
    )

    counts, edges = np.histogram(ratio, bins=bins)
    cum_norm = np.cumsum(counts) / counts.sum()

    cmap = cm.viridis
    norm = mcolors.Normalize(vmin=0, vmax=1)

    plt.figure(figsize=(8, 5))

    for i in range(len(counts)):
        plt.bar(edges[i],
                counts[i],
                width=edges[i+1] - edges[i],
                align="edge",
                color=cmap(norm(cum_norm[i])))

    plt.xscale("log")
    plt.axvline(1, color="red", linestyle="--")

    plt.xlabel("Time Ratio")
    plt.ylabel("Frequency")

    if add_title:
        plt.title("Time Ratio")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    ax = plt.gca()
    plt.colorbar(sm, ax=ax, label="Cumulative Frequency")

    ax = plt.gca()

    if percentiles is not None:
        perc_values = np.percentile(ratio, percentiles)
        ymax = ax.get_ylim()[1]

        for p, val in zip(percentiles, perc_values):
            ax.axvline(val, linestyle=":", linewidth=1.5)
            ax.text(val,
                    ymax * 0.95,
                    f"{p}%",
                    verticalalignment="top",
                    horizontalalignment="right",
                    fontsize=9)

        ax.axvline(np.median(ratio), color="black", linewidth=2)

    apply_log_ticks(ax)

    plt.tight_layout()
    plt.savefig(output_path(filename), bbox_inches="tight", dpi=300)
    plt.close()


# =====================================================
# Split Violin
# =====================================================

def plot_split_violin(ratio):

    ratio = ratio[ratio > 0]

    df_plot = pd.DataFrame({
        "Time Ratio": np.where(ratio > 1, ratio, 1 / ratio),
        "Winner": np.where(ratio > 1,
                           "RECORD faster",
                           "COMBO faster"),
    })

    n_combo = (ratio < 1).sum()
    n_record = (ratio > 1).sum()

    plt.figure(figsize=(9, 4))

    ax = sns.violinplot(
        data=df_plot,
        x="Time Ratio",
        hue="Winner",
        split=True,
        inner="quartile",
        palette={
            "COMBO faster": "lightskyblue",
            "RECORD faster": "orange"
        },
        cut=0
    )

    plt.xscale("log")
    plt.axvline(1, color="black", linestyle="--")

    handles, _ = ax.get_legend_handles_labels()
    labels = [
        f"RECORD faster (n={n_record})",
        f"COMBO faster (n={n_combo})"
    ]
    plt.legend(handles, labels)

    apply_log_ticks(ax)

    plt.tight_layout()
    plt.savefig(output_path("figure_ratio_split_violin.png"), dpi=300)
    plt.close()

def plot_cumulative_distribution(table):

    arc = table["RECORD_Time"].astype(float).values
    combo = table["COMBO_Time"].astype(float).values

    # Ordenar
    arc_sorted = np.sort(arc)
    combo_sorted = np.sort(combo)

    # ECDF
    arc_ecdf = np.arange(1, len(arc_sorted) + 1) / len(arc_sorted)
    combo_ecdf = np.arange(1, len(combo_sorted) + 1) / len(combo_sorted)

    plt.figure(figsize=(8, 5))

    plt.plot(arc_sorted, arc_ecdf, label="RECORD", linewidth=2)
    plt.plot(combo_sorted, combo_ecdf, label="COMBO", linewidth=2)

    plt.xscale("log")

    plt.xlabel("Runtime (seconds)")
    plt.ylabel("Cumulative proportion of instances")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path("figure_ecdf_solvers.png"), dpi=300)
    plt.close()
    
def plot_performance_profile(table):

    arc = table["RECORD_Time"].astype(float).values
    combo = table["COMBO_Time"].astype(float).values

    # Melhor tempo por instância
    best = np.minimum(arc, combo)

    # Razões
    r_arc = arc / best
    r_combo = combo / best

    # Ordenar razões
    r_arc_sorted = np.sort(r_arc)
    r_combo_sorted = np.sort(r_combo)

    # ECDF
    arc_profile = np.arange(1, len(r_arc_sorted) + 1) / len(r_arc_sorted)
    combo_profile = np.arange(1, len(r_combo_sorted) + 1) / len(r_combo_sorted)

    plt.figure(figsize=(8, 5))

    plt.step(r_arc_sorted, arc_profile,
            where="post", linewidth=2, label="RECORD")

    plt.step(r_combo_sorted, combo_profile,
            where="post", linewidth=2, label="COMBO")

    plt.xscale("log")

    plt.xlabel(r"Performance ratio $\tau$")
    plt.ylabel(r"$\rho_s(\tau)$")

    plt.legend(title="Solver")

    plt.tight_layout()
    plt.savefig(output_path("figure_performance_profile.png"), dpi=300)
    plt.close()


def plot_two_side_by_side(df_plot, table):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    label_fs = 18
    tick_fs = 16.5
    legend_fs = 15

    # Panel 1: COMBO vs RECORD time
    ax = axes[0]
    sns.scatterplot(
        data=df_plot,
        x="RECORD_Time",
        y="COMBO_Time",
        color="#1f77b4",
        s=35,
        alpha=0.85,
        ax=ax,
        legend=False,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    limits = [
        min(df_plot["RECORD_Time"].min(), df_plot["COMBO_Time"].min()),
        max(df_plot["RECORD_Time"].max(), df_plot["COMBO_Time"].max()),
    ]
    ax.plot(limits, limits, linestyle="--", color="black", linewidth=1, label="y=x")
    ax.plot(limits, [2 * limits[0], 2 * limits[1]], linestyle=":", color="gray", linewidth=1, label="y=2x")
    ax.plot(limits, [10 * limits[0], 10 * limits[1]], linestyle="-.", color="gray", linewidth=1, label="y=10x")
    ax.plot(limits, [100 * limits[0], 100 * limits[1]], linestyle="-.", color="silver", linewidth=1, label="y=100x")
    ax.plot(limits, [0.5 * limits[0], 0.5 * limits[1]], linestyle=":", color="gray", linewidth=1, label="y=x/2")
    ax.set_xlabel("RECORD Time (s)", fontsize=label_fs)
    ax.set_ylabel("COMBO Time (s)", fontsize=label_fs)
    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.legend(loc="lower right", fontsize=legend_fs)

    # Panel 2: ECDF
    ax = axes[1]
    arc = table["RECORD_Time"].astype(float).values
    combo = table["COMBO_Time"].astype(float).values
    arc_sorted = np.sort(arc)
    combo_sorted = np.sort(combo)
    arc_ecdf = np.arange(1, len(arc_sorted) + 1) / len(arc_sorted)
    combo_ecdf = np.arange(1, len(combo_sorted) + 1) / len(combo_sorted)
    ax.plot(arc_sorted, arc_ecdf, label="RECORD", linewidth=2, linestyle="-")
    ax.plot(combo_sorted, combo_ecdf, label="COMBO", linewidth=2, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Runtime (seconds)", fontsize=label_fs)
    ax.set_ylabel("Cumulative proportion", fontsize=label_fs)
    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.legend(fontsize=legend_fs, loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path("figure_combo_ecdf_side_by_side.png"), dpi=300)
    plt.close(fig)

# =====================================================
# Inline Usage (clean and compact)
# =====================================================

df_plot = build_df_plot(table)

plot_scatter_ratio(df_plot)
plot_scatter_time_vs_time(df_plot)

ratio = df_plot.Ratios

plot_ratio_histogram(
    ratio,
    "figure_ratio_histogram.png",
    bins_count=40,
    percentiles=[0, 10, 50, 70, 80, 90, 95, 98, 100]
)

plot_split_violin(ratio)
plot_two_side_by_side(df_plot, table)
plot_performance_profile(table)


def wilcoxon_with_5pct_ignore(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rel = np.abs(a - b) / np.maximum(a, b)
    d = a - b
    d[rel < 0.05] = 0.0
    nonzero = int(np.count_nonzero(d))
    if nonzero == 0:
        return None, 1.0, 0
    stat, p_value = wilcoxon(d, zero_method="wilcox", alternative="two-sided", correction=False)
    return float(stat), float(p_value), nonzero


algo_A = table["RECORD_Time"].to_numpy(dtype=float)
algo_B = table["COMBO_Time"].to_numpy(dtype=float)
w_stat, p_value, n_eff = wilcoxon_with_5pct_ignore(algo_A, algo_B)

print(f"wilcoxon-statistic: {'--' if w_stat is None else f'{w_stat:.6f}'}")
print(f"p-value: {p_value:.15f}")
print(f"effective_pairs_after_5pct_filter: {n_eff}")


def run_stat_tests_by_class(table, alpha=0.05):
    rows = []
    print("\nPer-class paired Wilcoxon test (RECORD vs COMBO), ignoring <5% differences:")
    print("Class | n | effective_n | wilcoxon_stat | p-value | significant | best")
    print("-" * 64)
    for class_id in sorted(table["Class"].dropna().astype(int).unique()):
        sub = table[table["Class"] == class_id]
        n = len(sub)
        class_name = CLASS_NAMES.get(class_id, str(class_id))
        ratio_gmean = float(gmean((sub["COMBO_Time"] / sub["RECORD_Time"]).to_numpy(dtype=float)))
        if n < 2:
            print(f"{class_name} | {n} | -- | -- | -- | -- | --")
            rows.append((class_name, n, 0, None, 1.0, "no", "--", ratio_gmean))
            continue
        w_stat_c, p_value_c, n_eff_c = wilcoxon_with_5pct_ignore(
            sub["RECORD_Time"].to_numpy(dtype=float),
            sub["COMBO_Time"].to_numpy(dtype=float),
        )
        significant = "yes" if p_value_c < alpha else "no"
        if significant == "no":
            best = "Tie"
        else:
            if ratio_gmean > 1.05:
                best = "RECORD"
            elif ratio_gmean < (1.0 / 1.05):
                best = "COMBO"
            else:
                best = "Tie"
        w_stat_txt = "--" if w_stat_c is None else f"{w_stat_c:.6f}"
        print(f"{class_name} | {n} | {n_eff_c} | {w_stat_txt} | {p_value_c:.6g} | {significant} | {best}")
        rows.append((class_name, n, n_eff_c, w_stat_c, p_value_c, significant, best, ratio_gmean))
    return rows


wilcoxon_rows = run_stat_tests_by_class(table)


def print_wilcoxon_latex_table(rows):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\caption{Wilcoxon test per class (differences <5\% ignored).}")
    lines.append(r"\label{tab:wilcoxon_per_class}")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{l r r r r c c}")
    lines.append(r"\toprule")
    lines.append(r"Class & $n$ & \makecell{$n$\\effective} & \makecell{Wilcoxon\\stat} & $p$-value & Signif. & Best \\")
    lines.append(r"\midrule")
    for class_name, n, n_eff, w_stat, p_value, significant, best, _ratio in rows:
        w_txt = "--" if w_stat is None else f"{w_stat:.2f}"
        p_txt = f"{p_value:.2e}"
        lines.append(f"{class_name} & {n} & {n_eff} & {w_txt} & {p_txt} & {significant} & {best} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    print("\n" + "\n".join(lines))


print_wilcoxon_latex_table(wilcoxon_rows)


# =====================================================
# Model
# =====================================================

def nlogn(n, l):
    return l * n * np.log(n)


# =====================================================
# Fit per class
# =====================================================

def compute_class_fits(table):

    results = []

    for cls, group in table.groupby("Class"):
        n = group["N_items"].astype(float).values
        t = group["RECORD_Time"].astype(float).values

        l_opt, _ = curve_fit(nlogn, n, t, maxfev=5000)
        results.append((cls, l_opt[0]))

    return pd.DataFrame(results, columns=["Class", "l"])


# =====================================================
# Plot per class
# =====================================================

def plot_per_class(table, fits, types=None):

    for cls, group in table.groupby("Class"):

        n = group["N_items"].astype(float).values
        t = group["RECORD_Time"].astype(float).values
        l = fits.loc[fits["Class"] == cls, "l"].values[0]

        xs = np.linspace(min(n), max(n), 200)
        curve = nlogn(xs, l)

        plt.figure(figsize=(6, 4))

        plt.scatter(n, t, s=10, marker="x", label="data")
        plt.plot(xs, curve,
                 linewidth=1,
                 color="red",
                 label=f"{l:.3e} · n log n")

        plt.xscale("log")
        plt.yscale("log")

        # Optional title
        # if types and cls in types:
        #     plt.title(types[cls])

        plt.xlabel("Number of Items (n)")
        plt.ylabel("RECORD Time (s)")
        plt.legend()

        plt.savefig(output_path(f"plot_classe_{cls}.png"),
                    dpi=300,
                    bbox_inches="tight")
        plt.close()


# =====================================================
# Global Fit + Hexbin
# =====================================================

def plot_global_fit(table, exclude_classes=None):

    if exclude_classes is not None:
        table = table[~table.Class.isin(exclude_classes)]

    cmap = plt.cm.viridis.copy()
    cmap.set_under("white")

    n_all = table["N_items"].astype(float).values
    t_all = table["RECORD_Time"].astype(float).values

    l_global, _ = curve_fit(nlogn, n_all, t_all, maxfev=5000)
    l_global = l_global[0]

    xs = np.linspace(min(n_all), max(n_all), 300)
    curve = nlogn(xs, l_global)

    plt.figure(figsize=(7, 5))

    hb = plt.hexbin(
        np.log10(n_all),
        t_all,
        gridsize=50,
        mincnt=1,
        cmap=cmap
    )

    plt.plot(np.log10(xs),
             curve,
             color="red",
             linewidth=3,
             label=f"t = {l_global:.3e} · n log n")

    plt.xlabel(r"$\log_{10}(n)$")
    plt.ylabel("tempo (s)")
    plt.title("Ajuste Global — Todas as Classes")

    cb = plt.colorbar(hb)
    cb.set_label("densidade")

    plt.legend()

    plt.savefig(output_path("plot_global_todas_classes_hexbin.png"),
                dpi=300,
                bbox_inches="tight")
    plt.close()


# =====================================================
# Inline Usage (clean flow)
# =====================================================

types = {
    1: "Uncorrelated",
    2: "Weakly correlated",
    3: "Strongly correlated",
    4: "Inverse strongly correlated",
    5: "Almost strongly correlated",
    6: "Subset sum",
    9: "Uncorrelated with similar weights",
    11: "Uncorrelated span",
    12: "Weakly correlated span",
    13: "Strongly correlated span",
    14: "Multiple strongly correlated",
    15: "Profit ceiling",
    16: "Circle",
}

fits = compute_class_fits(table)

plot_per_class(table, fits, types=types)

plot_global_fit(table, exclude_classes=[6])
