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
                    total_runs = 20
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


def normalize_status_runtime(value, gap, runtime, status):
    status = status.upper()
    if status == "MLE":
        return value, gap, 1200.0, "TLE"
    return value, gap, runtime, status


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
    statuses = []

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
                        value = int(parts[1])
                        gap = int(parts[2])
                        runtime = float(parts[3])
                        status = parts[4].upper()
                        value, gap, runtime, status = normalize_status_runtime(
                            value, gap, runtime, status
                        )
                        values.append(value)
                        gaps.append(gap)
                        runtimes.append(runtime)
                        statuses.append(status)
                    except:
                        pass

                    status = statuses[-1] if statuses else parts[4].upper()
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
        original_status = status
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
                    original_status = "MLE"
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

        value, gap, runtime, status = normalize_status_runtime(value, gap, runtime, status)
        if status == "TLE" and original_status == "MLE":
            count_mle -= 1
            count_tle += 1

        if not expected:
            print(
                f"[ERROR] {filename}\n"
                f"  raw parts : {parts}\n"
                f"  parsed as : status={status}, value={value}, gap={gap}, time={runtime}"
            )

        runtimes.append(runtime)
        gaps.append(gap)
        values.append(value)
        statuses.append(status)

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
    return count_opt, count_tle, count_mle, runtimes, gaps, values, statuses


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
                            status = parts[4].upper()
                            value, gap, runtime, status = normalize_status_runtime(
                                value, gap, runtime, status
                            )
                        except Exception:
                            value = -1
                            gap = -1
                            runtime = timelimit
                            status = "PARSE_ERROR"
                        processed[solver].add(inst_name)
                        cached_results[solver][inst_name] = [
                            solver,
                            inst_name,
                            idx_per_solver[solver],
                            runtime,
                            gap,
                            value,
                            status,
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
            value, gap, runtime, status = normalize_status_runtime(value, gap, runtime, status)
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
            ret.append([solver, inst_name, idx_per_solver[solver], runtime, gap, value, status])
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
        return read_archived_logs(archived_solvers, dirs, log_dir, include_status=True)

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
            count_opt, count_tle, count_mle, times, gaps, values, statuses = run(
                solver,
                dir,
                timelimit=4000,
                log_dir=log_dir,
                repeat_fast=repeat_fast,
                use_parent_name_for_test=use_parent_name_for_test,
            )

            total_time = sum(times)

            for i, (t, g, v, status) in enumerate(zip(times, gaps, values, statuses)):
                ret.append([solver, dir, i, t, g, v, status])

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
        help="Build tables from existing logs without compiling or running solvers."
    )
    return parser.parse_args()


ARGS = parse_args()
log_dir = ARGS.log_dir or os.fspath(
    (RESULTS_DIR if ARGS.no_run_solvers else RESULTS_DIR / "new_runs") / ("jooken_instances_results" if ARGS.instance_set == "problem" else "pisinger_results")
)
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
        columns=["solver", "instance", "id", "time", "gap_abs", "value", "status"]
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
        values=["time", "gap_abs", "rel_gap", "status"]
    ).reset_index()

    flat_columns = []
    solver_alias = {
        "Combo": "COMBO",
        "RECORD": "RECORD",
    }
    metric_alias = {
        "time": "Time",
        "gap_abs": "gapAbs",
        "rel_gap": "relGap",
        "status": "status",
    }
    for metric, solver in table.columns:
        if metric in {"instance", "id"}:
            flat_columns.append(metric)
        else:
            solver_name = solver_alias.get(os.path.basename(solver), os.path.basename(solver))
            metric_name = metric_alias.get(metric, metric)
            flat_columns.append(f"{solver_name}_{metric_name}")
    table.columns = flat_columns

    knap_meta = table.instance.str.extract(r"knapPI_(\d+)_(\d+)_(\d+)")
    prob_meta = table.instance.str.extract(r"n_(\d+)_c_(\d+)_g_(\d+)_")

    parsed = pd.DataFrame(index=table.index, columns=["Class", "N_items", "Capacity", "group"], dtype=float)
    knap_mask = knap_meta[0].notna()
    prob_mask = (~knap_mask) & prob_meta[0].notna()

    parsed.loc[knap_mask, "Class"] = knap_meta.loc[knap_mask, 0].astype(int)
    parsed.loc[knap_mask, "N_items"] = knap_meta.loc[knap_mask, 1].astype(int)
    parsed.loc[knap_mask, "Capacity"] = knap_meta.loc[knap_mask, 2].astype(int)
    parsed.loc[knap_mask, "group"] = 0

    parsed.loc[prob_mask, "Class"] = 0
    parsed.loc[prob_mask, "N_items"] = prob_meta.loc[prob_mask, 0].astype(int)
    parsed.loc[prob_mask, "Capacity"] = prob_meta.loc[prob_mask, 1].astype(int)
    parsed.loc[prob_mask, "group"] = prob_meta.loc[prob_mask, 2].astype(int)

    table = table.loc[knap_mask | prob_mask].copy()
    table[["Class", "N_items", "Capacity", "group"]] = parsed.loc[knap_mask | prob_mask].astype(int).values

    for col in [
        "COMBO_Time", "RECORD_Time",
        "COMBO_gapAbs", "RECORD_gapAbs",
        "COMBO_relGap", "RECORD_relGap",
    ]:
        if col in table.columns:
            table[col] = pd.to_numeric(table[col], errors="coerce")

    table = table.drop(columns={"instance"})

    return table


# =====================================================
# Statistics
# =====================================================

def add_statistics(table, tol=1.05, drop_gaps=True):
    table = table.copy()
    table["group"] = table["group"].apply(
        lambda g: "2--6" if int(g) in {2, 6}
        else ("10--14" if int(g) in {10, 14} else str(int(g)))
    )

    table["Ratios"] = table.COMBO_Time / table.RECORD_Time

    table["Winner"] = np.where(
        table["Ratios"] <= 1/tol, "COMBO",
        np.where(
            table["Ratios"] >= tol, "RECORD",
            "Tie"
        )
    )

    def gmean(x):
        values = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        return np.exp(np.mean(np.log(values))) if len(values) > 0 else 0

    agg_dict = {
        "n_instances":    ("RECORD_Time", "count"),
        "COMBO_Time":     ("COMBO_Time", gmean),
        "COMBO_std":      ("COMBO_Time", "std"),
        "COMBO_gapAbs_mean": ("COMBO_gapAbs", "mean"),
        "COMBO_failures": ("COMBO_status", lambda x: ((x == "MLE") | (x == "TLE")).sum()),
        "COMBO_TLEstar":  ("COMBO_status", lambda x: 0),
        "RECORD_Time":    ("RECORD_Time", gmean),
        "RECORD_std":     ("RECORD_Time", "std"),
        "RECORD_gapAbs_mean": ("RECORD_gapAbs", "mean"),
        "RECORD_TLE":     ("RECORD_status", lambda x: (x == "TLE").sum()),
        "RECORD_TLEstar": ("RECORD_status", lambda x: 0),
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
        table.groupby(["N_items", "Capacity", "group"])
             .agg(**agg_dict)
             .reset_index()
    )

    tle_star = (
        table.assign(
            COMBO_TLEstar=((table["COMBO_status"] == "TLE") & (table["COMBO_gapAbs"] == 0)).astype(int),
            RECORD_TLEstar=((table["RECORD_status"] == "TLE") & (table["RECORD_gapAbs"] == 0)).astype(int),
        )
        .groupby(["N_items", "Capacity", "group"])[["COMBO_TLEstar", "RECORD_TLEstar"]]
        .sum()
        .reset_index()
    )
    grouped = grouped.drop(columns=["COMBO_TLEstar", "RECORD_TLEstar"]).merge(
        tle_star,
        on=["N_items", "Capacity", "group"],
        how="left",
    )

    def format_capacity_power(capacity):
        exponent = np.log10(float(capacity))
        rounded = int(round(exponent))
        if np.isclose(exponent, rounded):
            return rf"$10^{{{rounded}}}$"
        return rf"$10^{{{exponent:.2f}}}$"

    grouped["Capacity"] = grouped["Capacity"].apply(format_capacity_power)
    grouped.columns = grouped.columns.str.replace("_", " ", regex=False)

    return grouped


# =====================================================
# Grouped LaTeX
# =====================================================

def generate_grouped_latex_table(grouped, table):
    grouped = grouped.copy()
    table = table.copy()

    table["group"] = table["group"].apply(
        lambda g: "2--6" if int(g) in {2, 6}
        else ("10--14" if int(g) in {10, 14} else str(int(g)))
    )
    table["Ratios"] = table["COMBO_Time"] / table["RECORD_Time"]
    table["Winner"] = np.where(
        table["Ratios"] <= 1/1.05, "COMBO",
        np.where(table["Ratios"] >= 1.05, "RECORD", "Tie")
    )

    def group_sort_key(group_value):
        if group_value == "2--6":
            return 2.5
        if group_value == "10--14":
            return 10.5
        return float(group_value)

    grouped["group_sort"] = grouped["group"].apply(group_sort_key)
    grouped["capacity_sort"] = grouped["Capacity"].str.extract(r"\{([^}]+)\}").astype(float)
    grouped = grouped.sort_values(["N items", "capacity_sort", "group_sort"]).drop(
        columns=["group_sort", "capacity_sort"]
    )

    def bold_if(text, cond):
        return rf"\textbf{{{text}}}" if cond else text

    def sci_text(value):
        value = float(value)
        if value == 0:
            return "0"
        base, exp = f"{value:.1e}".split("e")
        sign = exp[0]
        digits = str(int(exp[1:]))
        return f"{base}e{sign}{digits}"

    show_combo_extras = (
        grouped[["COMBO gapAbs mean", "COMBO failures", "COMBO TLEstar"]]
        .fillna(0)
        .to_numpy(dtype=float)
        .sum()
        > 0
    )
    show_record_extras = (
        grouped[["RECORD gapAbs mean", "RECORD TLE", "RECORD TLEstar"]]
        .fillna(0)
        .to_numpy(dtype=float)
        .sum()
        > 0
    )

    combo_cols = 3 + (3 if show_combo_extras else 0)
    record_cols = 3 + (3 if show_record_extras else 0)
    colspec = "cccc|" + ("r" * combo_cols) + "|" + ("r" * record_cols) + "|rr"

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\caption{Comparison between COMBO and RECORD on Jooken benchmark. \label{tab::new_instances}}")
    lines.append(r"\centering")
    lines.append(r"\renewcommand{\arraystretch}{0.9}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(rf"\begin{{tabular}}{{{colspec}}}")
    lines.append(r"\toprule")
    lines.append(
        rf"\multicolumn{{4}}{{c}}{{}} & "
        rf"\multicolumn{{{combo_cols}}}{{c}}{{\textbf{{COMBO}}}} & "
        rf"\multicolumn{{{record_cols}}}{{c}}{{\textbf{{RECORD}}}} & \\"
    )
    lines.append(
        rf"\cmidrule(lr){{5-{4 + combo_cols}}} "
        rf"\cmidrule(lr){{{5 + combo_cols}-{4 + combo_cols + record_cols}}}"
    )

    header_parts = [r"$n$", "Capacity", r"$g$", r"$\#\text{inst}$"]
    header_parts.extend([
        r"\makecell{Avg\\time\\(s)}",
        r"\makecell{Std\\time\\(s)}",
        r"\makecell{Wins}",
    ])
    if show_combo_extras:
        header_parts.extend([
            r"\makecell{Avg\\abs\\gap}",
            r"\makecell{TL}",
            r"\makecell{TL$^{*}$}",
        ])
    header_parts.extend([
        r"\makecell{Avg\\time\\(s)}",
        r"\makecell{Std\\time\\(s)}",
        r"\makecell{Wins}",
    ])
    if show_record_extras:
        header_parts.extend([
            r"\makecell{Avg\\abs\\gap}",
            r"\makecell{TL}",
            r"\makecell{TL$^{*}$}",
        ])
    header_parts.append(r"\makecell{Ties}")
    header_parts.append(r"\makecell{Avg\\ratio}")
    lines.append(" & ".join(header_parts) + r" \\")
    lines.append(r"\midrule")

    current_n = None
    rows_per_n = grouped.groupby("N items").size().to_dict()
    for _, row in grouped.iterrows():
        n_items = int(row["N items"])
        capacity = row["Capacity"]
        group_value = row["group"]
        n_inst = int(row["n instances"])
        combo_time = float(row["COMBO Time"])
        combo_std = float(row["COMBO std"])
        combo_wins = int(row["COMBO wins"])
        combo_gap_abs_mean = float(row["COMBO gapAbs mean"])
        combo_failures = int(row["COMBO failures"])
        combo_tle_star = int(row["COMBO TLEstar"])
        record_time = float(row["RECORD Time"])
        record_std = float(row["RECORD std"])
        record_wins = int(row["RECORD wins"])
        record_gap_abs_mean = float(row["RECORD gapAbs mean"])
        record_tle = int(row["RECORD TLE"])
        record_tle_star = int(row["RECORD TLEstar"])
        ties = int(row["Ties"])
        ratio = float(row["mean of ratios"])

        if current_n is not None and current_n != n_items:
            lines.append(r"\hline")
        n_label = rf"\multirow{{{rows_per_n[n_items]}}}{{*}}{{{n_items}}}" if current_n != n_items else ""
        current_n = n_items

        combo_time_s = bold_if(f"{combo_time:.3f}", combo_time < (record_time * 1.05))
        record_time_s = bold_if(f"{record_time:.3f}", record_time < (combo_time * 1.05))
        combo_wins_s = bold_if(f"{combo_wins}", combo_wins >= record_wins)
        record_wins_s = bold_if(f"{record_wins}", record_wins >= combo_wins)
        ratio_s = bold_if(f"{ratio:.2f}", ratio > 1.05)

        row_parts = [
            n_label,
            f"{capacity}",
            f"{group_value}",
            f"{n_inst}",
            combo_time_s,
            f"{combo_std:.3f}",
            combo_wins_s,
        ]
        if show_combo_extras:
            row_parts.extend([
                sci_text(combo_gap_abs_mean),
                f"{combo_failures}",
                f"{combo_tle_star}",
            ])

        row_parts.extend([
            record_time_s,
            f"{record_std:.3f}",
            record_wins_s,
        ])
        if show_record_extras:
            row_parts.extend([
                sci_text(record_gap_abs_mean),
                f"{record_tle}",
                f"{record_tle_star}",
            ])
        row_parts.append(f"{ties}")
        row_parts.append(ratio_s)
        lines.append(" & ".join(row_parts) + r" \\")

    def gmean(x):
        values = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        return np.exp(np.mean(np.log(values))) if len(values) > 0 else 0

    total_combo_time = float(gmean(table["COMBO_Time"]))
    total_combo_std = float(pd.to_numeric(table["COMBO_Time"], errors="coerce").std())
    total_record_time = float(gmean(table["RECORD_Time"]))
    total_record_std = float(pd.to_numeric(table["RECORD_Time"], errors="coerce").std())
    total_ratio = float(gmean(table["Ratios"]))
    total_parts = [
        r"\textbf{Total}",
        "--",
        "--",
        f"{int(len(table))}",
        bold_if(f"{total_combo_time:.3f}", total_combo_time < (total_record_time * 1.05)),
        f"{total_combo_std:.3f}",
        bold_if(f"{int((table['Winner'] == 'COMBO').sum())}", int((table["Winner"] == "COMBO").sum()) >= int((table["Winner"] == "RECORD").sum())),
    ]
    if show_combo_extras:
        total_parts.extend([
            sci_text(pd.to_numeric(table['COMBO_gapAbs'], errors='coerce').mean()),
            f"{int(((table['COMBO_status'] == 'MLE') | (table['COMBO_status'] == 'TLE')).sum())}",
            f"{int(((table['COMBO_status'] == 'TLE') & (table['COMBO_gapAbs'] == 0)).sum())}",
        ])
    total_parts.extend([
        bold_if(f"{total_record_time:.3f}", total_record_time < (total_combo_time * 1.05)),
        f"{total_record_std:.3f}",
        bold_if(f"{int((table['Winner'] == 'RECORD').sum())}", int((table["Winner"] == "RECORD").sum()) >= int((table["Winner"] == "COMBO").sum())),
    ])
    if show_record_extras:
        total_parts.extend([
            sci_text(pd.to_numeric(table['RECORD_gapAbs'], errors='coerce').mean()),
            f"{int((table['RECORD_status'] == 'TLE').sum())}",
            f"{int(((table['RECORD_status'] == 'TLE') & (table['RECORD_gapAbs'] == 0)).sum())}",
        ])
    total_parts.append(f"{int((table['Winner'] == 'Tie').sum())}")
    total_parts.append(bold_if(f"{total_ratio:.2f}", total_ratio > 1.05))
    lines.append(r"\hline")
    lines.append(" & ".join(total_parts) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table}")
    return "\n".join(lines)

df = build_dataframe(ret)
table = build_pivot(df)
grouped = add_statistics(table, tol=1.05, drop_gaps=True)

latex_table = generate_grouped_latex_table(grouped, table)
print(latex_table)
