import os
import glob
import sys
import subprocess
import argparse
from pathlib import Path

from record_benchmark import compile_record as compile_solver, solver_command, write_record_summary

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

def run_solver(file_path, solver_executable, timelimit):
    filename = os.path.basename(file_path)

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

        # If valid output, possibly average 20 runs
        if len(parts) == 4:
            try:
                solver_time = float(parts[3])

                if solver_time < 0.1:
                    total_time = solver_time
                    runs = 1
                    total_runs = 20

                    for _ in range(1, total_runs):
                        r = run_once()
                        out = (r.stdout or "").strip().split()
                        if len(out) == 4:
                            total_time += float(out[3])
                            runs += 1

                    parts[3] = str(total_time / runs)

            except Exception:
                pass

        return filename, parts, False

    except subprocess.TimeoutExpired:
        return filename, [], True


def run(solver_executable, input_directory, timelimit=4000, log_dir="."):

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
        input_files = natsorted([
            os.path.join(input_directory, f)
            for f in os.listdir(input_directory)
            if os.path.isfile(os.path.join(input_directory, f))
        ])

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
                file_path, solver_executable, timelimit
            )
            log_line = process_result(filename, parts, py_timeout)
            log.write(log_line)
            log.flush()

    return count_opt, count_tle, count_mle, runtimes, gaps, values


# =====================================================
# Main experiment
# =====================================================

def load_ret_from_logs(solvers, dirs, log_dir="."):
    ret = []
    for dir in dirs:
        dir_name = os.path.basename(os.path.normpath(dir))
        for solver in solvers:
            solver_name = os.path.basename(solver)
            log_file = os.path.join(log_dir, f"{solver_name}_{dir_name}.log")
            if not os.path.exists(log_file):
                print(f"[warn] missing log, skipping: {log_file}")
                continue
            with open(log_file, "r") as f:
                idx = 0
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        value = int(parts[1])
                        gap = int(parts[2])
                        runtime = float(parts[3])
                    except Exception:
                        continue
                    ret.append([solver, dir, idx, runtime, gap, value])
                    idx += 1
    return ret


def run_experiments(run_solvers=True, log_dir=".", compile_solvers=True, instance_root=None):
    solvers = [os.fspath(SOURCE_DIR / "RECORD")]

    dirs = natsorted([
        d for d in glob.glob(os.fspath((Path(instance_root) if instance_root else DATA_DIR / "bounded_instances") / "*"))
        if os.path.isdir(d)
    ])

    if not run_solvers:
        # Baseline names identify archived logs, never executable programs.
        archived_solvers = solvers + [os.fspath(SOURCE_DIR / "Combo"), os.fspath(SOURCE_DIR / "Bouknap")]
        return load_ret_from_logs(archived_solvers, dirs, log_dir=log_dir)

    if compile_solvers:
        for solver in solvers:
            compile_solver(solver)

    ret = []

    for dir in dirs:
        for solver in solvers:
            count_opt, count_tle, count_mle, times, gaps, values = run(
                solver, dir, timelimit=4000, log_dir=log_dir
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
    parser.add_argument("--no-compile-solvers", "--no-compile", action="store_true")
    parser.add_argument(
        "--no-run-solvers",
        action="store_true",
        help="Do not execute solvers; build tables only from existing logs."
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory where log files are read/written."
    )
    return parser.parse_args()


ARGS = parse_args()
log_dir = ARGS.log_dir or os.fspath(
    (RESULTS_DIR if ARGS.no_run_solvers else RESULTS_DIR / "new_runs") / "bounded_results"
)
ret = run_experiments(
    run_solvers=not ARGS.no_run_solvers, log_dir=log_dir,
    compile_solvers=not ARGS.no_compile_solvers, instance_root=ARGS.instance_root,
)

if not ARGS.no_run_solvers:
    write_record_summary(ret, log_dir)
    sys.exit(0)



# =====================================================
# Table
# =====================================================

def build_dataframe(ret):
    df = pd.DataFrame(
        ret,
        columns=["solver", "instance", "id", "time", "gap_abs", "value"]
    )

    df["solver"] = df["solver"].map(lambda x: os.path.basename(x).upper())
    df["time"] = df["time"].astype(float)
    df["gap_abs"] = df["gap_abs"].astype(int)
    df["value"] = df["value"].astype(int)
    df["id"] = df["id"].astype(int)
    df["gap_rel"] = df["gap_abs"] / (df["value"] + df["gap_abs"])

    df[["Class", "N_items", "Data Range"]] = (
        df.instance
        .str.extract(r"bknap_(\d+)_(\d+)_(\d+)")
        .astype(int)
    )

    return df


def raw_gmean(x):
    return gmean(x)


def add_statistics(df):
    grouped = (
        df.groupby(["Class", "N_items", "Data Range", "solver"], as_index=False)
          .agg(
              n_instances=("id", "count"),
              n_opt=("gap_abs", lambda x: int((x == 0).sum())),
              abs_gap_mean=("gap_abs", "mean"),
              time_gmean=("time", raw_gmean),
          )
    )

    solver_order = ["RECORD", "COMBO", "BOUKNAP"]
    metric_order = ["n_opt", "abs_gap_mean", "time_gmean"]

    pivot = grouped.pivot(
        index=["Class", "N_items", "Data Range"],
        columns="solver",
        values=metric_order
    )

    full_cols = pd.MultiIndex.from_product([metric_order, solver_order])
    pivot = pivot.reindex(columns=full_cols)
    pivot.columns = [f"{metric}__{solver}" for metric, solver in pivot.columns]
    pivot = pivot.reset_index()

    counts = (
        grouped.groupby(["Class", "N_items", "Data Range"], as_index=False)["n_instances"]
               .first()
    )

    table = counts.merge(pivot, on=["Class", "N_items", "Data Range"], how="left")

    for solver in solver_order:
        table[f"time_gmean__{solver}"] *= 1000.0

    table = table.rename(columns={
        "N_items": "N",
        "n_opt__COMBO": "COMBO OPT",
        "n_opt__BOUKNAP": "BOUKNAP OPT",
        "n_opt__RECORD": "RECORD OPT",
        "abs_gap_mean__COMBO": "COMBO AbsGap",
        "abs_gap_mean__BOUKNAP": "BOUKNAP AbsGap",
        "abs_gap_mean__RECORD": "RECORD AbsGap",
        "time_gmean__COMBO": "COMBO Time (ms)",
        "time_gmean__BOUKNAP": "BOUKNAP Time (ms)",
        "time_gmean__RECORD": "RECORD Time (ms)",
    })

    table["B/A"] = table["BOUKNAP Time (ms)"] / table["RECORD Time (ms)"]
    table["C/A"] = table["COMBO Time (ms)"] / table["RECORD Time (ms)"]

    table = table[[
        "Class", "N", "Data Range", "n_instances",
        "BOUKNAP OPT", "BOUKNAP AbsGap", "BOUKNAP Time (ms)",
        "COMBO OPT", "COMBO AbsGap", "COMBO Time (ms)",
        "RECORD OPT", "RECORD Time (ms)",
        "B/A", "C/A"
    ]]
    table = table.rename(columns={"n_instances": "#"})
    table["COMBO OPT"] = table["COMBO OPT"].astype(int)
    table["BOUKNAP OPT"] = table["BOUKNAP OPT"].astype(int)
    table["RECORD OPT"] = table["RECORD OPT"].astype(int)

    table = table.sort_values(["Class", "N", "Data Range"]).reset_index(drop=True)

    return table


def weighted_mean(values, weights):
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    return np.sum(v * w) / np.sum(w)

def weighted_gmean(values, weights):
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    finite_mask = np.isfinite(v) & np.isfinite(w)
    v = v[finite_mask]
    w = w[finite_mask]
    if v.size == 0:
        return 0.0
    if np.any(v <= 0):
        return 0.0
    mask = np.isfinite(v) & np.isfinite(w)
    if not np.any(mask):
        return 0.0
    v = v[mask]
    w = w[mask]
    return float(np.exp(np.sum(w * np.log(v)) / np.sum(w)))


def add_total_row(df, total_source=None):
    src = df if total_source is None else total_source
    w = df["#"]
    total_row = {}

    sum_cols = ["#", "RECORD OPT", "COMBO OPT", "BOUKNAP OPT"]
    weighted_cols = [
        "COMBO AbsGap", "BOUKNAP AbsGap",
        "RECORD Time (ms)", "COMBO Time (ms)", "BOUKNAP Time (ms)",
        "C/A", "B/A"
    ]
    gmean_cols = {"RECORD Time (ms)", "COMBO Time (ms)", "BOUKNAP Time (ms)"}

    for col in sum_cols:
        if col in src.columns:
            total_row[col] = src[col].sum()

    for col in weighted_cols:
        if col in src.columns:
            ws = src["#"] if "#" in src.columns else w
            if col in gmean_cols:
                total_row[col] = weighted_gmean(src[col], ws)
            else:
                total_row[col] = weighted_mean(src[col], ws)

    total_row["Class"] = "Total"
    total_row["N"] = ""
    total_row["Data Range"] = ""

    for col in df.columns:
        if col not in total_row:
            total_row[col] = ""

    out = pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)
    out["COMBO OPT"] = out["COMBO OPT"].astype(int)
    out["BOUKNAP OPT"] = out["BOUKNAP OPT"].astype(int)
    out["RECORD OPT"] = out["RECORD OPT"].astype(int)
    return out


def table_to_latex_with_grouped_header(table_df, drop_combo_abs_gap=False):
    table_fmt = table_df.copy()

    def class_cell(v):
        s = str(v)
        if s.isdigit():
            name = CLASS_NAMES.get(int(s), s)
            return r"\makecell{" + r"\\".join(name.split()) + "}"
        return s

    def data_range_cell(v):
        if v == "" or pd.isna(v):
            return ""
        return f"$10^{{{int(np.log10(float(v)))}}}$"

    def n_cell(v):
        if v == "" or pd.isna(v):
            return ""
        x = int(v)
        if x > 0:
            lg = np.log10(float(x))
            if abs(lg - round(lg)) < 1e-9:
                return f"$10^{{{int(round(lg))}}}$"
        return str(x)

    def fmt_int(v):
        if v == "" or pd.isna(v):
            return ""
        return str(int(v))

    def fmt_float(v):
        if v == "" or pd.isna(v):
            return ""
        return f"{float(v):.2f}"

    def fmt_time_ms(v):
        if v == "" or pd.isna(v):
            return ""
        x = float(v)
        if x > 100.0:
            s = f"{x:.1e}"
            mantissa, exp = s.split("e")
            exp_i = int(exp)
            return f"{mantissa}e{exp_i}"
        return f"{x:.2f}"

    def rounded_time_ms(v):
        if v == "" or pd.isna(v):
            return np.nan
        x = float(v)
        if x > 100.0:
            return float(f"{x:.1e}")
        return round(x, 2)

    def fmt_abs_gap(v):
        if v == "" or pd.isna(v):
            return ""
        x = float(v)
        if x == 0.0:
            return "0"
        if abs(x) > 100.0:
            s = f"{x:.1e}"
            mantissa, exp = s.split("e")
            exp_i = int(exp)
            return f"{mantissa}e{exp_i}"
        return f"{x:.2f}"

    def fmt_ratio(v):
        if v == "" or pd.isna(v):
            return ""
        x = float(v)
        if x > 100.0:
            s = f"{x:.1e}"
            mantissa, exp = s.split("e")
            exp_i = int(exp)
            return f"{mantissa}e{exp_i}"
        return f"{x:.2f}"

    def bold_if(text, cond):
        return rf"\textbf{{{text}}}" if cond else text

    def row_to_latex(r, class_field):
        t_b = rounded_time_ms(r["BOUKNAP Time (ms)"])
        t_c = rounded_time_ms(r["COMBO Time (ms)"])
        t_a = rounded_time_ms(r["RECORD Time (ms)"])
        t_min = min(t_b, t_c, t_a)

        b_time = bold_if(fmt_time_ms(t_b), t_b <= 1.05 * t_min)
        c_time = bold_if(fmt_time_ms(t_c), t_c <= 1.05 * t_min)
        a_time = bold_if(fmt_time_ms(t_a), t_a <= 1.05 * t_min)

        if drop_combo_abs_gap:
            return (
                f"{class_field} & {n_cell(r['N'])} & {data_range_cell(r['Data Range'])} & "
                f"{fmt_int(r['BOUKNAP OPT'])} & {fmt_abs_gap(r['BOUKNAP AbsGap'])} & {b_time} & "
                f"{c_time} & {a_time} \\\\"
            )

        return (
            f"{class_field} & {n_cell(r['N'])} & {data_range_cell(r['Data Range'])} & "
            f"{fmt_int(r['BOUKNAP OPT'])} & {fmt_abs_gap(r['BOUKNAP AbsGap'])} & {b_time} & "
            f"{fmt_int(r['COMBO OPT'])} & {fmt_abs_gap(r['COMBO AbsGap'])} & {c_time} & "
            f"{a_time} \\\\"
        )

    lines = []
    if drop_combo_abs_gap:
        lines.append(r"\begin{tabular}{l c c c c c c c}")
        lines.append(r"\toprule")
        lines.append(r"\multicolumn{3}{c}{} & \multicolumn{3}{c}{\textbf{BOUKNAP}} & \multicolumn{1}{c}{\textbf{COMBO}} & \multicolumn{1}{c}{\textbf{RECORD}} \\")
        lines.append(r"\cmidrule(lr){4-6} \cmidrule(lr){7-7} \cmidrule(lr){8-8}")
        lines.append(r"Class & $N$ & $R$ & \#OPT & \makecell{Abs\\Gap} & \makecell{Avg\\Time \\(ms)} & \makecell{Avg\\Time \\(ms)} & \makecell{Avg\\Time \\(ms)} \\")
    else:
        lines.append(r"\begin{tabular}{l c c c c c c c c c}")
        lines.append(r"\toprule")
        lines.append(r"\multicolumn{3}{c}{} & \multicolumn{3}{c}{\textbf{BOUKNAP}} & \multicolumn{3}{c}{\textbf{COMBO}} & \multicolumn{1}{c}{\textbf{RECORD}} \\")
        lines.append(r"\cmidrule(lr){4-6} \cmidrule(lr){7-9} \cmidrule(lr){10-10}")
        lines.append(r"Class & $N$ & $R$ & \#OPT & \makecell{Abs\\Gap} & \makecell{Avg\\Time \\(ms)} & \#OPT & \makecell{Abs\\Gap} & \makecell{Avg\\Time \\(ms)} & \makecell{Avg\\Time \\(ms)} \\")
    lines.append(r"\midrule")

    class_vals = table_fmt["Class"].tolist()
    i = 0
    while i < len(table_fmt):
        row = table_fmt.iloc[i]
        cls = class_vals[i]
        cls_str = str(cls)
        if cls_str.isdigit():
            j = i
            while j < len(table_fmt) and str(class_vals[j]) == cls_str:
                j += 1
            span = j - i
            class_col = rf"\multirow{{{span}}}{{*}}{{{class_cell(cls_str)}}}"
            for k in range(i, j):
                r = table_fmt.iloc[k]
                class_field = class_col if k == i else ""
                lines.append(row_to_latex(r, class_field))
            lines.append(r"\hline")
            i = j
        else:
            lines.append(row_to_latex(row, cls_str))
            i += 1

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def generate_latex_tables(table):
    ordered_classes = [1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 14, 15, 16]
    table_1_classes = ordered_classes[:7]
    table_2_classes = ordered_classes[7:]

    table_1 = table[table["Class"].isin(table_1_classes)].copy()
    table_2 = table[table["Class"].isin(table_2_classes)].copy()
    table_1["class_order"] = table_1["Class"].map({c: i for i, c in enumerate(table_1_classes)})
    table_2["class_order"] = table_2["Class"].map({c: i for i, c in enumerate(table_2_classes)})
    table_1 = table_1.sort_values(["class_order", "N", "Data Range"]).drop(columns=["class_order"])
    table_2 = table_2.sort_values(["class_order", "N", "Data Range"]).drop(columns=["class_order"])

    table_2 = add_total_row(table_2, total_source=table)

    def to_subtable(tabular, width):
        return (
            f"\\begin{{subtable}}[t]{{{width}\\textwidth}}\n"
            "\\centering\n"
            "\\resizebox{\\linewidth}{!}{%\n"
            f"{tabular}\n"
            "}\n"
            "\\end{subtable}\n"
        )

    latex_1 = to_subtable(table_to_latex_with_grouped_header(table_1, drop_combo_abs_gap=True), "0.46")
    latex_2 = to_subtable(table_to_latex_with_grouped_header(table_2, drop_combo_abs_gap=False), "0.54")
    return latex_1, latex_2


df = build_dataframe(ret)
table = add_statistics(df)
latex_table_1, latex_table_2 = generate_latex_tables(table)

print(r"\begin{table}[htbp]")
print(r"\caption{Comparison between COMBO, BOUKNAP, and RECORD on bounded benchmark classes. \label{tab::bounded}}")
print(r"\centering")
print(latex_table_1.rstrip() + "%")
print(r"\hfill%")
print(latex_table_2.rstrip())
print(r"\end{table}")
