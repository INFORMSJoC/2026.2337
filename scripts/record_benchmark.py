# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Renan F. Franco da Silva, Thiago A. de Queiroz,
# Rafael C. S. Schouery

"""Build and run RECORD, and summarize its benchmark measurements."""

import csv
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent


def require_record(executable):
    path = Path(executable).resolve()
    if path != REPO_ROOT / "source" / "RECORD":
        raise ValueError("These experiment runners execute only RECORD.")
    return path


def compile_record(executable):
    require_record(executable)
    subprocess.run(["make", "record"], cwd=REPO_ROOT, check=True)


def solver_command(executable):
    path = require_record(executable)
    if hasattr(os, "sched_getaffinity") and shutil.which("taskset"):
        cpu = min(os.sched_getaffinity(0))
        return ["taskset", "-c", str(cpu), str(path)]
    return [str(path)]


def write_record_summary(rows, log_dir):
    if not rows:
        raise SystemExit("No RECORD measurements found; check the instance directory.")
    groups = {}
    for row in rows:
        require_record(row[0])
        name = Path(row[1]).name
        family = "jooken_instances" if name.startswith("n_") else name
        groups.setdefault(family, []).append(row)
    summary = []
    for family, measurements in sorted(groups.items()):
        times = [float(row[3]) for row in measurements
                 if math.isfinite(float(row[3])) and float(row[3]) >= 0]
        mean = (0.0 if any(t == 0 for t in times)
                else statistics.geometric_mean(times) if times else "")
        summary.append([family, len(measurements),
                        sum(int(row[4]) == 0 for row in measurements), mean])
    header = ["family", "instances", "zero_gap", "time_geomean_seconds"]
    output = Path(log_dir) / "RECORD_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(summary)
    writer = csv.writer(sys.stdout)
    writer.writerow(header)
    writer.writerows(summary)
    print(f"Saved RECORD summary: {output}")
