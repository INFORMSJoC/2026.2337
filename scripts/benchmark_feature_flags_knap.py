#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SOURCE_DIR = REPO_ROOT / "source"
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

DEFAULT_CPP = SOURCE_DIR / "RECORD.cpp"
DEFAULT_INSTANCE_ROOTS = [
    DATA_DIR / "knap_instances",
    DATA_DIR / "jooken_instances",
]
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "feature_ablation_knap"

FEATURE_MACROS = [
    "FEATURE_DIVISIBILITY_BOUND",
    "FEATURE_HEURISTIC_TRY_TO_EXTEND",
    "FEATURE_HEURISTIC_SAMPLE_LB",
    "FEATURE_HEURISTIC_SUBSET",
    "FEATURE_HEURISTIC_TWO_OPT",
    "FEATURE_COMPLETION_FEATURES",
    "FEATURE_ITEM_AGGREGATION",
    "FEATURE_MULTIPLICITY_REDUCTION",
    "FEATURE_FIX_BY_DOMINANCE",
    "FEATURE_SKIP_NEXTS",
    "FEATURE_SMART_EXPAND",
]


@dataclass(frozen=True)
class Variant:
    name: str
    disabled_macros: tuple[str, ...] = ()


@dataclass
class RunRow:
    variant: str
    instance_rel: str
    status: str
    value: Optional[int]
    states: Optional[int]
    solver_time: Optional[float]
    wall_time: float
    return_code: int
    output_file: str
    parse_error: str


def build_variants() -> list[Variant]:
    variants = [Variant("all_on", ())]
    for macro in FEATURE_MACROS:
        short = macro.removeprefix("FEATURE_").lower()
        variants.append(Variant(f"off_{short}", (macro,)))

    variants.append(
        Variant(
            "off_itemagg_multred_fixdom",
            ("FEATURE_ITEM_AGGREGATION", "FEATURE_MULTIPLICITY_REDUCTION", "FEATURE_FIX_BY_DOMINANCE"),
        )
    )
    return variants


def compile_variant(src_cpp: Path, out_bin: Path, disabled_macros: tuple[str, ...]) -> None:
    cmd = [
        "g++",
        "-std=c++23",
        "-O3",
        "-march=native",
        "-ffast-math",
        "-fopenmp-simd",
        "-DRECORD_VERBOSE=0",
    ]
    disabled_set = set(disabled_macros)
    for macro in FEATURE_MACROS:
        disable = macro in disabled_set
        # Dependency: itemAggregation OFF implies multiplicityReduction OFF.
        if "FEATURE_ITEM_AGGREGATION" in disabled_set and macro == "FEATURE_MULTIPLICITY_REDUCTION":
            disable = True
        value = "0" if disable else "1"
        cmd.append(f"-D{macro}={value}")
    cmd.extend([str(src_cpp), "-o", str(out_bin)])
    subprocess.run(cmd, check=True)


def collect_instances(roots: list[Path]) -> list[tuple[Path, Path]]:
    instances: list[tuple[Path, Path]] = []
    for root in roots:
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.name == "test.in" or p.suffix in {".in", ".txt"}:
                instances.append((root, p))
    return sorted(instances, key=lambda x: str(x[1]))


def parse_output(text: str) -> tuple[str, Optional[int], Optional[float], Optional[int], str]:
    parse_error = ""
    status = "UNKNOWN"
    value: Optional[int] = None
    solver_time: Optional[float] = None
    states: Optional[int] = None

    line_pattern = re.compile(r"^(OPT|TLE|MLE)\s+(-?\d+)\s+(-?\d+)\s+([0-9]+(?:\.[0-9]+)?)\s*$")
    for line in reversed(text.splitlines()):
        m = line_pattern.match(line.strip())
        if m:
            status = m.group(1)
            value = int(m.group(2))
            solver_time = float(m.group(4))
            break

    states_patterns = [
        re.compile(r"CNTD:\s*(\d+)"),
        re.compile(r"\bstates?\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    ]
    for pattern in states_patterns:
        matches = pattern.findall(text)
        if matches:
            states = int(matches[-1])
            break

    if status == "UNKNOWN":
        parse_error = "could_not_parse_status_value_time"
    return status, value, solver_time, states, parse_error


def run_single(
    bin_path: Path,
    instance: Path,
    instance_root: Path,
    timeout: int,
    raw_root: Path,
    variant_name: str,
    repeats: int,
) -> RunRow:
    rel = Path(instance_root.name) / instance.relative_to(instance_root)
    out_path = raw_root / variant_name / f"{str(rel).replace('/', '__')}.out"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = instance.read_bytes()
    run_env = os.environ.copy()
    run_env["OMP_NUM_THREADS"] = "1"
    run_env["OMP_DYNAMIC"] = "FALSE"
    samples: list[tuple[RunRow, str]] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [str(bin_path)],
                input=payload,
                capture_output=True,
                timeout=timeout if timeout > 0 else None,
                env=run_env,
            )
            wall = time.perf_counter() - t0
            text = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
            status, value, solver_time, states, parse_error = parse_output(text)
            samples.append(
                (
                    RunRow(
                        variant=variant_name,
                        instance_rel=str(rel),
                        status=status,
                        value=value,
                        states=states,
                        solver_time=solver_time,
                        wall_time=wall,
                        return_code=proc.returncode,
                        output_file=str(out_path),
                        parse_error=parse_error,
                    ),
                    text,
                )
            )
        except subprocess.TimeoutExpired as exc:
            wall = time.perf_counter() - t0
            text = ((exc.stdout or b"") + b"\n<timeout>\n" + (exc.stderr or b"")).decode("utf-8", errors="replace")
            samples.append(
                (
                    RunRow(
                        variant=variant_name,
                        instance_rel=str(rel),
                        status="TIMEOUT",
                        value=None,
                        states=None,
                        solver_time=None,
                        wall_time=wall,
                        return_code=124,
                        output_file=str(out_path),
                        parse_error=f"timeout={timeout}s",
                    ),
                    text,
                )
            )

    valid_solver = [x for x in samples if x[0].solver_time is not None]
    wall_median = statistics.median([x[0].wall_time for x in samples])
    if valid_solver:
        solver_median = statistics.median([x[0].solver_time for x in valid_solver if x[0].solver_time is not None])
        chosen_row, chosen_text = min(
            valid_solver,
            key=lambda x: abs((x[0].solver_time or 0.0) - solver_median),
        )
        chosen_row.solver_time = solver_median
    else:
        solver_median = None
        chosen_row, chosen_text = min(samples, key=lambda x: abs(x[0].wall_time - wall_median))
        chosen_row.solver_time = None

    chosen_row.wall_time = wall_median
    out_path.write_text(chosen_text, encoding="utf-8")
    return chosen_row


def write_runs_csv(path: Path, rows: list[RunRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variant",
                "instance",
                "status",
                "value",
                "states",
                "solver_time",
                "wall_time",
                "return_code",
                "output_file",
                "parse_error",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.variant,
                    r.instance_rel,
                    r.status,
                    "" if r.value is None else r.value,
                    "" if r.states is None else r.states,
                    "" if r.solver_time is None else f"{r.solver_time:.9f}",
                    f"{r.wall_time:.9f}",
                    r.return_code,
                    r.output_file,
                    r.parse_error,
                ]
            )


def write_comparison_csv(path: Path, rows: list[RunRow], baseline: str = "all_on") -> None:
    table: dict[tuple[str, str], RunRow] = {(r.variant, r.instance_rel): r for r in rows}
    instances = sorted({r.instance_rel for r in rows})
    variants = sorted({r.variant for r in rows if r.variant != baseline})

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "instance",
                "variant",
                "baseline_status",
                "variant_status",
                "baseline_value",
                "variant_value",
                "delta_value",
                "baseline_states",
                "variant_states",
                "delta_states",
                "baseline_time",
                "variant_time",
                "delta_time",
                "time_ratio",
            ]
        )
        for inst in instances:
            base = table.get((baseline, inst))
            for var in variants:
                row = table.get((var, inst))
                if base is None or row is None:
                    continue
                delta_value = (
                    (row.value - base.value) if (row.value is not None and base.value is not None) else None
                )
                delta_states = (
                    (row.states - base.states) if (row.states is not None and base.states is not None) else None
                )
                delta_time = (
                    (row.solver_time - base.solver_time)
                    if (row.solver_time is not None and base.solver_time is not None)
                    else None
                )
                time_ratio = (
                    (row.solver_time / base.solver_time)
                    if (row.solver_time is not None and base.solver_time not in (None, 0.0))
                    else None
                )
                w.writerow(
                    [
                        inst,
                        var,
                        base.status,
                        row.status,
                        "" if base.value is None else base.value,
                        "" if row.value is None else row.value,
                        "" if delta_value is None else delta_value,
                        "" if base.states is None else base.states,
                        "" if row.states is None else row.states,
                        "" if delta_states is None else delta_states,
                        "" if base.solver_time is None else f"{base.solver_time:.9f}",
                        "" if row.solver_time is None else f"{row.solver_time:.9f}",
                        "" if delta_time is None else f"{delta_time:.9f}",
                        "" if time_ratio is None else f"{time_ratio:.9f}",
                    ]
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compile RECORD variants (all features on + one feature off at a time), "
            "run on knap instances, save raw outputs and comparison CSVs."
        )
    )
    parser.add_argument("--source-cpp", type=Path, default=DEFAULT_CPP)
    parser.add_argument(
        "--instance-root",
        type=Path,
        action="append",
        default=None,
        help="Can be repeated. Defaults to data/knap_instances and data/jooken_instances when available.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--timeout", type=int, default=0, help="Per execution timeout in seconds. 0 disables timeout.")
    parser.add_argument("--repeats", type=int, default=20, help="Executions per (variant, instance).")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N instances (0 = all).")
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1), help="Parallel workers.")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel execution.")
    parser.add_argument("--keep-binaries", action="store_true", help="Keep compiled binaries after execution.")
    args = parser.parse_args()

    src_cpp = args.source_cpp.resolve()
    instance_roots = [p.resolve() for p in (args.instance_root or DEFAULT_INSTANCE_ROOTS)]
    output_dir = args.output_dir.resolve()
    bin_dir = output_dir / "bin"
    raw_root = output_dir / "raw_outputs"
    runs_csv = output_dir / "runs.csv"
    cmp_csv = output_dir / "comparison.csv"

    if not src_cpp.is_file():
        raise SystemExit(f"source cpp not found: {src_cpp}")
    missing_roots = [p for p in instance_roots if not p.is_dir()]
    if missing_roots:
        raise SystemExit(f"instance root not found: {', '.join(str(p) for p in missing_roots)}")

    variants = build_variants()
    instances = collect_instances(instance_roots)
    if args.limit > 0:
        instances = instances[: args.limit]
    if not instances:
        raise SystemExit(f"no instances found under: {', '.join(str(p) for p in instance_roots)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)

    jobs = 1 if args.no_parallel else max(1, args.jobs)
    print(f"Compiling {len(variants)} variants with jobs={jobs}...")
    variant_bins: dict[str, Path] = {v.name: (bin_dir / f"RECORD_{v.name}") for v in variants}
    if jobs == 1:
        for v in variants:
            compile_variant(src_cpp, variant_bins[v.name], v.disabled_macros)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            fut_map = {
                ex.submit(compile_variant, src_cpp, variant_bins[v.name], v.disabled_macros): v.name for v in variants
            }
            done = 0
            for fut in as_completed(fut_map):
                fut.result()
                done += 1
                print(f"[compile {done}/{len(variants)}] {fut_map[fut]}")

    tasks = [(v.name, instance_root, instance) for v in variants for instance_root, instance in instances]
    print(
        f"Running {len(tasks)} groups ({len(instances)} instances x {len(variants)} variants), "
        f"repeats={max(1, args.repeats)}, jobs={jobs}"
    )

    rows: list[RunRow] = []
    if jobs == 1:
        for idx, (variant_name, instance_root, instance) in enumerate(tasks, start=1):
            row = run_single(
                variant_bins[variant_name], instance, instance_root, args.timeout, raw_root, variant_name, args.repeats
            )
            rows.append(row)
            print(
                f"[{idx}/{len(tasks)}] {variant_name} {row.instance_rel} "
                f"status={row.status} val={row.value} time={row.solver_time}"
            )
    else:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            fut_map = {
                ex.submit(
                    run_single,
                    variant_bins[variant_name],
                    instance,
                    instance_root,
                    args.timeout,
                    raw_root,
                    variant_name,
                    args.repeats,
                ): (variant_name, instance_root, instance)
                for variant_name, instance_root, instance in tasks
            }
            done = 0
            for fut in as_completed(fut_map):
                row = fut.result()
                rows.append(row)
                done += 1
                print(
                    f"[{done}/{len(tasks)}] {row.variant} {row.instance_rel} "
                    f"status={row.status} val={row.value} time={row.solver_time}"
                )

    rows.sort(key=lambda r: (r.instance_rel, r.variant))
    write_runs_csv(runs_csv, rows)
    write_comparison_csv(cmp_csv, rows, baseline="all_on")

    print(f"Saved runs: {runs_csv}")
    print(f"Saved comparison: {cmp_csv}")
    print(f"Raw outputs under: {raw_root}")

    if not args.keep_binaries:
        for path in variant_bins.values():
            path.unlink(missing_ok=True)
        try:
            bin_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
