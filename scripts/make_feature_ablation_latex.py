#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_RUNS = RESULTS_DIR / "feature_ablation_knap" / "runs.csv"
DEFAULT_OUT_DIR = RESULTS_DIR / "feature_ablation_knap"

KNAP_INST_RE = re.compile(r"^(?:[^/]+/)?knapPI_(\d+)_(\d+)_(\d+)(?:/|$)")
PROBLEM_INST_RE = re.compile(r"^(?:[^/]+/)?n_(\d+)_c_(\d+)_g_(\d+)_")

CLASS_NAMES = {
    0: "Jooken",
    1: "Uncorrelated",
    2: "Weakly correlated",
    3: "Strongly correlated",
    4: "Inverse strongly correlated",
    5: "Almost strongly correlated",
    6: "Subset sum",
    7: "Even-odd subset-sum",
    8: "Even-odd knapsack",
    9: "Uncorrelated with Similar Weights",
    10: "Class 10",
    11: "Uncorrelated span",
    12: "Weakly correlated span",
    13: "Strongly correlated span",
    14: "Multiple strongly correlated",
    15: "Profit ceiling",
    16: "Circle",
}


@dataclass
class Run:
    status: str
    value: Optional[int]
    states: Optional[int]
    solver_time: Optional[float]
    class_id: int
    n_items: int


@dataclass
class GroupMetrics:
    n: int = 0
    time_ratio_logs: float = 0.0
    time_ratio_cnt: int = 0
    time_delta_sum_ms: float = 0.0
    time_delta_cnt: int = 0


def parse_opt_int(s: str) -> Optional[int]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def parse_opt_float(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def latex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def class_label(class_id: int) -> str:
    return CLASS_NAMES.get(class_id, f"Class {class_id}")


def makecell_from_parts(parts: list[str]) -> str:
    escaped = [latex_escape(x) for x in parts if x]
    return r"\makecell{" + r"\\".join(escaped) + "}"


def latex_class_cell(class_id: int) -> str:
    name = class_label(class_id)
    words = name.split()
    if len(words) <= 2:
        return makecell_from_parts(words)
    if len(words) == 3:
        return makecell_from_parts(words)
    return makecell_from_parts([" ".join(words[:2]), " ".join(words[2:])])


def latex_header_variant(variant: str) -> str:
    custom_labels = {
        "off_heuristic_try_to_extend": ["heuristic", "greedy", "completion"],
        "off_item_aggregation": ["itemagg", "multred"],
    }
    if variant in custom_labels:
        return makecell_from_parts(custom_labels[variant])

    raw = variant.replace("off_", "")
    parts = raw.split("_")
    # keep 2-3 lines for readability in wide table
    if len(parts) <= 2:
        lines = parts
    elif len(parts) == 3:
        lines = [parts[0], "_".join(parts[1:])]
    else:
        lines = [parts[0], parts[1], "_".join(parts[2:])]
    return makecell_from_parts(lines)


def fmt_float(x: Optional[float], nd: int = 2) -> str:
    if x is None:
        return "--"
    if 0.95 <= x <= 1.05:
        return "1"
    return f"{x:.{nd}f}"


def is_one_ratio(x: Optional[float]) -> bool:
    if x is None:
        return False
    return 0.95 <= x <= 1.05


def load_runs(path: Path) -> dict[tuple[str, str], Run]:
    table: dict[tuple[str, str], Run] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            variant = row["variant"]
            instance = row["instance"]
            m_knap = KNAP_INST_RE.match(instance)
            m_prob = PROBLEM_INST_RE.match(instance)
            if m_knap:
                class_id = int(m_knap.group(1))
                n_items = int(m_knap.group(2))
            elif m_prob:
                # For jooken_instances, aggregate only by n (ignore g in grouping).
                class_id = 0
                n_items = int(m_prob.group(1))
            else:
                continue
            table[(variant, instance)] = Run(
                status=(row["status"] or "").strip(),
                value=parse_opt_int(row["value"]),
                states=parse_opt_int(row["states"]),
                solver_time=parse_opt_float(row["solver_time"]),
                class_id=class_id,
                n_items=n_items,
            )
    return table


def aggregate(
    runs: dict[tuple[str, str], Run],
    baseline_variant: str = "all_on",
) -> tuple[list[tuple[int, int, str, GroupMetrics]], list[str], int]:
    instances = sorted({inst for _, inst in runs.keys()})
    variants = sorted({v for v, _ in runs.keys() if v != baseline_variant})
    grouped: dict[tuple[int, int, str], GroupMetrics] = defaultdict(GroupMetrics)
    value_mismatch_count = 0

    for inst in instances:
        base = runs.get((baseline_variant, inst))
        if base is None:
            continue
        for var in variants:
            cur = runs.get((var, inst))
            if cur is None:
                continue
            g = grouped[(base.class_id, base.n_items, var)]
            g.n += 1

            if base.value is not None and cur.value is not None and base.value != cur.value:
                value_mismatch_count += 1
                print(
                    f"[ERROR] value mismatch instance={inst} variant={var} "
                    f"baseline={base.value} variant_value={cur.value}"
                )
            elif (base.value is None) != (cur.value is None):
                value_mismatch_count += 1
                print(
                    f"[ERROR] value missing mismatch instance={inst} variant={var} "
                    f"baseline={base.value} variant_value={cur.value}"
                )

            if base.solver_time is not None and cur.solver_time is not None:
                g.time_delta_sum_ms += (cur.solver_time - base.solver_time) * 1000.0
                g.time_delta_cnt += 1
                if base.solver_time > 0 and cur.solver_time > 0:
                    g.time_ratio_logs += math.log(cur.solver_time / base.solver_time)
                    g.time_ratio_cnt += 1

    keys = sorted(grouped.keys(), key=lambda x: (x[0], x[1], x[2]))
    rows = [(c, n, v, grouped[(c, n, v)]) for (c, n, v) in keys]
    return rows, variants, value_mismatch_count


def build_time_ratio_table(
    rows: list[tuple[int, int, str, GroupMetrics]],
    variant_cols: list[str],
    caption: str,
    label: str,
) -> str:
    group_keys = sorted({(c, n) for c, n, _, _ in rows})
    ratio_map: dict[tuple[int, int, str], Optional[float]] = {}
    for c, n, v, g in rows:
        ratio_map[(c, n, v)] = math.exp(g.time_ratio_logs / g.time_ratio_cnt) if g.time_ratio_cnt else None

    lines: list[str] = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\small")
    col_spec = "r r " + " ".join(["r"] * len(variant_cols))
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\hline")
    lines.append(r"\noalign{\vskip 1pt}")
    header_cols = " & ".join(latex_escape(v) for v in variant_cols)
    lines.append(rf"Class & N & {header_cols} \\")
    lines.append(r"\hline")
    lines.append(r"\noalign{\vskip 1pt}")
    for class_id, n_items in group_keys:
        vals = [fmt_float(ratio_map.get((class_id, n_items, v)), 2) for v in variant_cols]
        if vals and all(v == "1" for v in vals):
            continue
        lines.append(f"{class_id} & {n_items} & " + " & ".join(vals) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def compute_ratio_map(rows: list[tuple[int, int, str, GroupMetrics]]) -> dict[tuple[int, int, str], Optional[float]]:
    ratio_map: dict[tuple[int, int, str], Optional[float]] = {}
    for c, n, v, g in rows:
        ratio_map[(c, n, v)] = math.exp(g.time_ratio_logs / g.time_ratio_cnt) if g.time_ratio_cnt else None
    return ratio_map


def balanced_split_by_ones(
    variants: list[str], rows: list[tuple[int, int, str, GroupMetrics]]
) -> tuple[list[str], list[str], dict[str, int]]:
    ratio_map = compute_ratio_map(rows)
    groups = sorted({(c, n) for c, n, _, _ in rows})
    ones_count = {v: sum(1 for c, n in groups if is_one_ratio(ratio_map.get((c, n, v)))) for v in variants}

    if len(variants) != 8:
        half = len(variants) // 2
        return variants[:half], variants[half:], ones_count

    indices = list(range(len(variants)))
    best_combo: Optional[tuple[int, ...]] = None
    best_diff: Optional[int] = None
    for combo in itertools.combinations(indices, 4):
        sum_a = sum(ones_count[variants[i]] for i in combo)
        sum_b = sum(ones_count[variants[i]] for i in indices if i not in combo)
        diff = abs(sum_a - sum_b)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_combo = combo

    assert best_combo is not None
    set_a = set(best_combo)
    chunk1 = [variants[i] for i in indices if i in set_a]
    chunk2 = [variants[i] for i in indices if i not in set_a]
    return chunk1, chunk2, ones_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera tabela LaTeX de diferenca de tempo para ablation por feature.")
    parser.add_argument("--runs-csv", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--baseline", type=str, default="all_on")
    args = parser.parse_args()

    runs_csv = args.runs_csv.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(runs_csv)
    rows, variants, value_mismatch_count = aggregate(runs, baseline_variant=args.baseline)
    preferred_order = [
        "off_completion_features",
        "off_smart_expand",
        "off_divisibility_bound",
        "off_skip_nexts",
        "off_multiplicity_reduction",
        "off_item_aggregation",
        "off_fix_by_dominance",
        "off_itemagg_multred_fixdom",
        "off_heuristic_two_opt",
        "off_heuristic_subset",
        "off_heuristic_sample_lb",
        "off_heuristic_try_to_extend",
    ]
    variants = [v for v in preferred_order if v in variants] + [v for v in variants if v not in preferred_order]
    print(variants)
    # Single wide table with all available variants side by side.
    group_keys = sorted({(c, n) for c, n, _, _ in rows})
    ratio_map = compute_ratio_map(rows)

    lines: list[str] = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    col_spec = "r r " + " ".join(["r"] * len(variants))
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\hline")
    header_cols = " & ".join(latex_header_variant(v) for v in variants)
    lines.append(rf"Class & N & {header_cols} \\")
    lines.append(r"\hline")
    rows_by_class: dict[int, list[tuple[int, list[str]]]] = defaultdict(list)
    for class_id, n_items in group_keys:
        vals = [fmt_float(ratio_map.get((class_id, n_items, v)), 2) for v in variants]
        if vals and all(v == "1" for v in vals):
            continue
        rows_by_class[class_id].append((n_items, vals))

    for class_id in sorted(rows_by_class.keys(), key=lambda c: (c == 0, c)):
        class_rows = sorted(rows_by_class[class_id], key=lambda x: x[0])
        class_cell = latex_class_cell(class_id)
        for idx, (n_items, vals) in enumerate(class_rows):
            class_col = rf"\multirow{{{len(class_rows)}}}{{*}}{{{class_cell}}}" if idx == 0 else ""
            lines.append(f"{class_col} & {n_items} & " + " & ".join(vals) + r" \\")
        lines.append(r"\hline")
        lines.append(r"\noalign{\vskip 1.5pt}")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\caption{Time ratio (gmean) por grupo para todas as features (baseline = all\_on).}")
    lines.append(r"\label{tab:feature_ablation_time_ratio_all}")
    lines.append(r"\end{table}")

    out_all = out_dir / "feature_ablation_time_ratio_all.tex"
    out_all.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {out_all}")
    if value_mismatch_count == 0:
        print("[OK] no value mismatches detected.")
    else:
        print(f"[ERROR] found {value_mismatch_count} value mismatches.")


if __name__ == "__main__":
    main()
