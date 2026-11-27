# Experimental results

The `.log` files in these directories contain the recorded experimental
measurements associated with the RECORD paper:

| Directory | Experiment | Analysis script |
| --- | --- | --- |
| `pisinger_results/` | Pisinger-style KP benchmark | `scripts/run_solver_pisinger.py` |
| `bounded_results/` | Bounded KP benchmark | `scripts/run_solver_b.py` |
| `jooken_instances_results/` | Jooken hard KP benchmark | `scripts/run_solver.py --instance-set problem` |

Per-solver filenames identify the solver and, for the Pisinger and bounded
benchmarks, the instance family. Rows begin with:

```text
instance objective_value absolute_gap runtime_seconds status
```

Depending on the runner and benchmark, extra fields may follow. `OPT` indicates
an optimal solution, `TLE` a timeout, and `MLE` a memory limit. A timeout can
occur even when the incumbent objective is optimal if the solver has not
completed its proof or solution recovery.

## Recreate tables and figures

To keep the archived directories unchanged, first copy their logs to a working
directory, then analyze those copies:

```bash
mkdir -p results/new_runs
cp -r results/pisinger_results results/new_runs/pisinger-analysis
cp -r results/bounded_results results/new_runs/bounded-analysis
cp -r results/jooken_instances_results results/new_runs/jooken-analysis

MPLBACKEND=Agg python3 scripts/run_solver_pisinger.py --no-run-solvers \
  --instance-set pisinger --log-dir results/new_runs/pisinger-analysis \
  > results/new_runs/pisinger-analysis/tables.tex
MPLBACKEND=Agg python3 scripts/run_solver_b.py --no-run-solvers \
  --log-dir results/new_runs/bounded-analysis \
  > results/new_runs/bounded-analysis/tables.tex
MPLBACKEND=Agg python3 scripts/run_solver.py --no-run-solvers \
  --instance-set problem --log-dir results/new_runs/jooken-analysis \
  > results/new_runs/jooken-analysis/tables.tex
```

The redirected files contain the scripts' printed output, including LaTeX table
environments; extract those environments when incorporating them into a paper.
The Pisinger script also saves figures in the selected log directory.

## Rerun and compare

The root README documents full benchmark commands with separate output paths.
These commands execute RECORD and write its logs under `results/new_runs/`.
COMBO and BOUKNAP measurements are retained as archived data for comparison;
their source code and executables are not included.
The comparison scripts `compare_sols_pisinger.py` and `compare_sols_bp.py`
compare the archived solvers' objective values, gaps, and statuses. They are
consistency aids; differing timeout outcomes do not alone imply an incorrect
solver.

The archive contains raw logs, rather than every final typeset paper artifact.
Feature-ablation logs, CSVs, and LaTeX tables can be generated using the ablation
workflow in the root README. Full benchmark timing has not been rerun as part
of preparing this archive.
