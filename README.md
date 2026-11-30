[![INFORMS Journal on Computing](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# RECORD

This archive is distributed in association with the [INFORMS Journal on
Computing](https://pubsonline.informs.org/journal/ijoc) under the
[MIT License](LICENSE).

The software and data in this repository are a snapshot of the software and data
that were used in the research reported on in the paper
[Enhancing Core-Based Dynamic Programming for Knapsack and Bounded Knapsack Problems: Reduction, Bounding, and Heuristic Techniques](https://doi.org/10.1287/ijoc.2026.2337)
by Renan F. Franco da Silva, Thiago A. de Queiroz, and Rafael C. S. Schouery.

## Cite

To cite the contents of this repository, please cite both the paper and this repo,
using their respective DOIs.

https://doi.org/10.1287/ijoc.2026.2337

https://doi.org/10.1287/ijoc.2026.2337.cd

Below is the BibTeX for citing this snapshot of the repository.

```bibtex
@misc{FrancoDaSilva2026cd,
  author    = {{Franco da Silva}, Renan F. and Queiroz, Thiago A. de and Schouery, Rafael C. S.},
  publisher = {INFORMS Journal on Computing},
  title     = {Enhancing Core-Based Dynamic Programming for Knapsack and Bounded Knapsack Problems: Reduction, Bounding, and Heuristic Techniques},
  year      = {2026},
  doi       = {10.1287/ijoc.2026.2337.cd},
  url       = {https://github.com/INFORMSJoC/2026.2337},
  note      = {Available for download at https://github.com/INFORMSJoC/2026.2337}
}
```

## Description

RECORD (**RE**fined **COR**e-based **D**ynamic programming) is an exact solver for
the 0-1 knapsack problem (KP) and bounded knapsack problem (BKP). It combines
core- and state-based dynamic programming with surrogate relaxation,
multiplicity reduction, item aggregation, fixing by dominance, divisibility
bounds, and primal heuristics.

The implementation is in [`source/RECORD.cpp`](source/RECORD.cpp). The repository
also contains the benchmark instances, scripts for the computational experiments,
and computational results associated with the paper.

## Repository contents

| Directory | Contents |
| --- | --- |
| [`source/`](source) | RECORD implementation |
| [`data/`](data) | Benchmark and example instances |
| [`scripts/`](scripts) | Computational experiments, ablation study, and analysis of results |
| [`results/`](results) | Computational results recorded for each instance |

## Experimental environment

Our computational experiments were conducted on Linux (Ubuntu 22.04.1 LTS),
using GCC 11.4.0. The paper describes the hardware and experimental settings.

## Compilation

The build uses G++ with C++23 support and GNU 128-bit integers. The commands
below were tested with G++ 13.3.0. From the repository root, run:

```bash
make
```

This produces `source/RECORD`. The default build uses `-O3 -march=native`, so
compile on the machine where the executable will run. Override `CXX` or
`CXXFLAGS` on the Make command line as needed. To remove the executable, run
`make clean`.

Alternatively, compile directly:

```bash
g++ -std=c++23 -O3 -march=native -fopenmp-simd -DNDEBUG -flto -ffast-math source/RECORD.cpp -o source/RECORD
```

## Instance format and solver output

The solver reads an instance from standard input in the following format:

```text
n
id profit weight [multiplicity]
...
capacity
```

An instance consists of `n` item types and a knapsack capacity. Each item line
specifies an identifier, profit, weight, and optional upper bound on the number
of copies available (`multiplicity`). Item identifiers range from `0` to `n-1`,
in input order. For KP instances, multiplicity defaults to 1. For BKP instances,
the fourth column specifies the multiplicity of each item type.

Run the solver on an input file with:

```bash
./source/RECORD < instance.txt
```

The example KP instance has optimal objective value 11:

```bash
./source/RECORD < data/examples/kp.txt
```

The example BKP instance has optimal objective value 14:

```bash
./source/RECORD < data/examples/bkp.txt
```

The solver reports the termination status, objective value of the best solution
found, absolute optimality gap, and running time in seconds:

```text
OPT <objective_value> <absolute_optimality_gap> <running_time_seconds>
```

`OPT` indicates that an optimal solution was obtained. `TLE` and `MLE` indicate
termination at the time or memory limit, respectively. The solver's internal
time limit is set to 1,200 seconds per instance.

## Computational experiments

The pinned dependencies require Python 3.11 or later; the analysis scripts were
validated with Python 3.12.3. Install the dependencies for the computational
experiments and analysis of results:

```bash
python3 -m pip install -r requirements.txt
```

### Solving the benchmark instances

Run these commands from the repository root:

```bash
python3 scripts/run_solver_pisinger.py --instance-set pisinger
python3 scripts/run_solver.py --instance-set problem
python3 scripts/run_solver_b.py
```

The scripts compile RECORD and solve the instances in the selected benchmark
set. They record the objective value, absolute optimality gap, running time,
and termination status for each instance.

For instances with short running times, repeated runs reduce variability in the
time measurements. With `run_solver.py --instance-set pisinger`, an instance is
run 20 times if the first run takes less than 0.1 seconds, and the median running
time is reported. The BKP script, `run_solver_b.py`, uses the same threshold and
number of runs but reports the arithmetic mean. In its current configuration,
`run_solver_pisinger.py` performs one run per instance. The Jooken benchmark also
uses one run per instance.

Per-instance results and `RECORD_summary.csv` are written under
`results/new_runs/`. For each instance family, the summary reports the number of
instances, the number with a reported absolute optimality gap of zero, and the
geometric mean running time.

Use `--instance-root` to specify the instance set, `--log-dir` to specify the
results directory, and `--no-compile-solvers` to use an existing RECORD
executable. When available, `taskset` binds each solver process to one CPU.

### Reproducing the tables and figures

The recorded computational results include the objective values, optimality
gaps, running times, and termination statuses obtained with RECORD, COMBO, and
BOUKNAP. The following commands generate the comparison tables and figures from
those results without executing the solvers:

```bash
MPLBACKEND=Agg python3 scripts/run_solver_pisinger.py --no-run-solvers
MPLBACKEND=Agg python3 scripts/run_solver.py --instance-set problem --no-run-solvers
MPLBACKEND=Agg python3 scripts/run_solver_b.py --no-run-solvers
```

These commands produce tables in LaTeX format. The Pisinger analysis also saves
figures in the specified results directory. See
[`results/README.md`](results/README.md) for instructions on analyzing copies of
the recorded results.

### Ablation study

```bash
python3 scripts/benchmark_feature_flags_knap.py \
  --instance-root data/knap_instances \
  --instance-root data/jooken_instances \
  --output-dir results/feature_ablation_knap
python3 scripts/make_feature_ablation_latex.py \
  --runs-csv results/feature_ablation_knap/runs.csv \
  --output-dir results/feature_ablation_knap
```

The ablation script compiles RECORD variants with selected algorithmic components
disabled and records their objective values and running times. Use `--limit`,
`--repeats`, `--jobs`, and `--timeout` to specify the number of instances,
repetitions, parallel processes, and time limit, respectively.

The scripts `scripts/compare_sols_pisinger.py` and `scripts/compare_sols_bp.py`
check consistency of the recorded objective values, optimality gaps, and
termination statuses.

Benchmark descriptions and references are given in
[`data/README.md`](data/README.md).

## Support

Contact the authors listed in [`AUTHORS`](AUTHORS).
