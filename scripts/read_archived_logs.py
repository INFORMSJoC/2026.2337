# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Renan F. Franco da Silva, Thiago A. de Queiroz,
# Rafael C. S. Schouery

"""Read benchmark logs without compiling or executing solvers."""

from pathlib import Path


def read_archived_logs(solvers, input_dirs, log_dir, include_status=False):
    rows = []
    for input_dir in input_dirs:
        input_dir = Path(input_dir)
        # Use the instance name to align solvers even if their log order differs.
        instance_ids = {}
        for solver in solvers:
            log = Path(log_dir) / f"{Path(solver).name}_{input_dir.name}.log"
            if not log.exists() and input_dir.name == "jooken_instances":
                # The archived experiment predates the directory's current name.
                log = Path(log_dir) / f"{Path(solver).name}_problemInstances.log"
            with log.open() as stream:
                seen = set()
                for line_number, line in enumerate(stream, 1):
                    fields = line.split()
                    if not fields:
                        continue
                    if len(fields) < 5:
                        raise ValueError(f"{log}:{line_number}: incomplete log row")
                    name = fields[0]
                    if name in seen:
                        raise ValueError(f"{log}:{line_number}: duplicate instance {name}")
                    seen.add(name)
                    instance_id = instance_ids.setdefault(name, len(instance_ids))
                    instance = name if input_dir.name == "jooken_instances" else str(input_dir)
                    row = [solver, instance, instance_id,
                           float(fields[3]), int(fields[2]), int(fields[1])]
                    if include_status:
                        row.append(fields[4].upper())
                    rows.append(row)
    return rows
