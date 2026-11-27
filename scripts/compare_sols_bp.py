import glob
import os
from pathlib import Path
from natsort import natsorted

HIDE_SUCCESS = True
OMIT_IF_ALL_MATCH = True
TOL = 1e-6
BASE_DIR = Path(__file__).resolve().parent.parent / "results" / "bounded_results"


def read_log(filename):
    """
    Returns:
        instance -> (value, abs_gap, status)
    """
    data = {}

    with open(filename, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                instance = parts[0]
                value = float(parts[1])
                abs_gap = float(parts[2])
                status = parts[4]
                data[instance] = (value, abs_gap, status)

    return data


def compare_logs(file_dict):
    """
    file_dict: {solver_name: filename}
    """
    solver_data = {name: read_log(fname) for name, fname in file_dict.items()}
    solver_names = list(solver_data.keys())

    differences = 0
    output_lines = []

    def equivalent_under_tle_rule(results):
        statuses = [status for _, _, status in results.values()]
        has_tle = any(status == "TLE" for status in statuses)
        has_opt = any(status == "OPT" for status in statuses)
        only_opt_or_tle = all(status in {"OPT", "TLE"} for status in statuses)

        if not (has_tle and has_opt and only_opt_or_tle):
            return False

        opt_values = [value for value, _, status in results.values() if status == "OPT"]
        ref_opt = opt_values[0]
        if any(abs(value - ref_opt) > TOL for value in opt_values[1:]):
            return False

        for value, gap, status in results.values():
            if status != "TLE":
                continue
            if ref_opt < value - TOL:
                return False
            if ref_opt > value + gap + TOL:
                return False

        return True

    # Union of all instances across solvers
    all_instances = sorted(
        set().union(*(solver_data[name].keys() for name in solver_names))
    )

    for inst in all_instances:

        missing = [name for name in solver_names if inst not in solver_data[name]]
        if missing:
            differences += 1
            output_lines.append(f"{inst}: missing in {', '.join(missing)}")
            continue

        # Reference solver = first one (Bouknap usually)
        ref_name = solver_names[0]
        ref_val, ref_gap, ref_status = solver_data[ref_name][inst]
        inst_results = {name: solver_data[name][inst] for name in solver_names}

        match = True

        for name in solver_names[1:]:
            val, gap, status = solver_data[name][inst]

            val_match = abs(ref_val - val) <= TOL
            gap_match = abs(ref_gap - gap) <= TOL
            status_match = ref_status == status

            if not (val_match and gap_match and status_match):
                match = False
                break

        if not match and equivalent_under_tle_rule(inst_results):
            match = True

        if not match:
            differences += 1
            output_lines.append(f"{inst}:")
            for name in solver_names:
                val, gap, status = solver_data[name][inst]
                output_lines.append(
                    f"  {name:<8} -> val={val}, gap={gap}, status={status}"
                )
        elif not HIDE_SUCCESS:
            output_lines.append(f"{inst}:")
            for name in solver_names:
                val, gap, status = solver_data[name][inst]
                output_lines.append(
                    f"  {name:<8} -> val={val}, gap={gap}, status={status}"
                )
            output_lines.append("  ✅ match")

    if differences == 0:
        if not OMIT_IF_ALL_MATCH:
            print("\nAll values, gaps, and statuses match across solvers.")
        return

    print("\nComparison:")
    for line in output_lines:
        print(line)

    print(f"\n❌ Found {differences} differing instances.")


def main():
    bouknap_files = natsorted(glob.glob(os.fspath(BASE_DIR / "Bouknap_*.log")))
    record_files = set(glob.glob(os.fspath(BASE_DIR / "RECORD_*.log")))
    combo_files = set(glob.glob(os.fspath(BASE_DIR / "Combo_*.log")))

    for bouknap_file in bouknap_files:
        suffix = os.path.basename(bouknap_file)[len("Bouknap_"):]
        record_file = os.fspath(BASE_DIR / f"RECORD_{suffix}")
        combo_file = os.fspath(BASE_DIR / f"Combo_{suffix}")

        files = {"Bouknap": bouknap_file}

        if record_file in record_files:
            files["RECORD"] = record_file

        if combo_file in combo_files:
            files["Combo"] = combo_file

        if len(files) >= 2:
            print(f"\nComparing suffix: {suffix}")
            compare_logs(files)


if __name__ == "__main__":
    main()
