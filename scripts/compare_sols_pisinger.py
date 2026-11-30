import glob
import os
from pathlib import Path
from natsort import natsorted

HIDE_SUCCESS = True          # hide per-instance matches
OMIT_IF_ALL_MATCH = True     # hide everything if no differences
TOL = 1e-6
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR.parent / "results"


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


def compare_logs(combo_file, mycombo_file):
    combo_data = read_log(combo_file)
    mycombo_data = read_log(mycombo_file)

    differences = 0
    output_lines = []

    all_instances = sorted(set(combo_data.keys()) | set(mycombo_data.keys()))

    for inst in all_instances:

        if inst not in combo_data:
            output_lines.append(f"{inst}: missing in Combo")
            differences += 1
            continue

        if inst not in mycombo_data:
            output_lines.append(f"{inst}: missing in RECORD")
            differences += 1
            continue

        c_val, c_gap, c_status = combo_data[inst]
        m_val, m_gap, m_status = mycombo_data[inst]

        val_match = abs(c_val - m_val) <= TOL
        gap_match = abs(c_gap - m_gap) <= TOL
        status_match = c_status == m_status

        match = val_match and gap_match and status_match

        if not match:
            differences += 1
            output_lines.append(f"{inst}:")
            output_lines.append(
                f"  Combo  -> val={c_val}, gap={c_gap}, status={c_status}"
            )
            output_lines.append(
                f"  RECORD -> val={m_val}, gap={m_gap}, status={m_status}"
            )
        elif not HIDE_SUCCESS:
            output_lines.append(f"{inst}:")
            output_lines.append(
                f"  Combo  -> val={c_val}, gap={c_gap}, status={c_status}"
            )
            output_lines.append(
                f"  RECORD -> val={m_val}, gap={m_gap}, status={m_status}"
            )
            output_lines.append("  ✅ match")

    # Print logic
    if differences == 0:
        if not OMIT_IF_ALL_MATCH:
            print(f"\nComparing {combo_file} vs {mycombo_file}:")
            print("✅ All values, gaps, and statuses match.")
        return

    # Only print header if there are differences
    print(f"\nComparing {combo_file} vs {mycombo_file}:")
    for line in output_lines:
        print(line)

    print(f"\n❌ Found {differences} differing instances.")


def main():
    base_dir = RESULTS_DIR / "pisinger_results"
    combo_files = natsorted(glob.glob(os.fspath(base_dir / "Combo_*.log")))
    record_files = set(glob.glob(os.fspath(base_dir / "RECORD_*.log")))

    for combo_file in combo_files:
        combo_name = os.path.basename(combo_file)
        suffix = combo_name[len("Combo_"):]
        mycombo_file = os.path.join(os.path.dirname(combo_file), f"RECORD_{suffix}")

        if mycombo_file in record_files:
            compare_logs(combo_file, mycombo_file)


if __name__ == "__main__":
    main()
