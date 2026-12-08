"""Success rates from the per-cell journals written by evaluate.py.

    python scripts/robotwin/tally.py <OUTPUT_DIR> [--episodes 20]

Prints one row per task and the average over tasks for demo_clean and demo_randomized. A cell counts only when it
holds exactly --episodes completed rollouts; incomplete cells are listed and excluded from the average.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITIONS = ("demo_clean", "demo_randomized")


def read_cell(directory: Path) -> tuple[int, int]:
    """(successes, completed rollouts) of one <task>_<condition> output directory."""
    journal = directory / "episodes.jsonl"
    if not journal.is_file():
        return 0, 0
    done: dict[int, bool] = {}
    for line in journal.read_text().splitlines()[1:]:  # row 0 is the protocol header
        row = json.loads(line)
        if row.get("status") == "completed":
            done[int(row["episode_index"])] = bool(row["success"])
    return sum(done.values()), len(done)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--tasks-file", type=Path, default=Path(__file__).with_name("tasks.txt"))
    args = parser.parse_args()
    tasks = args.tasks_file.read_text().split()
    totals = {c: [0, 0] for c in CONDITIONS}
    incomplete = []
    print(f"{'task':40s} {'clean':>9s} {'randomized':>11s}")
    for task in tasks:
        cells = []
        for condition in CONDITIONS:
            success, count = read_cell(args.output_dir / f"{task}_{condition}")
            if count == args.episodes:
                totals[condition][0] += success
                totals[condition][1] += count
                cells.append(f"{success}/{count}")
            else:
                incomplete.append(f"{task}_{condition} ({count}/{args.episodes})")
                cells.append(f"({count} done)")
        print(f"{task:40s} {cells[0]:>9s} {cells[1]:>11s}")
    for condition in CONDITIONS:
        success, count = totals[condition]
        rate = f"{100 * success / count:.2f}%" if count else "n/a"
        print(f"{condition}: {success}/{count} = {rate}")
    if incomplete:
        print(f"incomplete cells ({len(incomplete)}), excluded: " + ", ".join(incomplete))


if __name__ == "__main__":
    main()
