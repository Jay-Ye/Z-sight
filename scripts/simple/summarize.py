"""Success rates of a SIMPLE evaluation written by run_eval.sh.

    python scripts/simple/summarize.py <SIMPLE_ROOT>/results/<RESULT_TAG>

One row per task, one column per domain-randomization level (successes / trials summed over passes), and the
per-level average of the task success rates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def collect(root: Path) -> dict[str, dict[str, tuple[int, int]]]:
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for path in sorted(root.glob("*/dr-level-*/pass*/result.json")):
        cell = json.loads(path.read_text())
        level = str(cell["level"])
        success, trials = out.setdefault(cell["task"], {}).get(level, (0, 0))
        out[cell["task"]][level] = (success + cell["success"], trials + cell["trials"])
    return out


def main(root: Path) -> None:
    data = collect(root)
    levels = sorted({level for cells in data.values() for level in cells}, key=lambda v: (not v.isdigit(), v))
    print(f"{'task':52s} " + " ".join(f"{'L' + level:>9s}" for level in levels))
    rates: dict[str, list[float]] = {level: [] for level in levels}
    for task in sorted(data):
        cells = []
        for level in levels:
            success, trials = data[task].get(level, (0, 0))
            cells.append(f"{success}/{trials}" if trials else "-")
            if trials:
                rates[level].append(100 * success / trials)
        print(f"{task:52s} " + " ".join(f"{cell:>9s}" for cell in cells))
    means = [sum(rates[level]) / len(rates[level]) for level in levels if rates[level]]
    print(f"{'average success rate (%)':52s} " + " ".join(
        f"{sum(rates[level]) / len(rates[level]):9.1f}" if rates[level] else f"{'-':>9s}" for level in levels))
    if means:
        print(f"mean over levels: {sum(means) / len(means):.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
