"""Compute frame-level quantiles missing from the public FastWAM LIBERO stats.

Reads the pinned v3 snapshot without modifying it. These four output keys are
used by configs/train/libero.py; retain the input revision alongside download receipts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--stats-root", type=Path, default=Path("assets/stats"))
    args = parser.parse_args()
    expected = {"spatial": (434, 53229), "object": (457, 67309),
                "goal": (433, 52895), "10": (388, 104280)}
    for suite, (episodes, frames) in expected.items():
        root = args.data_root / f"libero_{suite}_no_noops_lerobot"
        info = json.loads((root / "meta/info.json").read_text())
        if (info["total_episodes"], info["total_frames"], info["fps"]) != (episodes, frames, 20):
            raise ValueError(f"{root}: unexpected snapshot metadata")
        tables = [pq.read_table(p, columns=["observation.state", "action"])
                  for p in sorted((root / "data").rglob("*.parquet"))]
        stats = {}
        for column, dim in (("observation.state", 8), ("action", 7)):
            values = np.concatenate([np.asarray(t[column].to_pylist(), dtype=np.float64) for t in tables])
            if values.shape != (frames, dim) or not np.isfinite(values).all():
                raise ValueError(f"{root}: invalid {column} shape or values")
            stats[column] = {k: v.tolist() for k, v in {
                "mean": values.mean(0), "std": values.std(0),
                "min": values.min(0), "max": values.max(0),
                "q01": np.quantile(values, 0.01, axis=0),
                "q99": np.quantile(values, 0.99, axis=0),
            }.items()}
            stats[column]["count"] = [frames]
        target = args.stats_root / f"libero_{suite}_fastwam_ee018b997c" / "stats.json"
        content = json.dumps(stats, indent=2) + "\n"
        if target.exists() and target.read_text() != content:
            raise FileExistsError(f"Refusing to replace different existing stats: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        print(json.dumps({"suite": suite, "episodes": episodes, "frames": frames,
                          "stats": str(target), "sha256": hashlib.sha256(content.encode()).hexdigest()}), flush=True)


if __name__ == "__main__":
    main()
