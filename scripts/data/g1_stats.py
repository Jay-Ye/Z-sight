"""Exact per-task frame statistics for the self-collected G1 LeRobot v3 tasks.

Global frame quantiles over every
episode of one task, no per-episode averaging, no cross-task mixing: the output is
``assets/stats/g1_self_collected_<task>_<tag>/stats.json`` with ``states`` / ``action``
(plus the ``state.state`` / ``action.action`` aliases the loader reads) and a
``_provenance`` block naming the parquet files by sha256.

Usage::

    python scripts/data/g1_stats.py --data-root <root> --tag 20261006 \
        --source "hf://datasets/Jay-Ye/Z-Sight-data@<rev>" \
        --manifest <receipt.json> book chair fruit trash
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATE_DIM, ACTION_DIM = 43, 78


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def statistics(values: np.ndarray) -> dict:
    if not np.isfinite(values).all():
        raise ValueError("non-finite state/action in source dataset")
    return {
        "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
        "min": values.min(0).tolist(), "max": values.max(0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        "count": [int(len(values))],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", nargs="+")
    p.add_argument("--data-root", type=Path, required=True, help="directory holding one v3 dataset per task")
    p.add_argument("--tag", required=True, help="date tag of the stats key, e.g. 20261006")
    p.add_argument("--source", default="", help="free-text provenance of the data snapshot")
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    manifest = {}
    for task in args.tasks:
        root = args.data_root / task
        files = sorted(root.glob("data/*/*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        states = np.stack(df["states"]).astype(np.float64)
        actions = np.stack(df["action"]).astype(np.float64)
        if states.shape[1] != STATE_DIM or actions.shape[1] != ACTION_DIM:
            raise ValueError(f"{task}: state {states.shape} / action {actions.shape}")
        state, action = statistics(states), statistics(actions)
        provenance = {
            "method": "exact_global_frame_quantiles", "all_episodes": True, "task": task,
            "source": args.source,
            "parquet_sha256": {str(f.relative_to(root)): sha256(f) for f in files},
        }
        payload = {"states": state, "action": action, "state.state": state, "action.action": action,
                   "_provenance": provenance}
        key = f"g1_self_collected_{task}_{args.tag}"
        out = ROOT / "assets/stats" / key / "stats.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        lengths = df.groupby("episode_index").size()
        info = json.loads((root / "meta/info.json").read_text())
        if info["total_frames"] != len(df) or info["total_episodes"] != len(lengths):
            raise ValueError(f"{task}: info.json totals disagree with the parquet frames")
        manifest[task] = {
            "stats_key": key, "frames": int(len(df)), "episodes": int(len(lengths)),
            "instructions": pd.read_parquet(root / "meta/tasks.parquet").index.tolist(),
            "windows_h30": int(np.maximum(lengths - 29, 0).sum()),
            "stats_sha256": sha256(out), **provenance,
        }
        print(json.dumps({k: manifest[task][k] for k in ("stats_key", "frames", "episodes", "windows_h30")}), flush=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
