"""Merge LeRobot v3 datasets that share one schema and one instruction into a single dataset.

File-level merge: every source parquet / mp4 becomes a new ``file-NNN`` of the output (no
re-encoding, no re-chunking); ``episode_index`` / ``index`` / ``task_index`` are offset so
the merged dataset is a valid v3 tree for the unified loader (``meta/info.json``,
``meta/episodes/*/*.parquet``, ``meta/tasks.parquet``, ``data/``, ``videos/``). Video
timestamps are unchanged because each source video file is kept whole. ``meta/stats.json``
is recomputed as exact global frame statistics of the merged ``states`` / ``action``
columns (the posttrain configs pin their own ``assets/stats`` key anyway).

Usage::

    python scripts/data/merge_lerobot_v3.py --out <merged/book> <data/book> <raw/book_straight>

Sources are appended in the given order; the first source defines the schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

MAX_FILE_INDEX = 1000  # v3 file indices live below the chunk size


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _stats(values: np.ndarray) -> dict:
    if not np.isfinite(values).all():
        raise ValueError("non-finite values in merged columns")
    return {
        "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
        "min": values.min(0).tolist(), "max": values.max(0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        "count": [int(len(values))],
    }


def _load(root: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    info = json.loads((root / "meta/info.json").read_text())
    episodes = pd.concat(
        [pd.read_parquet(p) for p in sorted(root.glob("meta/episodes/*/*.parquet"))], ignore_index=True
    ).sort_values("episode_index").reset_index(drop=True)
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    return info, episodes, tasks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True, help="output dataset root (must not exist)")
    p.add_argument("--manifest", type=Path, default=None, help="JSON receipt (default <out>/meta/merge_manifest.json)")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    base_info, _, base_tasks = _load(args.sources[0])
    video_keys = [k for k, f in base_info["features"].items() if f["dtype"] == "video"]
    instruction = base_tasks.index.tolist()
    if len(instruction) != 1:
        raise ValueError(f"expected exactly one instruction in {args.sources[0]}, got {instruction}")

    out = args.out
    (out / "meta/episodes/chunk-000").mkdir(parents=True)
    (out / "data/chunk-000").mkdir(parents=True)
    for vk in video_keys:
        (out / f"videos/{vk}/chunk-000").mkdir(parents=True)

    ep_offset = frame_offset = 0
    data_file = 0
    video_file = {vk: 0 for vk in video_keys}
    merged_episodes, receipt_sources = [], []
    state_cols, action_cols = [], []
    for src in args.sources:
        info, episodes, tasks = _load(src)
        if tasks.index.tolist() != instruction:
            raise ValueError(f"{src}: instruction {tasks.index.tolist()} != {instruction}")
        for key in ("fps", "features", "robot_type", "codebase_version"):
            if info[key] != base_info[key]:
                raise ValueError(f"{src}: info.json {key!r} differs from {args.sources[0]}")
        if any(c != 0 for c in episodes["data/chunk_index"]) or any(
            c != 0 for vk in video_keys for c in episodes[f"videos/{vk}/chunk_index"]
        ):
            raise ValueError(f"{src}: multi-chunk sources are not supported")
        if info.get("discarded_episode_indices"):
            raise ValueError(f"{src}: discarded_episode_indices present; handle explicitly")
        # Data files: one new file index per source parquet, frames re-indexed.
        data_map = {}
        for fi in sorted(episodes["data/file_index"].unique()):
            src_path = src / f"data/chunk-000/file-{int(fi):03d}.parquet"
            df = pd.read_parquet(src_path)
            df["episode_index"] = df["episode_index"] + ep_offset
            df["index"] = df["index"] + frame_offset
            df["task_index"] = 0
            dst = out / f"data/chunk-000/file-{data_file:03d}.parquet"
            df.to_parquet(dst, index=False)
            state_cols.append(np.stack(df["states"]).astype(np.float64))
            action_cols.append(np.stack(df["action"]).astype(np.float64))
            data_map[int(fi)] = data_file
            data_file += 1
        # Video files: copied whole; timestamps inside stay valid.
        video_map = {}
        for vk in video_keys:
            video_map[vk] = {}
            for fi in sorted(episodes[f"videos/{vk}/file_index"].unique()):
                src_path = src / f"videos/{vk}/chunk-000/file-{int(fi):03d}.mp4"
                dst = out / f"videos/{vk}/chunk-000/file-{video_file[vk]:03d}.mp4"
                shutil.copyfile(src_path, dst)
                video_map[vk][int(fi)] = video_file[vk]
                video_file[vk] += 1
        ep = episodes.copy()
        ep["episode_index"] = ep["episode_index"] + ep_offset
        ep["data/file_index"] = ep["data/file_index"].map(data_map)
        ep["dataset_from_index"] = ep["dataset_from_index"] + frame_offset
        ep["dataset_to_index"] = ep["dataset_to_index"] + frame_offset
        for vk in video_keys:
            ep[f"videos/{vk}/file_index"] = ep[f"videos/{vk}/file_index"].map(video_map[vk])
        ep["meta/episodes/chunk_index"] = 0
        ep["meta/episodes/file_index"] = 0
        merged_episodes.append(ep)
        receipt_sources.append({
            "root": str(src), "episodes": int(info["total_episodes"]), "frames": int(info["total_frames"]),
            "episode_offset": ep_offset, "frame_offset": frame_offset,
            "data_files": {str(k): v for k, v in data_map.items()},
            "video_files": {vk: {str(k): v for k, v in m.items()} for vk, m in video_map.items()},
            "parquet_sha256": {str(p.relative_to(src)): sha256(p) for p in sorted(src.glob("data/*/*.parquet"))},
        })
        ep_offset += int(info["total_episodes"])
        frame_offset += int(info["total_frames"])
    if data_file >= MAX_FILE_INDEX or any(v >= MAX_FILE_INDEX for v in video_file.values()):
        raise ValueError("too many files for one chunk")

    episodes = pd.concat(merged_episodes, ignore_index=True)
    assert episodes["episode_index"].tolist() == list(range(ep_offset))
    episodes.to_parquet(out / "meta/episodes/chunk-000/file-000.parquet", index=False)
    base_tasks.to_parquet(out / "meta/tasks.parquet")
    for extra in ("modality.json",):
        if (args.sources[0] / "meta" / extra).exists():
            shutil.copyfile(args.sources[0] / "meta" / extra, out / "meta" / extra)

    states, actions = np.concatenate(state_cols), np.concatenate(action_cols)
    assert len(states) == frame_offset
    stats = json.loads((args.sources[0] / "meta/stats.json").read_text())
    stats["states"], stats["action"] = _stats(states), _stats(actions)
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    info = dict(base_info)
    info.update({
        "total_episodes": ep_offset, "total_frames": frame_offset, "total_tasks": 1,
        "splits": {"train": f"0:{ep_offset}"},
    })
    (out / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n")

    manifest = {"output": str(out), "instruction": instruction[0], "episodes": ep_offset, "frames": frame_offset,
                "sources": receipt_sources}
    (args.manifest or out / "meta/merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("output", "episodes", "frames")}))


if __name__ == "__main__":
    main()
