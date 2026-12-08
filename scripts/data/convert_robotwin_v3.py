"""Audit pinned FastWAM RoboTwin v2.1 and write a v3 training view.

The source is read-only. Video files are hardlinked into v3 paths with one
episode per video: no reencoding, concatenation, or extra media storage. Data
parquets are grouped for loader efficiency, retaining all values except an
explicit repair of the global ``index`` column if necessary. Every episode's
state/action, indexing, timestamps, task IDs, and every video header are checked.
Exact frame-level quantiles (NumPy linear interpolation) are written both to
the v3 metadata and the repository stats store. The final receipt is only
created after all checks and writes succeed; existing outputs are refused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REVISION = "aac262c35d02cc71b2f6ef670bd65fd9f2bb2547"
STATS_KEY = "robotwin_fastwam_aac262c35d"
EXPECTED_EPISODES = 27500
EXPECTED_FRAMES = 6075103
VIDEO_KEYS = [f"observation.images.{c}" for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, value, *, allow_identical=False):
    content = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if allow_identical and path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Refusing to replace different existing content: {path}")
        return hashlib.sha256(content.encode()).hexdigest()
    with path.open("x") as f:
        f.write(content)
    return hashlib.sha256(content.encode()).hexdigest()


def column_array(table, key):
    col = table[key].combine_chunks()
    return np.asarray(col.values).reshape(len(table), -1)


def check_video(job):
    import av

    path, length, shape, fps = job
    with av.open(str(path)) as video:
        if len(video.streams.video) != 1:
            raise ValueError(f"{path}: expected one video stream")
        stream = video.streams.video[0]
        if float(stream.average_rate) != fps or (stream.height, stream.width, 3) != tuple(shape):
            raise ValueError(f"{path}: bad video fps/resolution: {stream.average_rate}, {stream.height}x{stream.width}")
        if stream.frames != length:
            raise ValueError(f"{path}: video has {stream.frames} frames, expected {length}")
        return stream.codec_context.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--v3-root", type=Path, required=True)
    parser.add_argument("--extraction-receipt", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--stats-root", type=Path, default=Path("assets/stats"))
    parser.add_argument("--episodes-per-data-file", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pa.set_cpu_count(args.workers)
    pa.set_io_thread_count(args.workers)
    started = time.time()
    extraction = json.loads(args.extraction_receipt.read_text())
    if not extraction.get("complete") or extraction["source"]["revision"] != REVISION:
        raise ValueError("A complete pinned extraction receipt is required")
    source, output = args.v2_root.resolve(), args.v3_root.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Input/output must be separate directory trees")
    info = json.loads((source / "meta/info.json").read_text())
    if (info["total_episodes"], info["total_frames"], info["fps"]) != (EXPECTED_EPISODES, EXPECTED_FRAMES, 50):
        raise ValueError("Unexpected pinned snapshot counts/fps")
    if not info["codebase_version"].startswith("v2"):
        raise ValueError("Expected v2 source")
    for key in ("observation.state", "action"):
        if info["features"][key]["shape"] != [14]:
            raise ValueError(f"Unexpected {key} dimension")
    if sorted(k for k, f in info["features"].items() if f["dtype"] == "video") != sorted(VIDEO_KEYS):
        raise ValueError("Unexpected cameras")
    episodes = sorted(json_lines(source / "meta/episodes.jsonl"), key=lambda e: e["episode_index"])
    if [e["episode_index"] for e in episodes] != list(range(EXPECTED_EPISODES)) or sum(e["length"] for e in episodes) != EXPECTED_FRAMES:
        raise ValueError("Episode manifest does not match totals")
    tasks = json_lines(source / "meta/tasks.jsonl")
    task_map = {t["task_index"]: t["task"] for t in tasks}
    if len(task_map) != len(tasks) or len(tasks) != info["total_tasks"]:
        raise ValueError("Task manifest does not match totals")
    stats_target = args.stats_root / STATS_KEY / "stats.json"
    output.mkdir(parents=True, exist_ok=False)
    arrays = {key: np.empty((EXPECTED_FRAMES, 14), dtype=np.float32) for key in ("observation.state", "action")}
    rows, all_tasks, codecs = [], Counter(), Counter()
    changed_indices = video_bytes = offset = data_files = 0
    canonical_hash = hashlib.sha256()
    video_jobs = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group_start in range(0, len(episodes), args.episodes_per_data_file):
            group = episodes[group_start:group_start + args.episodes_per_data_file]
            source_paths = [source / info["data_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"], episode_index=e["episode_index"]) for e in group]
            tables = list(pool.map(pq.read_table, source_paths))
            normalized = []
            for episode, table in zip(group, tables, strict=True):
                ep, length = episode["episode_index"], episode["length"]
                if len(table) != length or not np.all(np.asarray(table["episode_index"]) == ep):
                    raise ValueError(f"Episode {ep}: bad row count or episode_index")
                if not np.array_equal(np.asarray(table["frame_index"]), np.arange(length)):
                    raise ValueError(f"Episode {ep}: bad frame_index")
                if not np.allclose(np.asarray(table["timestamp"]), np.arange(length) / info["fps"], rtol=0, atol=1e-5):
                    raise ValueError(f"Episode {ep}: timestamps do not match nominal fps")
                ids = np.asarray(table["task_index"])
                if not set(ids.tolist()) <= task_map.keys():
                    raise ValueError(f"Episode {ep}: unknown task index")
                all_tasks.update(ids.tolist())
                for key, destination in arrays.items():
                    values = column_array(table, key)
                    if values.shape != (length, 14) or not np.isfinite(values).all():
                        raise ValueError(f"Episode {ep}: invalid {key}")
                    destination[offset:offset + length] = values
                    canonical_hash.update(np.asarray(values, dtype="<f4").tobytes())
                expected_index = np.arange(offset, offset + length, dtype=np.int64)
                if not np.array_equal(np.asarray(table["index"]), expected_index):
                    column = table.schema.get_field_index("index")
                    table = table.set_column(column, table.schema.field(column), pa.array(expected_index))
                    changed_indices += 1
                normalized.append(table)
                row = {"episode_index": ep, "length": length,
                       "tasks": [task_map[int(i)] for i in sorted(set(ids.tolist()))],
                       "data/chunk_index": data_files // 1000, "data/file_index": data_files % 1000,
                       "dataset_from_index": offset, "dataset_to_index": offset + length,
                       "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
                for key in VIDEO_KEYS:
                    original = source / info["video_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep, video_key=key)
                    target = output / VIDEO_PATH.format(video_key=key, chunk_index=ep // 1000, file_index=ep % 1000)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(original, target)
                    video_bytes += original.stat().st_size
                    for name, value in (("chunk_index", ep // 1000), ("file_index", ep % 1000), ("from_timestamp", 0.0), ("to_timestamp", length / info["fps"])):
                        row[f"videos/{key}/{name}"] = value
                    video_jobs.append((target, length, info["features"][key]["shape"], info["fps"]))
                rows.append(row)
                offset += length
            dest = output / DATA_PATH.format(chunk_index=data_files // 1000, file_index=data_files % 1000)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.concat_tables(normalized), dest, compression="zstd")
            data_files += 1
            if len(rows) % 500 == 0:
                print(json.dumps({"phase": "tabular", "episodes": len(rows), "frames": offset, "seconds": round(time.time() - started, 1)}), flush=True)
        if offset != EXPECTED_FRAMES:
            raise ValueError("Actual frame count mismatch")
        for i, codec in enumerate(pool.map(check_video, video_jobs), start=1):
            codecs[codec] += 1
            if i % 5000 == 0:
                print(json.dumps({"phase": "video_headers", "videos": i, "seconds": round(time.time() - started, 1)}), flush=True)
    stats = {}
    for key, values in arrays.items():
        # Float64 for reproducible population mean/std; true all-frame quantiles.
        x = values.astype(np.float64)
        low, high = np.quantile(x, [0.01, 0.99], axis=0, method="linear")
        stats[key] = {name: val.tolist() for name, val in {
            "min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0),
            "q01": low, "q99": high}.items()}
        stats[key]["count"] = [EXPECTED_FRAMES]
        del x
    meta = output / "meta"
    meta.mkdir(exist_ok=True)
    ep_path = meta / "episodes/chunk-000/file-000.parquet"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), ep_path, compression="zstd")
    pd.DataFrame({"task_index": [t["task_index"] for t in tasks]}, index=[t["task"] for t in tasks]).to_parquet(meta / "tasks.parquet")
    new_info = dict(info, codebase_version="v3.0", chunks_size=1000, data_path=DATA_PATH, video_path=VIDEO_PATH,
                    data_files_size_in_mb=100, video_files_size_in_mb=200)
    for key in ("total_chunks", "total_videos"):
        new_info.pop(key, None)
    write_json(meta / "info.json", new_info)
    write_json(meta / "stats.json", stats)
    stats_sha = write_json(stats_target, stats, allow_identical=True)
    pq.write_table(pa.Table.from_pydict({"task_index": list(all_tasks), "frames": list(all_tasks.values())}), meta / "task_frame_counts.parquet")
    receipt = {"complete": True, "source_revision": REVISION, "source": str(source), "output": str(output),
               "episodes": len(rows), "frames": offset, "fps": info["fps"], "tasks": len(tasks),
               "features": info["features"], "observed_instruction_ids": len(all_tasks),
               "task_frame_counts": "meta/task_frame_counts.parquet",
               "data_files": data_files, "repaired_global_index_episodes": changed_indices,
               "video_files": len(video_jobs), "video_bytes_hardlinked": video_bytes, "video_codecs": dict(codecs),
               "all_video_headers_validated": True, "state_action_canonical_sha256": canonical_hash.hexdigest(),
               "stats_key": STATS_KEY, "stats_sha256": stats_sha, "stats_method": "all frames, float64 population mean/std, NumPy linear q01/q99",
               "video_method": "one episode per file, hardlink, zero timestamp offset, no reencode",
               "source_info_sha256": hashlib.sha256((source / "meta/info.json").read_bytes()).hexdigest(),
               "elapsed_seconds": time.time() - started}
    write_json(args.receipt, receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
