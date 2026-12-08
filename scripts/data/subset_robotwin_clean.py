"""Extract the clean-only subset (2,500 demonstrations, 480x640) of the converted RoboTwin v3 archive.

The archive written by convert_robotwin_v3.py is 50 contiguous 550-episode task blocks, and the first 50 episodes of
each block are that task's official ``aloha-agilex_clean_50`` demonstrations (same episode lengths and frame total).
Because the archive packs 50 episodes per parquet, block k's clean episodes are exactly source data file 11*k, so this
copies whole parquet files and the matching per-episode mp4s, remapping episode/frame indices. Needs only python3 and
pyarrow: no decoding or re-encoding.
"""
from __future__ import annotations

import argparse, json, shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

BLOCK = 550          # episodes per task in the mixed archive
CLEAN = 50           # clean episodes per task (the head of each block)
PER_PARQUET = 50     # episodes per data file
FILES_PER_CHUNK = 1000
VIDEO_KEYS = ["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, default=50)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    info = json.loads((src / "meta/info.json").read_text())
    assert info["total_episodes"] == BLOCK * args.tasks, info["total_episodes"]

    ep_src = pq.read_table(src / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    rows, new_ep, new_index = [], 0, 0
    for k in range(args.tasks):
        sfile = (k * BLOCK) // PER_PARQUET                      # the parquet file holding this block's clean head
        assert (k * BLOCK) % PER_PARQUET == 0
        t = pq.read_table(src / f"data/chunk-000/file-{sfile:03d}.parquet")
        d = t.to_pydict()
        first, last = k * BLOCK, k * BLOCK + CLEAN - 1
        keep = [i for i, e in enumerate(d["episode_index"]) if first <= e <= last]
        assert len(keep) == t.num_rows, f"file {sfile} holds episodes outside the clean head"
        d["episode_index"] = [e - first + new_ep for e in d["episode_index"]]
        d["index"] = list(range(new_index, new_index + t.num_rows))
        cols = {name: (pa.array(d[name], type=t.schema.field(name).type)) for name in t.column_names}
        dst = out / f"data/chunk-000/file-{k:03d}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), dst)

        for j in range(CLEAN):
            se, ne = first + j, new_ep + j
            e = dict(ep_src[se])
            assert e["episode_index"] == se
            e["episode_index"] = ne
            e["data/chunk_index"], e["data/file_index"] = 0, k
            e["dataset_from_index"], e["dataset_to_index"] = new_index, new_index + e["length"]
            new_index += e["length"]
            for key in VIDEO_KEYS:
                s = src / f"videos/{key}/chunk-{e[f'videos/{key}/chunk_index']:03d}/file-{e[f'videos/{key}/file_index']:03d}.mp4"
                dci, dfi = ne // FILES_PER_CHUNK, ne % FILES_PER_CHUNK
                dmp4 = out / f"videos/{key}/chunk-{dci:03d}/file-{dfi:03d}.mp4"
                dmp4.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(s, dmp4)
                e[f"videos/{key}/chunk_index"], e[f"videos/{key}/file_index"] = dci, dfi
            rows.append(e)
        new_ep += CLEAN
        print(f"task block {k}: episodes {first}..{last} -> {new_ep - CLEAN}..{new_ep - 1} ({t.num_rows} rows)", flush=True)

    meta = out / "meta"
    (meta / "episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), meta / "episodes/chunk-000/file-000.parquet")
    shutil.copyfile(src / "meta/tasks.parquet", meta / "tasks.parquet")
    for name in ("stats.json", "task_frame_counts.parquet"):
        if (src / "meta" / name).exists():
            shutil.copyfile(src / "meta" / name, meta / name)
    info.update({"total_episodes": new_ep, "total_frames": new_index, "splits": {"train": f"0:{new_ep}"}})
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    print(f"done: {new_ep} episodes, {new_index} frames", flush=True)


if __name__ == "__main__":
    main()
