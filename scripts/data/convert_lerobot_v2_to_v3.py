"""Convert a v2.1 LeRobot dataset to v3 with the sidecars the Z-sight loader reads.

Order matters: gr00t stats run on the v2 ORIGINAL (the existing tooling reads
the v2 layout; the tabular numbers are identical pre/post conversion), then the
official converter produces the v3 tree, then non-standard sidecars
(modality.json, gr00t stats -> stats.json, relative stats) are copied in.

Official converter notes (lerobot 0.4.4,
``lerobot.datasets.v30.convert_dataset_v21_to_v30``):

* CLI: ``--repo-id <name> --root <parent_dir> --push-to-hub false``. With
  ``--root`` given it expects the v2.1 dataset at ``<root>/<repo_id>`` and never
  touches the hub (the v3.0 snapshot_download probe only runs when root is
  None, and push is disabled). Fully offline.
* It converts IN PLACE: after it returns, ``<root>/<repo_id>`` is the v3 tree
  and ``<root>/<repo_id>_old`` holds the original. We therefore run it on a
  disposable staging copy under ``<v3-root parent>/.<v3-root name>_staging``
  and harvest the result into --v3-root, leaving the data and videos of --v2-root untouched (its meta/stats.json is
  rewritten with recomputed frame-level statistics).
* It locates videos via ``videos/*/{video_key}/*.mp4`` where video_key is the
  FEATURE name (e.g. ``observation.images.egocentric``). Datasets whose
  ``video_path`` embeds a literal camera dir (e.g. ``.../egocentric/...``)
  would silently match zero files and the
  conversion would abort on an episode-count mismatch. ``_normalize_video_layout``
  renames the camera dirs in the staging copy to the feature name and rewrites
  ``video_path`` to the standard v2.1 pattern before conversion.
* It merges legacy ``episodes.jsonl`` fields OVER its own computed episode
  metadata (``{**ep_metadata, **ep_video, **ep_legacy_metadata, ...}``). PSI
  collection tooling writes non-standard ``dataset_from_index`` /
  ``dataset_to_index`` fields into v2.1 episodes.jsonl with an INCLUSIVE
  to-index; the v3 reader treats ``dataset_to_index`` as EXCLUSIVE, so the
  stale values make the last frame of every episode unreachable (delta-window
  queries clamp it to the second-to-last frame and mis-flag it as padding).
  ``_sanitize_legacy_episodes`` drops those reserved keys from the staging
  copy so the converter's correct exclusive values survive.
* It concatenates data parquets verbatim, never rewriting columns. The v2.1
  spec defines the ``index`` column as the GLOBAL frame index, but PSI tooling
  writes it restarting at 0 per episode. The official v3 reader uses
  ``item["index"]`` as the absolute index for delta-timestamp queries, so a
  per-episode column silently corrupts every delta window in episodes > 0
  (all queried frames clamp back to the episode start). ``_fix_global_index_column``
  rewrites the column in the staging copy (pyarrow ``set_column``, preserving
  the schema and every other column bit-exact). The stale per-episode "index"
  entries in episodes_stats.jsonl are left as-is: they only feed the official
  ``meta/stats.json``, which neither loader consumes for indexing.

Relative-action stats: ``generate_rel_stats`` requires the embodiment to be
registered in gr00t's ``MODALITY_CONFIGS`` (it reads
``MODALITY_CONFIGS[tag.value]["action"].action_configs``). Embodiments without
a registry entry (e.g. real_g1 / "real_g1_relative_eef_relative_joints") have
no relative-action representation defined, so relative stats are skipped with
a notice; the loader never needs them for such datasets.

Usage:
    python scripts/data/convert_lerobot_v2_to_v3.py \
        --v2-root <v2 dataset dir> --v3-root <output dir> \
        --embodiment simple_g1 [--modality-json <modality.json>]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Standard v2.1 layout expected by the official v21->v30 converter.
DEFAULT_V21_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def _normalize_video_layout(root: Path) -> None:
    """Rename literal camera dirs to feature names so the converter finds them.

    No-op when ``video_path`` already contains the ``{video_key}`` placeholder
    (standard layout). Only single-camera datasets can use a literal dir (one
    pattern cannot distinguish multiple cameras), so anything else is an error.
    """
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    video_path = info.get("video_path")
    if not video_path or "{video_key}" in video_path:
        return

    video_keys = [k for k, ft in info["features"].items() if ft["dtype"] == "video"]
    if len(video_keys) != 1:
        raise ValueError(
            f"video_path {video_path!r} has no {{video_key}} placeholder but the dataset "
            f"has {len(video_keys)} video features {video_keys}; cannot disambiguate."
        )
    video_key = video_keys[0]

    sample = Path(video_path.format(episode_chunk=0, episode_index=0))
    # Expect videos/<chunk>/<camera>/<episode>.mp4
    if len(sample.parts) != 4 or sample.parts[0] != "videos":
        raise ValueError(f"Unsupported video_path layout: {video_path!r}")
    literal_dir = sample.parent.name

    if literal_dir != video_key:
        renamed = 0
        for chunk_dir in sorted((root / "videos").iterdir()):
            src = chunk_dir / literal_dir
            if src.is_dir():
                src.rename(chunk_dir / video_key)
                renamed += 1
        if renamed == 0:
            raise FileNotFoundError(
                f"No '{literal_dir}' camera dirs found under {root / 'videos'}"
            )
        print(f"Normalized {renamed} chunk dir(s): videos/*/{literal_dir} -> videos/*/{video_key}")

    info["video_path"] = DEFAULT_V21_VIDEO_PATH
    info_path.write_text(json.dumps(info, indent=4))


# Per-episode index fields the converter computes itself (exclusive to-index).
# Legacy episodes.jsonl entries carrying these (PSI tooling, inclusive
# to-index) would override the correct values; see module docstring.
RESERVED_EPISODE_KEYS = ("dataset_from_index", "dataset_to_index")


def _sanitize_legacy_episodes(root: Path) -> None:
    """Drop reserved v3 index fields from the staging copy's episodes.jsonl."""
    episodes_path = root / "meta" / "episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line]
    dropped = sum(1 for ep in episodes for k in RESERVED_EPISODE_KEYS if k in ep)
    if not dropped:
        return
    for ep in episodes:
        for k in RESERVED_EPISODE_KEYS:
            ep.pop(k, None)
    episodes_path.write_text("".join(json.dumps(ep) + "\n" for ep in episodes))
    print(f"Sanitized episodes.jsonl: dropped {dropped} reserved index field(s).")


def _fix_global_index_column(root: Path) -> None:
    """Rewrite per-episode-restarting ``index`` columns to global frame indices.

    Operates on the staging copy's per-episode v2 parquets in sorted order (the
    same order the converter concatenates them), replacing only the ``index``
    column via pyarrow so every other column stays bit-exact.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    cum = 0
    fixed = 0
    for path in sorted(root.glob("data/*/*.parquet")):
        table = pq.read_table(path)
        field_idx = table.schema.get_field_index("index")
        if field_idx == -1:
            raise KeyError(f"'index' column missing in {path}")
        field = table.schema.field("index")
        expected = pa.array(range(cum, cum + len(table)), type=field.type)
        current = table.column("index").combine_chunks()
        if current != expected:
            table = table.set_column(field_idx, field, expected)
            pq.write_table(table, path)
            fixed += 1
        cum += len(table)
    if fixed:
        print(f"Rewrote 'index' column to global frame indices in {fixed} parquet file(s).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v2-root", type=Path, required=True)
    p.add_argument("--v3-root", type=Path, required=True)
    p.add_argument("--embodiment", type=str, required=True)
    p.add_argument("--repo-id", type=str, default=None, help="defaults to v2 dir name")
    p.add_argument(
        "--modality-json", type=Path, default=None,
        help="external modality.json to install into the v3 output when the v2 "
             "original lacks meta/modality.json",
    )
    args = p.parse_args()

    from z_sight.data.gr00t._vendor.embodiment_configs import MODALITY_CONFIGS
    from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
    from z_sight.data.gr00t.stats import (
        LE_ROBOT_REL_STATS_FILENAME,
        generate_rel_stats,
        generate_stats,
    )

    tag = EmbodimentTag.resolve(args.embodiment)

    # 1. gr00t stats on the v2 original (cached if already valid).
    generate_stats(args.v2_root)
    if tag.value in MODALITY_CONFIGS:
        generate_rel_stats(args.v2_root, tag)
    else:
        print(
            f"Skipping relative stats: embodiment {tag.value!r} has no MODALITY_CONFIGS "
            f"entry (no relative-action representation defined)."
        )

    # 2. Official conversion, run on a disposable staging copy (the converter
    #    works in place; see module docstring).
    repo_id = args.repo_id or args.v2_root.name
    if args.v3_root.resolve().is_relative_to(args.v2_root.resolve()):
        raise ValueError(
            f"--v3-root {args.v3_root} must not be nested inside --v2-root "
            f"{args.v2_root} (staging would mutate the v2 tree)"
        )
    args.v3_root.parent.mkdir(parents=True, exist_ok=True)
    staging = args.v3_root.parent / f".{args.v3_root.name}_staging"
    if staging.exists():
        shutil.rmtree(staging)
    work = staging / repo_id
    print(f"Staging v2 copy at {work} ...")
    shutil.copytree(args.v2_root, work)
    _normalize_video_layout(work)
    _sanitize_legacy_episodes(work)
    _fix_global_index_column(work)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lerobot.datasets.v30.convert_dataset_v21_to_v30",
                "--repo-id",
                repo_id,
                "--root",
                str(staging),
                "--push-to-hub",
                "false",
            ],
            check=True,
        )
    except Exception:
        print(f"Conversion failed; staging left at {staging} for debugging.")
        raise
    if args.v3_root.exists():
        shutil.rmtree(args.v3_root)
    shutil.move(str(work), str(args.v3_root))
    shutil.rmtree(staging)

    # 3. Sidecars into the v3 tree.
    v3_meta = args.v3_root / "meta"
    src_modality = args.v2_root / "meta" / "modality.json"
    if not src_modality.exists():
        if args.modality_json is None:
            raise FileNotFoundError(
                f"{src_modality} missing and no --modality-json given"
            )
        src_modality = args.modality_json
    shutil.copy2(src_modality, v3_meta / "modality.json")
    shutil.copy2(args.v2_root / "meta" / "stats.json", v3_meta / "stats.json")
    rel = args.v2_root / LE_ROBOT_REL_STATS_FILENAME
    if rel.exists():
        shutil.copy2(rel, args.v3_root / LE_ROBOT_REL_STATS_FILENAME)
    print(f"Done: {args.v3_root}")


if __name__ == "__main__":
    main()
