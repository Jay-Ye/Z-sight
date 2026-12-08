"""Generate meta/step_filter.jsonl (idle-step filtering) for LeRobot-v3 datasets.

Known issue for Agibot: base movement is currently not in our action space, so some chunks where 
the whole body is idle but base is moving will be filtered out. 

Usage (set NUMPY_MADVISE_HUGEPAGE=0 for large/multi-worker scans):
    NUMPY_MADVISE_HUGEPAGE=0 python scripts/data/generate_step_filter.py \
        --dataset-path <v3 dataset dir> --embodiment egodex|egoverse_mecka|... \
        [--threshold 1e-3] [--min-idle-sec 0.5] [--min-active-sec 1.0] \
        [--trim-tail-sec 0.0] [--columns state_key ...] [--num-workers 8] [--overwrite]

    # streamed from the Hub (export HF_TOKEN for gated hf:// datasets)
    NUMPY_MADVISE_HUGEPAGE=0 python scripts/data/generate_step_filter.py \
        --dataset-path hf://datasets/Jay-Ye/EgoVerse-Aria-LeRobot-V3.0 \
        --embodiment egoverse_aria --overwrite --num-workers 12
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from z_sight.data.embodiment_topology import get_topology  # noqa: E402
from z_sight.data.lerobot.modality import ModalitySchema  # noqa: E402
from z_sight.data.lerobot.stats import ensure_feature_stats  # noqa: E402

logger = logging.getLogger("generate_step_filter")

STEP_FILTER_FILENAME = "meta/step_filter.jsonl"
EPISODE_BATCH_SIZE = 128
DEFAULT_SPAN_EPS = 1e-6  # a dim with span below this can't signal motion -- excluded from the max
REMOVED_FRACTION_WARN = 0.6


def open_dataset(dataset_path: str, embodiment: str) -> tuple[Path, Any, bool]:
    from z_sight.data.lerobot.hf_source import is_hf_uri, resolve_dataset_root
    from z_sight.data.lerobot.meta import V3DatasetMeta

    local_root, url_for = resolve_dataset_root(str(dataset_path), alias=embodiment)
    return local_root, V3DatasetMeta(local_root, url_for=url_for), is_hf_uri(str(dataset_path))


def _eligible_episodes(meta) -> list[int]:
    """Every episode except ``meta.discarded_episode_indices``"""
    return [i for i in range(meta.num_episodes) if i not in meta.discarded_episode_indices]


def _batched(items: list[int], size: int) -> Iterator[list[int]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


# --------------------------------------------------------------------------- #
# pure run-length pipeline: activity -> idle mask -> removed indices          #
# --------------------------------------------------------------------------- #


def compute_activity(raw: np.ndarray, spans: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-frame activity for one episode's ``(T, D)`` raw activity-column matrix.

    ``activity[t] = max_d |raw[t+1,d]-raw[t,d]| / spans[d]`` over dims where
    ``valid[d]`` (span >= eps), for ``t in [0, T-2]``. Frame ``T-1`` has no
    successor and inherits frame ``T-2``'s value. Episodes with fewer than 2
    frames, or with no valid dim, get an all-zero (fully "idle-eligible")
    activity array -- the frame-0-is-active rule downstream still protects them.
    """
    t = raw.shape[0]
    activity = np.zeros(t, dtype=np.float64)
    if t < 2 or not valid.any():
        return activity
    diffs = np.abs(np.diff(raw[:, valid].astype(np.float64), axis=0)) / spans[valid]
    step_activity = diffs.max(axis=1)  # (T-1,)
    activity[:-1] = step_activity
    activity[-1] = step_activity[-1]
    return activity


def sec_to_frames(seconds: float, fps: float) -> int:
    """Round seconds to the nearest (>= 0) frame count at ``fps`` (round-half-up)."""
    return max(0, int(math.floor(seconds * fps + 0.5)))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` index ranges where ``mask`` is contiguously True."""
    if mask.size == 0:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def idle_from_activity(activity: np.ndarray, threshold: float) -> np.ndarray:
    """Threshold activity into an idle boolean mask; frame 0 is always ACTIVE
    regardless of its activity value (DROID convention)."""
    idle = activity < threshold
    if idle.size:
        idle = idle.copy()
        idle[0] = False
    return idle


def merge_short_idle_runs(idle: np.ndarray, min_idle_frames: int) -> np.ndarray:
    """Idle runs shorter than ``min_idle_frames`` are reclassified active (mid-motion
    pauses shorter than this stay active)."""
    idle = idle.copy()
    for start, end in _runs(idle):
        if end - start < min_idle_frames:
            idle[start:end] = False
    return idle


def drop_short_active_runs(idle: np.ndarray, min_active_frames: int) -> np.ndarray:
    """Active runs (bounded by idle frames or episode edges) shorter than
    ``min_active_frames`` are reclassified idle -- noise blips too short to fill
    one action-chunk window (1.0s of training default = one chunk; a motion
    segment shorter than that can't fill a window)."""
    idle = idle.copy()
    active = ~idle
    for start, end in _runs(active):
        if end - start < min_active_frames:
            idle[start:end] = True
    return idle


def trim_active_tails(idle: np.ndarray, trim_frames: int) -> np.ndarray:
    """Mark the last ``trim_frames`` of every remaining active run idle too
    (DROID settling-tail trim; no-op when ``trim_frames <= 0``)."""
    if trim_frames <= 0:
        return idle
    idle = idle.copy()
    active = ~idle
    for start, end in _runs(active):
        cut = max(start, end - trim_frames)
        idle[cut:end] = True
    return idle


def removed_indices_for_episode(
    raw: np.ndarray,
    spans: np.ndarray,
    valid: np.ndarray,
    fps: float,
    threshold: float,
    min_idle_sec: float,
    min_active_sec: float,
    trim_tail_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """``(removed_step_indices, activity)`` for one episode: threshold -> merge
    short idle -> drop short active -> trim tails -> removed = everything not in
    a surviving active range."""
    activity = compute_activity(raw, spans, valid)
    idle = idle_from_activity(activity, threshold)
    idle = merge_short_idle_runs(idle, sec_to_frames(min_idle_sec, fps))
    idle = drop_short_active_runs(idle, sec_to_frames(min_active_sec, fps))
    idle = trim_active_tails(idle, sec_to_frames(trim_tail_sec, fps))
    return np.flatnonzero(idle), activity


# --------------------------------------------------------------------------- #
# raw-column activity spec: topology state columns -> slices + spans          #
# --------------------------------------------------------------------------- #


@dataclass
class ActivitySpec:
    raw_columns: list[str]  # unique original_key parquet columns to read
    slices: list[tuple[str, int, int]]  # (original_key, start, end), one per activity column, in order
    spans: np.ndarray  # (D,) q99-q01 per concatenated dim, D = sum of slice widths
    valid: np.ndarray  # (D,) span >= eps


def _resolve_activity_column_keys(topology, override: list[str] | None) -> list[str]:
    """Default = every ``columns['state']`` key excluding "confidence"/"extrinsics"
    substring matches (see module docstring for the conservativeness argument).
    ``override`` (``--columns``) bypasses this entirely."""
    if override:
        return list(override)
    if not topology.columns or "state" not in topology.columns:
        raise ValueError(
            "topology declares no columns['state'] -- cannot derive an activity signal"
        )
    return [k for k in topology.columns["state"] if "confidence" not in k and "extrinsics" not in k]


def build_activity_spec(
    root: Path, embodiment: str, columns_override: list[str] | None, eps: float
) -> ActivitySpec:
    topology = get_topology(embodiment)
    activity_column_keys = _resolve_activity_column_keys(topology, columns_override)
    schema = ModalitySchema.from_topology(root, topology.columns)
    feature_stats = ensure_feature_stats(root)

    slices: list[tuple[str, int, int]] = []
    span_parts: list[np.ndarray] = []
    for key in activity_column_keys:
        r = schema.subkey_range("state", key)
        slices.append((r.original_key, r.start, r.end))
        stat = feature_stats.get(r.original_key)
        if stat is None:
            raise KeyError(
                f"No feature stats for {r.original_key!r} (activity column {key!r}) in "
                f"{root} -- the dataset's meta/stats.json must "
                f"carry stats for this column."
            )
        # q01/q99 preserve the feature's native (possibly >1-D, e.g. (21, 3)
        # keypoints) shape in meta/stats.json -- flatten to match FULL()'s
        # flattened start:end before slicing.
        q01 = np.asarray(stat["q01"], dtype=np.float64).reshape(-1)[r.start : r.end]
        q99 = np.asarray(stat["q99"], dtype=np.float64).reshape(-1)[r.start : r.end]
        span_parts.append(q99 - q01)

    spans = np.concatenate(span_parts) if span_parts else np.zeros(0)
    raw_columns = sorted({original_key for original_key, _, _ in slices})
    valid = spans >= eps
    if not valid.any():
        logger.warning(
            "%s: every activity dim has span < %g -- idle detection will be a no-op "
            "(all frames read as zero activity).",
            embodiment, eps,
        )
    return ActivitySpec(raw_columns=raw_columns, slices=slices, spans=spans, valid=valid)


def _stack_column(series) -> np.ndarray:
    """Stack a parquet feature column into ``(T, ...)`` float32 (copy of
    ``shard_cache._stack_column`` -- kept self-contained, see module docstring
    of the sibling generate_relative_stats.py for the rationale)."""
    def _coerce(x):
        a = np.asarray(x)
        if a.dtype == object:
            a = np.array(x.tolist() if hasattr(x, "tolist") else x, dtype=np.float32)
        return a.astype(np.float32, copy=False)

    return np.stack([_coerce(x) for x in series])


def _episode_raw_matrix(df, slices: list[tuple[str, int, int]]) -> np.ndarray:
    """``(T, D)`` matrix concatenating every activity-column slice, in declared
    order. A raw feature may load as >2-D (e.g. ``(T, 21, 3)`` keypoints) --
    flattened per-frame to match FULL()/RANGE()'s flattened start:end, same as
    the ``build_activity_spec`` stats slicing."""
    cols: dict[str, np.ndarray] = {}
    parts: list[np.ndarray] = []
    for original_key, start, end in slices:
        if original_key not in cols:
            cols[original_key] = _stack_column(df[original_key])
        col = cols[original_key].reshape(cols[original_key].shape[0], -1)
        parts.append(col[:, start:end])
    return np.concatenate(parts, axis=1) if parts else np.zeros((len(df), 0))


# --------------------------------------------------------------------------- #
# episode-batch scan, optionally parallelized via DataLoader worker processes  #
# --------------------------------------------------------------------------- #


@dataclass
class _ScanContext:
    meta: Any
    raw_columns: list[str]
    slices: list[tuple[str, int, int]]
    spans: np.ndarray
    valid: np.ndarray
    fps: float
    threshold: float
    min_idle_sec: float
    min_active_sec: float
    trim_tail_sec: float


def _build_scan_context(
    dataset_path: str,
    embodiment: str,
    columns_override: list[str] | None,
    threshold: float,
    min_idle_sec: float,
    min_active_sec: float,
    trim_tail_sec: float,
    eps: float,
) -> _ScanContext:
    """Rebuild meta/spec for one process by opening ``dataset_path`` from
    scratch -- called lazily in whichever process actually runs it (the parent
    itself at ``num_workers=0``, or each fork worker otherwise). By the time
    this runs, the parent's earlier ``open_dataset`` call (episode selection)
    has already populated the local HF snapshot cache for ``hf://`` roots, so
    this re-resolve is a local cache hit."""
    root, meta, _streaming = open_dataset(dataset_path, embodiment)
    spec = build_activity_spec(root, embodiment, columns_override, eps)
    return _ScanContext(
        meta=meta, raw_columns=spec.raw_columns, slices=spec.slices, spans=spec.spans,
        valid=spec.valid, fps=meta.fps, threshold=threshold, min_idle_sec=min_idle_sec,
        min_active_sec=min_active_sec, trim_tail_sec=trim_tail_sec,
    )


def _process_batch(ctx: _ScanContext, batch: list[int]) -> dict[str, Any]:
    """One episode batch -> ``{"removed": {ep: (removed_indices, length)}, "activity": (N,)}``.
    TABULAR ONLY -- no video, no ShardCache, no adapter."""
    tables = ctx.meta.read_episode_tables(batch, ctx.raw_columns)
    removed: dict[int, tuple[np.ndarray, int]] = {}
    activity_parts: list[np.ndarray] = []
    for ep in batch:
        df = tables[ep]
        raw = _episode_raw_matrix(df, ctx.slices)
        removed_idx, activity = removed_indices_for_episode(
            raw, ctx.spans, ctx.valid, ctx.fps, ctx.threshold,
            ctx.min_idle_sec, ctx.min_active_sec, ctx.trim_tail_sec,
        )
        removed[ep] = (removed_idx, len(df))
        activity_parts.append(activity)
    return {
        "removed": removed,
        "activity": np.concatenate(activity_parts) if activity_parts else np.zeros(0),
    }


class _EpisodeBatchDataset(Dataset):
    """Finite map-style Dataset: one item = one episode batch."""

    def __init__(
        self, dataset_path: str, embodiment: str, columns_override: list[str] | None,
        threshold: float, min_idle_sec: float, min_active_sec: float, trim_tail_sec: float,
        eps: float, batches: list[list[int]],
    ):
        self.dataset_path = dataset_path
        self.embodiment = embodiment
        self.columns_override = columns_override
        self.threshold = threshold
        self.min_idle_sec = min_idle_sec
        self.min_active_sec = min_active_sec
        self.trim_tail_sec = trim_tail_sec
        self.eps = eps
        self.batches = batches
        self._ctx: _ScanContext | None = None

    def __len__(self) -> int:
        return len(self.batches)

    def _context(self) -> _ScanContext:
        if self._ctx is None:
            self._ctx = _build_scan_context(
                self.dataset_path, self.embodiment, self.columns_override, self.threshold,
                self.min_idle_sec, self.min_active_sec, self.trim_tail_sec, self.eps,
            )
        return self._ctx

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return _process_batch(self._context(), self.batches[idx])


def _identity_collate(item):
    return item


def _run_batches(ds: _EpisodeBatchDataset, num_workers: int) -> list[dict[str, Any]]:
    if num_workers == 0:
        return [ds[i] for i in tqdm(range(len(ds)), desc="episode batches")]
    loader = DataLoader(
        ds, batch_size=None, shuffle=False, num_workers=num_workers,
        collate_fn=_identity_collate, prefetch_factor=2,
    )
    return list(tqdm(loader, total=len(ds), desc="episode batches"))


# --------------------------------------------------------------------------- #
# public API                                                                   #
# --------------------------------------------------------------------------- #


def generate_step_filter(
    root: Path,
    meta,
    embodiment: str,
    threshold: float = 1e-3,
    min_idle_sec: float = 0.5,
    min_active_sec: float = 1.0,
    trim_tail_sec: float = 0.0,
    columns: list[str] | None = None,
    dataset_path: str | None = None,
    num_workers: int = 0,
    eps: float = DEFAULT_SPAN_EPS,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    """Run the idle-step detector over eligible episodes.

    Returns ``(records, diagnostics)``: ``records`` maps episode_index ->
    removed step indices (only episodes with a non-empty removal set are
    present, matching the loader's JSONL contract); ``diagnostics`` carries the
    activity percentile table, removed-frame fraction, and any fully-removed
    episode indices (candidates for ``discarded_episode_indices`` -- still
    written into ``records`` as-is).
    """
    episode_ids = _eligible_episodes(meta)
    if not episode_ids:
        raise FileNotFoundError(f"No eligible episodes for {root}")

    batches = list(_batched(episode_ids, EPISODE_BATCH_SIZE))
    ds = _EpisodeBatchDataset(
        dataset_path or str(root), embodiment, columns, threshold, min_idle_sec,
        min_active_sec, trim_tail_sec, eps, batches,
    )
    parts = _run_batches(ds, num_workers)

    records: dict[int, list[int]] = {}
    activity_samples: list[np.ndarray] = []
    total_frames = 0
    total_removed = 0
    fully_removed: list[int] = []
    for part in parts:
        for ep, (removed_idx, length) in part["removed"].items():
            total_frames += length
            total_removed += len(removed_idx)
            if len(removed_idx) > 0:
                records[ep] = sorted(int(i) for i in removed_idx)
            if len(removed_idx) == length:
                fully_removed.append(ep)
        if part["activity"].size:
            activity_samples.append(part["activity"])

    removed_fraction = total_removed / total_frames if total_frames else 0.0
    all_activity = np.concatenate(activity_samples) if activity_samples else np.zeros(0)
    percentiles = {
        p: (float(np.percentile(all_activity, p)) if all_activity.size else float("nan"))
        for p in (50, 90, 99)
    }

    logger.info(
        "%s: removed %d/%d frames (%.4f) across %d episodes",
        embodiment, total_removed, total_frames, removed_fraction, len(episode_ids),
    )
    logger.info(
        "Activity percentiles (sampled, %d frames): p50=%.6g p90=%.6g p99=%.6g",
        all_activity.size, percentiles[50], percentiles[90], percentiles[99],
    )
    if removed_fraction > REMOVED_FRACTION_WARN:
        logger.warning(
            "%s: removed-frame fraction %.4f exceeds %.2f -- threshold/min-* settings "
            "may be too aggressive; check the activity percentile table above.",
            embodiment, removed_fraction, REMOVED_FRACTION_WARN,
        )
    if fully_removed:
        logger.info(
            "%d episode(s) entirely removed this scan (will be union-merged into "
            "info.json['discarded_episode_indices']): %s",
            len(fully_removed), sorted(fully_removed),
        )

    diagnostics = {
        "removed_fraction": removed_fraction,
        "percentiles": percentiles,
        "fully_removed_episodes": sorted(fully_removed),
        "num_episodes": len(episode_ids),
        "total_frames": total_frames,
        "total_removed": total_removed,
    }
    return records, diagnostics


def write_step_filter(
    dataset_path: Path,
    records: dict[int, list[int]],
    overwrite: bool,
    write_dataset_copy: bool = True,
) -> None:
    """Whole-file replace: keep an existing filter unless ``--overwrite`` (no
    per-episode merge). Writes the dataset's ``meta/step_filter.jsonl``
    (best-effort, atomic tmp+rename -- skipped for streaming roots) AND mirrors
    the exact JSONL text into the repo stats store, same precedence as the
    other stats sidecars."""
    from z_sight.data.stats_store import find_stats_file, mirror_text_to_store

    path = dataset_path / STEP_FILTER_FILENAME
    existing = find_stats_file(dataset_path, STEP_FILTER_FILENAME)
    if existing is not None and not overwrite:
        logger.info("Keeping existing %s (pass --overwrite to replace)", existing)
        return

    lines = [
        json.dumps({"episode_index": ep, "step_indices": sorted(int(i) for i in idxs)})
        for ep, idxs in sorted(records.items())
    ]
    text = "\n".join(lines) + ("\n" if lines else "")

    if write_dataset_copy:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text(text)
            os.replace(tmp, path)
        except OSError as e:
            logger.warning("Could not write %s (%s); repo stats store still updated.", path, e)
    else:
        logger.info("Streaming source: repo stats store is the only copy for %s.", STEP_FILTER_FILENAME)

    stored = mirror_text_to_store(dataset_path, STEP_FILTER_FILENAME, text)
    logger.info(
        "Mirrored %s -> %s (%d episode(s) with removals)", STEP_FILTER_FILENAME, stored, len(records),
    )


def write_discarded_episodes(
    dataset_path: Path,
    new_discards: list[int],
    write_dataset_copy: bool = True,
) -> None:
    """Union-merge newly fully-removed episodes into ``info.json``'s
    ``discarded_episode_indices``. Additive-only (never drops an existing
    entry) and unconditional -- unlike :func:`write_step_filter` this is NOT
    gated by ``--overwrite``: discovering an all-idle episode is monotonic-safe
    information, so it's always merged in whenever the filter generation
    actually runs. Writes the dataset's ``meta/info.json`` (best-effort, atomic
    tmp+rename -- skipped for streaming roots) AND mirrors the FULL updated
    ``info.json`` dict into the repo stats store -- the store copy is the only
    distribution channel for streaming datasets, which have no other."""
    from z_sight.data.stats_store import mirror_to_store

    if not new_discards:
        return
    path = dataset_path / "meta" / "info.json"
    info = json.loads(path.read_text())
    existing = {int(i) for i in info.get("discarded_episode_indices", [])}
    merged = sorted(existing | {int(i) for i in new_discards})
    if merged == sorted(existing):
        return  # nothing new to persist

    info["discarded_episode_indices"] = merged
    if write_dataset_copy:
        try:
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text(json.dumps(info, indent=4) + "\n")
            os.replace(tmp, path)
        except OSError as e:
            logger.warning("Could not write %s (%s); repo stats store still updated.", path, e)
    else:
        logger.info("Streaming source: repo stats store is the only copy for meta/info.json's discards.")

    stored = mirror_to_store(dataset_path, "meta/info.json", info)
    logger.warning(
        "%d episode(s) written into discarded_episode_indices (dataset+store, now %d total): %s -> %s",
        len(new_discards), len(merged), sorted(int(i) for i in new_discards), stored,
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-path", required=True,
                    help="v3 dataset directory, or hf://datasets/<owner>/<name> to stream it")
    ap.add_argument("--embodiment", required=True)
    ap.add_argument("--threshold", type=float, default=1e-3,
                    help="Span-normalized activity threshold below which a frame is idle.")
    ap.add_argument("--min-idle-sec", type=float, default=0.5,
                    help="Idle runs shorter than this are reclassified active (mid-motion pauses).")
    ap.add_argument("--min-active-sec", type=float, default=1.0,
                    help="Active runs shorter than this are reclassified idle -- 1.0s = one action "
                         "chunk; a motion segment shorter than one chunk can't fill a window.")
    ap.add_argument("--trim-tail-sec", type=float, default=0.0,
                    help="Additionally remove the last N seconds of every remaining active range "
                         "(DROID settling-tail trim; off by default).")
    ap.add_argument("--columns", nargs="*", default=None,
                    help="Override the default activity-column selection for this run "
                         "(raw state-column keys under columns['state']); bypasses the "
                         "confidence/extrinsics exclusion too.")
    ap.add_argument("--num-workers", type=int, default=8,
                    help="DataLoader worker processes for the episode-batch scan. 0 = in-process.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.num_workers < 0:
        ap.error("--num-workers must be >= 0")
    if args.columns is not None and len(args.columns) == 0:
        ap.error(
            "--columns given with no values; omit --columns entirely to use the "
            "default activity-column selection"
        )

    root, meta, streaming = open_dataset(args.dataset_path, args.embodiment)
    records, diagnostics = generate_step_filter(
        root, meta, args.embodiment, threshold=args.threshold, min_idle_sec=args.min_idle_sec,
        min_active_sec=args.min_active_sec, trim_tail_sec=args.trim_tail_sec, columns=args.columns,
        dataset_path=args.dataset_path, num_workers=args.num_workers,
    )
    write_step_filter(root, records, overwrite=args.overwrite, write_dataset_copy=not streaming)
    write_discarded_episodes(
        root, diagnostics["fully_removed_episodes"], write_dataset_copy=not streaming,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
