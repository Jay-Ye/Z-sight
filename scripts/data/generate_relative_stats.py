"""Generate the action-codec stats sidecar(s) for a LeRobot-v3 dataset.

Dispatches on the embodiment topology's ``action_transform`` codec:

- ``relative_eef`` (e.g. ``agibot_beta_gripper``): relative pose stats keyed by the relative
  action sub-keys. Always computes BOTH domains in one scan: ``chunk_relative``
  (targets ``t..t+H-1`` relative to state ``t``) writes ``meta/relative_stats.json``;
  ``frame_relative`` (per-frame deltas) writes ``meta/delta_stats.json``. Must match
  training: same ``--action-horizon``. Grippers stay absolute (``meta/stats.json``).
- ``hand48d`` (egodex / egoverse_*): validity-filtered 48-D stats written as
  ``hand48d`` entries into the STANDARD sidecars — absolute distribution into
  ``meta/stats.json``, codec deltas into ``meta/delta_stats.json`` — loaded by the
  hand48d adapters in place of unit placeholder stats. Invalid entries (egodex
  pose_confidence == 0, egoverse -1000 sentinels) are NaN-masked per dim, mirroring
  the per-dim loss mask; the delta bucket uses the codec math over consecutive
  frames (the training-time ``delta[0] ≡ 0`` rows are excluded).

``--max-episodes`` caps the scan for both codecs, sampling episodes uniformly
across the whole dataset so the subset stays representative.

Values, validity, and windowing come from the same topology columns / builder
functions the trainer uses, so stats and training can't drift.

``--dataset-path`` accepts multiple paths: each is scanned sequentially (same
``--embodiment``/topology for all), and the samples accumulate into ONE union
stats set written out to every path. Frame-count weighting falls out of the
accumulation naturally.

Usage (set NUMPY_MADVISE_HUGEPAGE=0 for large/multi-worker scans):
    NUMPY_MADVISE_HUGEPAGE=0 python scripts/data/generate_relative_stats.py \
        --dataset-path <v3 dataset dir> --embodiment egodex|egoverse_mecka|... \
        [--action-horizon 30] [--max-episodes N] [--sample-stride H] \
        [--num-workers 8] [--overwrite]

    # streamed from the Hub (export HF_TOKEN for gated hf:// datasets)
    NUMPY_MADVISE_HUGEPAGE=0 python scripts/data/generate_relative_stats.py \
        --dataset-path hf://datasets/Jay-Ye/EgoDex-LeRobot-V3.0 \
        --embodiment egodex --action-horizon 30 \
        --max-episodes 500000 --overwrite --num-workers 12 --sample-stride 10

    NUMPY_MADVISE_HUGEPAGE=0 python scripts/data/generate_relative_stats.py \
        --dataset-path hf://datasets/jay-ye99/AgiBotWorld-Beta-gripper-LeRobot-V3.0 \
        --embodiment agibot_beta_gripper --action-horizon 30 \
        --max-episodes 500000 --overwrite --num-workers 12 --sample-stride 10

    # multiple datasets with DIFFERENT topologies (same codec identity): give one
    # --embodiment per --dataset-path, zipped 1:1. Without --store-key the union
    # stats are written to every path's store dir (replacing the per-dataset
    # stats); with --store-key they land ONLY in <stats store>/<key>/ and nothing
    # existing is touched -- adopt later by copying into the per-dataset dirs.
    NUMPY_MADVISE_HUGEPAGE=0 python scripts/data/generate_relative_stats.py \
        --dataset-path hf://datasets/Jay-Ye/EgoVerse-Mecka-LeRobot-V3.0 \
                       hf://datasets/Jay-Ye/EgoVerse-Scale-LeRobot-V3.0 \
                       hf://datasets/Jay-Ye/EgoVerse-Aria-LeRobot-V3.0 \
                       hf://datasets/Jay-Ye/EgoDex-LeRobot-V3.0 \
        --embodiment egoverse_mecka egoverse_scale egoverse_aria egodex \
        --action-horizon 30 --store-key human48d_merge \
        --max-episodes 500000 --overwrite --num-workers 12 --sample-stride 10
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from tqdm import tqdm

import numpy as np
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from z_sight.data.embodiment_topology import get_topology  # noqa: E402
from z_sight.data.gr00t.embodiment_tags import EmbodimentTag  # noqa: E402
from z_sight.data.gr00t.types import ModalityConfig, VLAStepData  # noqa: E402
from z_sight.data.lerobot.modality import ModalitySchema  # noqa: E402
from z_sight.data.lerobot.shard_cache import ShardCache  # noqa: E402
from z_sight.data.lerobot.sharded_dataset import (  # noqa: E402
    DefaultSliceAdapter,
    resolve_window_stride,
)
from z_sight.data.transforms.action_transform import build_action_transforms  # noqa: E402

logger = logging.getLogger("generate_relative_stats")

REL_STATS_FILENAME = "meta/relative_stats.json"
DELTA_STATS_FILENAME = "meta/delta_stats.json"
STATS_FILENAME = "meta/stats.json"
DOMAIN_FILENAMES = {
    "chunk_relative": REL_STATS_FILENAME,
    "frame_relative": DELTA_STATS_FILENAME,
}
EPISODE_BATCH_SIZE = 128


_ACC_STALL = 2.0**53  # float64 sequential accumulation stalls once sum/increment ratio hits 2^53


def _check_stats_sanity(stats: dict[str, list[float]]) -> None:
    """Cross-validate mean (accumulation path) against quantiles (sorting path).

    A distribution's mean is rigorously bounded by ``0.99*q01 + 0.01*min <= mean
    <= 0.99*q99 + 0.01*max`` (at most 1% of mass beyond each of q01/q99, capped
    by min/max), so any violation means silent numeric corruption of the
    accumulation — e.g. the float32 2^24 saturation this guard was added for.
    Also warns when ``count * max|x|`` eats into float64's own 2^53 headroom."""
    mean, q01, q99 = (np.asarray(stats[k], dtype=np.float64) for k in ("mean", "q01", "q99"))
    lo, hi, count = (np.asarray(stats[k], dtype=np.float64) for k in ("min", "max", "count"))
    ok = ~np.isnan(mean)
    tol = 1e-6 * np.maximum(1.0, np.abs(hi - lo))
    bad = ok & ((mean < 0.99 * q01 + 0.01 * lo - tol) | (mean > 0.99 * q99 + 0.01 * hi + tol))
    if bad.any():
        logger.warning(
            "IMPOSSIBLE mean-vs-quantile relation on dims %s (mean outside the "
            "[0.99*q01+0.01*min, 0.99*q99+0.01*max] envelope) — the accumulation is "
            "numerically corrupt; do NOT trust these mean/std values.",
            np.flatnonzero(bad).tolist(),
        )
    headroom = ok & (count * np.maximum(np.abs(lo), np.abs(hi)) > _ACC_STALL / 8)
    if headroom.any():
        logger.warning(
            "dims %s: count*max|x| within 3 bits of the float64 accumulation stall "
            "(2^53) — means may lose precision; switch to chunked/Welford reduction.",
            np.flatnonzero(headroom).tolist(),
        )


def _nan_stats(values: np.ndarray) -> dict[str, list[float]]:
    """Per-dim stats over an ``(N, D)`` array with NaN = invalid (excluded per dim).

    mean/std use a float64 accumulator: float32 axis-0 accumulation is sequential
    (pairwise summation only covers the innermost axis) and saturates at 2^24,
    silently corrupting means once N * |value| crosses ~16.7M. Identical on
    NaN-free input to a plain (non-NaN-aware) per-dim reduction, so this is used
    unconditionally regardless of whether ``values`` actually carries NaNs.

    A dim that is invalid in EVERY row (an embodiment whose hardware structurally never
    reports it, e.g. the G1's ring/little fingertips) reduces to NaN for every statistic.
    NaN in a sidecar poisons ``normalize_quantile`` — and a NaN action survives the
    per-dim loss mask, since ``NaN * 0`` is still NaN — so those dims get NEUTRAL stats
    instead, making normalization the identity on a column that carries no information.
    ``count == 0`` still records that nothing was observed."""
    with warnings.catch_warnings():
        # all-NaN dims are handled explicitly below; numpy's "Mean of empty slice" /
        # "All-NaN slice encountered" would be one warning per such dim.
        warnings.simplefilter("ignore", RuntimeWarning)
        out = {
            "mean": np.nanmean(values, axis=0, dtype=np.float64),
            "std": np.nanstd(values, axis=0, dtype=np.float64),
            "min": np.nanmin(values, axis=0),
            "max": np.nanmax(values, axis=0),
            "q01": np.nanquantile(values, 0.01, axis=0),
            "q99": np.nanquantile(values, 0.99, axis=0),
        }
    count = np.sum(~np.isnan(values), axis=0).astype(int)
    never = count == 0
    if never.any():
        logger.info(
            "dims %s were invalid in all %d rows — writing neutral stats "
            "(mean 0 / std 1 / bounds +-1) so normalization is the identity there.",
            np.flatnonzero(never).tolist(), values.shape[0],
        )
        for key, neutral in (("mean", 0.0), ("std", 1.0), ("min", -1.0),
                             ("max", 1.0), ("q01", -1.0), ("q99", 1.0)):
            out[key] = np.where(never, neutral, out[key])
    out = {k: np.asarray(v).tolist() for k, v in out.items()}
    out["count"] = count.tolist()
    _check_stats_sanity(out)
    return out


def open_dataset(dataset_path: str, embodiment: str) -> tuple[Path, Any, bool]:
    from z_sight.data.lerobot.hf_source import is_hf_uri, resolve_dataset_root
    from z_sight.data.lerobot.meta import V3DatasetMeta

    local_root, url_for = resolve_dataset_root(str(dataset_path), alias=embodiment)
    return local_root, V3DatasetMeta(local_root, url_for=url_for), is_hf_uri(str(dataset_path))


def _select_episodes(meta, max_episodes: int | None) -> list[int]:
    """Uniformly subsample eligible episodes (excluding ``meta.discarded_episode_indices``,
    same as the training loader's shard generation)."""
    eligible = [i for i in range(meta.num_episodes) if i not in meta.discarded_episode_indices]
    if max_episodes is None or len(eligible) <= max_episodes:
        return eligible
    positions = np.linspace(0, len(eligible) - 1, max_episodes).round().astype(int)
    ids = sorted({eligible[p] for p in positions})
    logger.info("Sampling %d of %d eligible episodes uniformly.", len(ids), len(eligible))
    return ids


def _batched(items: list[int], size: int) -> Iterator[list[int]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _build_modality_configs(topology, action_horizon: int) -> dict[str, ModalityConfig]:
    """State/action-only modality config (no video/language) — the same layout as
    ``z_sight.models.vla.modality.build_modality_config`` minus video/language."""
    action_deltas = (
        [i + 1 for i in range(action_horizon)]
        if topology.actions_are_observations
        else list(range(action_horizon))
    )
    from z_sight.models.vla.modality import smooth_context_frames

    K = smooth_context_frames(topology)
    state_deltas = [0] if K == 0 else (
        list(range(-K, 1)) + list(range(max(action_deltas) + 1, max(action_deltas) + K + 1))
    )
    return {
        "state": ModalityConfig(delta_indices=state_deltas, modality_keys=list(topology.state_keys)),
        "action": ModalityConfig(delta_indices=action_deltas, modality_keys=list(topology.action_keys)),
    }


def _window_bounds(
    schema: ModalitySchema, modality_configs: dict[str, ModalityConfig], window_stride: int
) -> tuple[int, int]:
    """(min, max) raw-frame delta offset across every tabular column ShardCache will
    load — the same scaling ``ShardCache.build`` applies internally. Used to bound the
    step range so every sampled window fits inside its episode with no ``is_pad``."""
    tabular, _ = schema.feat_window(modality_configs)
    deltas = [window_stride * d for offs in tabular.values() for d in offs]
    return min(deltas), max(deltas)


def _iter_windows(
    meta, cache: ShardCache, min_delta: int, max_delta: int, stride_raw: int
) -> Iterator[tuple[int, int]]:
    """(episode, step) pairs whose window fits fully inside the episode (no padding),
    spaced ``stride_raw`` raw frames apart, restricted to ``meta.step_filter`` when present
    (matching the training loader's step_filter semantics: filtered ids gate the window
    ANCHOR, not every raw frame the window touches)."""
    for ep in cache.episodes:
        n = cache.episode_length(ep)
        lo = max(0, -min_delta)
        hi = n - max_delta  # exclusive
        if hi <= lo:
            continue
        allowed = meta.step_filter.get(ep)
        allowed_set = {int(s) for s in allowed} if allowed is not None else None
        for step in range(lo, hi, stride_raw):
            if allowed_set is not None and step not in allowed_set:
                continue
            yield ep, step


def _flatten_window(vla: VLAStepData) -> dict[str, Any]:
    """VLAStepData -> the flat ``{state.<k>, action.<k>, _action_valid, _state_valid}``
    dict the codec transforms consume (video/text-free subset of ``FlattenVLAStep``)."""
    out: dict[str, Any] = {"embodiment": vla.embodiment.value}
    for k, v in vla.states.items():
        out[f"state.{k}"] = np.asarray(v, dtype=np.float32)
    for k, v in vla.actions.items():
        out[f"action.{k}"] = np.asarray(v, dtype=np.float32)
    valid = vla.valid_masks or {}
    action_valid = {
        k: np.asarray(valid[f"action.{k}"], dtype=bool) for k in vla.actions if f"action.{k}" in valid
    }
    state_valid = {
        k: np.asarray(valid[f"state.{k}"], dtype=bool) for k in vla.states if f"state.{k}" in valid
    }
    if action_valid:
        out["_action_valid"] = action_valid
    if state_valid:
        out["_state_valid"] = state_valid
    return out


# --------------------------------------------------------------------------- #
# episode-batch scan, optionally parallelized via DataLoader worker processes  #
# --------------------------------------------------------------------------- #


@dataclass
class _ScanContext:
    """Everything one process needs to turn an episode batch into per-window
    samples: built once per process (lazily, in ``_EpisodeBatchDataset``), never
    passed across the multiprocessing boundary."""

    meta: Any
    schema: ModalitySchema
    tag: EmbodimentTag
    adapter: Any
    modality_configs: dict[str, ModalityConfig]
    window_stride: int
    stride_raw: int
    min_delta: int
    max_delta: int
    # frame_codec / chunk_codec are shared by both kinds: relative_eef and
    # hand48d both always build both domain codecs (cheap — no per-window cost
    # until .apply() runs). relative_eef applies both unconditionally
    # (``domains``); hand48d applies both explicitly in its own batch processor.
    frame_codec: Any = None
    chunk_codec: Any = None
    domains: tuple[str, ...] = ()
    # relative_eef
    action_keys: set[str] | None = None
    # relative_eef: full topology key lists (not just the relativized subset in
    # ``action_keys``), for the unconditional absolute model-facing scan.
    state_keys: tuple[str, ...] | None = None
    full_action_keys: tuple[str, ...] | None = None
    # hand48d
    akey: str | None = None


def _build_scan_context(
    dataset_path: str, embodiment: str, action_horizon: int, kind: str, sample_stride: int | None,
) -> _ScanContext:
    """Rebuild meta/schema/adapter/codec(s) for one process's episode-batch scan
    by opening ``dataset_path`` from scratch. Called lazily, in whichever
    process actually runs it: the parent process itself when ``num_workers=0``,
    or each fork worker otherwise. By the time this runs, the parent's earlier
    ``open_dataset`` call (used for episode selection) has already populated the
    local HF snapshot cache for ``hf://`` roots, so this re-resolve is a local
    cache hit — no re-download, even from freshly forked workers."""
    root, meta, _streaming = open_dataset(dataset_path, embodiment)
    topology = get_topology(embodiment)
    spec = topology.action_transform
    schema = ModalitySchema.from_topology(root, topology.columns)
    tag = EmbodimentTag.resolve(embodiment)
    adapter = topology.adapter or DefaultSliceAdapter()
    modality_configs = _build_modality_configs(topology, action_horizon)
    window_stride = resolve_window_stride(meta.fps, topology.target_fps)
    stride_raw = (sample_stride or action_horizon) * window_stride
    min_delta, max_delta = _window_bounds(schema, modality_configs, window_stride)

    ctx = _ScanContext(
        meta=meta, schema=schema, tag=tag, adapter=adapter, modality_configs=modality_configs,
        window_stride=window_stride, stride_raw=stride_raw, min_delta=min_delta, max_delta=max_delta,
    )
    if kind == "relative_eef":
        ctx.domains = ("chunk_relative", "frame_relative")
        chunk_transforms, relative_keys, _ = build_action_transforms(
            {embodiment: replace(spec, domain="chunk_relative")}
        )
        frame_transforms, _, _ = build_action_transforms({embodiment: replace(spec, domain="frame_relative")})
        ctx.chunk_codec, ctx.frame_codec = chunk_transforms[0], frame_transforms[0]
        ctx.action_keys = relative_keys[embodiment]
        ctx.state_keys = tuple(topology.state_keys)
        ctx.full_action_keys = tuple(topology.action_keys)
    elif kind == "hand48d":
        refs = list(spec.refs)
        ctx.akey = refs[0]
        frame_transforms, _, _ = build_action_transforms({embodiment: replace(spec, domain="frame_relative")})
        chunk_transforms, _, _ = build_action_transforms({embodiment: replace(spec, domain="chunk_relative")})
        ctx.frame_codec, ctx.chunk_codec = frame_transforms[0], chunk_transforms[0]
    elif kind == "absolute":
        ctx.state_keys = tuple(topology.state_keys)
        ctx.full_action_keys = tuple(topology.action_keys)
    else:
        raise ValueError(f"Unknown scan kind {kind!r}.")
    return ctx


def _process_relative_eef_batch(ctx: _ScanContext, batch: list[int]) -> dict[str, np.ndarray]:
    """One episode batch -> a flat dict of two kinds of per-window samples"""
    cache = ShardCache.build(ctx.meta, ctx.schema, ctx.modality_configs, batch, window_stride=ctx.window_stride)
    codecs = {"chunk_relative": ctx.chunk_codec, "frame_relative": ctx.frame_codec}
    parts: dict[str, list[np.ndarray]] = {
        f"{dom}/{akey}": [] for dom in ctx.domains for akey in ctx.action_keys
    }
    abs_parts: dict[str, list[np.ndarray]] = {f"abs/state.{k}": [] for k in ctx.state_keys}
    abs_parts.update({f"abs/action.{k}": [] for k in ctx.full_action_keys})
    for ep, step in _iter_windows(ctx.meta, cache, ctx.min_delta, ctx.max_delta, ctx.stride_raw):
        window = cache.get_window(ep, step)
        vla = ctx.adapter.build(window, ctx.modality_configs, ctx.schema, ctx.tag, ep, step)
        valid_masks = vla.valid_masks or {}
        for k in ctx.state_keys:
            v = np.atleast_2d(np.asarray(vla.states[k], dtype=np.float32))
            sv = valid_masks.get(f"state.{k}")
            if sv is not None:
                v = np.where(np.atleast_2d(np.asarray(sv, dtype=bool)), v, np.nan).astype(np.float32)
            abs_parts[f"abs/state.{k}"].append(v)
        for k in ctx.full_action_keys:
            v = np.asarray(vla.actions[k], dtype=np.float32)
            av = valid_masks.get(f"action.{k}")
            if av is not None:
                v = np.where(np.asarray(av, dtype=bool), v, np.nan).astype(np.float32)
            abs_parts[f"abs/action.{k}"].append(v)
        for dom in ctx.domains:
            out = codecs[dom].apply(_flatten_window(vla))
            action_valid = out.get("_action_valid", {})
            for akey in ctx.action_keys:
                k = f"action.{akey}"
                if k in out:
                    v = np.asarray(out[k], dtype=np.float32)
                    av = action_valid.get(akey)
                    if av is not None:
                        v = np.where(np.asarray(av, dtype=bool), v, np.nan).astype(np.float32)
                    parts[f"{dom}/{akey}"].append(v)
    merged: dict[str, list[np.ndarray]] = {**parts, **abs_parts}
    return {key: np.concatenate(arrs, axis=0) for key, arrs in merged.items() if arrs}


def _process_absolute_batch(ctx: _ScanContext, batch: list[int]) -> dict[str, np.ndarray]:
    """One episode batch -> ``{"abs/state.<k>", "abs/action.<k>"}``, no codec
    (codec-less embodiments, i.e. no ``action_transform``)."""
    cache = ShardCache.build(ctx.meta, ctx.schema, ctx.modality_configs, batch, window_stride=ctx.window_stride)
    abs_parts: dict[str, list[np.ndarray]] = {f"abs/state.{k}": [] for k in ctx.state_keys}
    abs_parts.update({f"abs/action.{k}": [] for k in ctx.full_action_keys})
    for ep, step in _iter_windows(ctx.meta, cache, ctx.min_delta, ctx.max_delta, ctx.stride_raw):
        window = cache.get_window(ep, step)
        vla = ctx.adapter.build(window, ctx.modality_configs, ctx.schema, ctx.tag, ep, step)
        valid_masks = vla.valid_masks or {}
        for k in ctx.state_keys:
            v = np.atleast_2d(np.asarray(vla.states[k], dtype=np.float32))
            sv = valid_masks.get(f"state.{k}")
            if sv is not None:
                v = np.where(np.atleast_2d(np.asarray(sv, dtype=bool)), v, np.nan).astype(np.float32)
            abs_parts[f"abs/state.{k}"].append(v)
        for k in ctx.full_action_keys:
            v = np.asarray(vla.actions[k], dtype=np.float32)
            av = valid_masks.get(f"action.{k}")
            if av is not None:
                v = np.where(np.asarray(av, dtype=bool), v, np.nan).astype(np.float32)
            abs_parts[f"abs/action.{k}"].append(v)
    return {key: np.concatenate(arrs, axis=0) for key, arrs in abs_parts.items() if arrs}


def _process_hand48d_batch(ctx: _ScanContext, batch: list[int]) -> dict[str, np.ndarray]:
    """One episode batch -> ``{"abs"|"delta"|"rel": (N, 48), "n_windows": (1,)}``
    (empty dict if the batch contributed zero windows)."""
    cache = ShardCache.build(ctx.meta, ctx.schema, ctx.modality_configs, batch, window_stride=ctx.window_stride)
    akey = ctx.akey
    abs_parts: list[np.ndarray] = []
    delta_parts: list[np.ndarray] = []
    rel_parts: list[np.ndarray] = []
    for ep, step in _iter_windows(ctx.meta, cache, ctx.min_delta, ctx.max_delta, ctx.stride_raw):
        window = cache.get_window(ep, step)
        vla = ctx.adapter.build(window, ctx.modality_configs, ctx.schema, ctx.tag, ep, step)
        action = np.asarray(vla.actions[akey], dtype=np.float32)  # (H, 48) anchor-camera absolute
        action_valid = (vla.valid_masks or {}).get(f"action.{akey}")
        action_valid = (
            np.ones_like(action, dtype=bool) if action_valid is None else np.asarray(action_valid, dtype=bool)
        )
        abs_parts.append(np.where(action_valid, action, np.nan))

        flat = _flatten_window(vla)
        frame_out = ctx.frame_codec.apply(flat)
        frame_valid = frame_out.get("_action_valid", {}).get(akey)
        frame_valid = (
            np.ones_like(action, dtype=bool) if frame_valid is None else np.asarray(frame_valid, dtype=bool)
        )
        delta_parts.append(np.where(frame_valid, frame_out[f"action.{akey}"], np.nan))

        flat = _flatten_window(vla)
        chunk_out = ctx.chunk_codec.apply(flat)
        chunk_valid = chunk_out.get("_action_valid", {}).get(akey)
        chunk_valid = (
            np.ones_like(action, dtype=bool) if chunk_valid is None else np.asarray(chunk_valid, dtype=bool)
        )
        rel_parts.append(np.where(chunk_valid, chunk_out[f"action.{akey}"], np.nan))

    if not abs_parts:
        return {}
    return {
        "abs": np.concatenate(abs_parts, axis=0),
        "delta": np.concatenate(delta_parts, axis=0),
        "rel": np.concatenate(rel_parts, axis=0),
        "n_windows": np.array([len(abs_parts)]),
    }


class _EpisodeBatchDataset(Dataset):
    """Finite map-style Dataset: one item = one episode batch."""

    def __init__(
        self, dataset_path: str, embodiment: str, action_horizon: int, kind: str,
        sample_stride: int | None, batches: list[list[int]],
    ):
        self.dataset_path = dataset_path
        self.embodiment = embodiment
        self.action_horizon = action_horizon
        self.kind = kind
        self.sample_stride = sample_stride
        self.batches = batches
        self._ctx: _ScanContext | None = None

    def __len__(self) -> int:
        return len(self.batches)

    def _context(self) -> _ScanContext:
        if self._ctx is None:
            self._ctx = _build_scan_context(
                self.dataset_path, self.embodiment, self.action_horizon, self.kind, self.sample_stride,
            )
        return self._ctx

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        ctx = self._context()
        batch = self.batches[idx]
        if self.kind == "relative_eef":
            return _process_relative_eef_batch(ctx, batch)
        if self.kind == "hand48d":
            return _process_hand48d_batch(ctx, batch)
        return _process_absolute_batch(ctx, batch)


def _identity_collate(item):
    return item


def _run_windows(
    dataset_path: str, embodiment: str, action_horizon: int, kind: str,
    sample_stride: int | None, episode_ids: list[int], num_workers: int,
) -> list[dict[str, np.ndarray]]:
    """Episode-batched window scan, optionally parallelized."""
    batches = list(_batched(episode_ids, EPISODE_BATCH_SIZE))
    ds = _EpisodeBatchDataset(dataset_path, embodiment, action_horizon, kind, sample_stride, batches)

    if num_workers == 0:
        return [ds[i] for i in tqdm(range(len(ds)), desc="episode batches")]

    loader = DataLoader(
        ds, batch_size=None, shuffle=False, num_workers=num_workers,
        collate_fn=_identity_collate, prefetch_factor=2,
    )
    return list(tqdm(loader, total=len(ds), desc="episode batches"))


def _run_windows_cached(
    scan_cache_dir: Path | None,
    dataset_path: str, embodiment: str, action_horizon: int, kind: str,
    sample_stride: int | None, episode_ids: list[int], num_workers: int,
) -> list[dict[str, np.ndarray]]:
    """``_run_windows`` with a per-dataset on-disk cache, so a multi-dataset union
    run killed mid-way resumes without re-scanning finished datasets.

    The cache key hashes everything the scan result depends on (path, embodiment,
    horizon, kind, stride, and the exact episode-id list, which shifts whenever the
    dataset grows) -- but NOT adapter/codec code: delete the cache dir after
    changing those. Cache size ~= the scan's in-RAM footprint."""
    if scan_cache_dir is None:
        return _run_windows(dataset_path, embodiment, action_horizon, kind,
                            sample_stride, episode_ids, num_workers)
    import hashlib

    sig = json.dumps([str(dataset_path), embodiment, int(action_horizon), kind,
                      sample_stride, [int(e) for e in episode_ids]])
    digest = hashlib.sha256(sig.encode()).hexdigest()[:16]
    path = Path(scan_cache_dir) / f"{embodiment}-{kind}-{digest}.npz"
    if path.exists():
        logger.info("Scan cache HIT for %s: %s", dataset_path, path)
        z = np.load(path, allow_pickle=False)
        grouped: dict[int, dict[str, np.ndarray]] = {}
        n = 0
        for name in z.files:
            if name == "__n_parts":
                n = int(z[name][0])
                continue
            i, key = name.split("::", 1)
            grouped.setdefault(int(i), {})[key] = z[name]
        return [grouped.get(i, {}) for i in range(n)]

    parts = _run_windows(dataset_path, embodiment, action_horizon, kind,
                         sample_stride, episode_ids, num_workers)
    payload: dict[str, np.ndarray] = {"__n_parts": np.array([len(parts)])}
    for i, part in enumerate(parts):
        for key, arr in part.items():
            payload[f"{i}::{key}"] = arr
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:  # write-then-rename: a kill mid-write never
        np.savez(f, **payload)  # leaves a half-written cache behind
    os.replace(tmp, path)
    logger.info("Scan cache written for %s: %s (%.1f GB)",
                dataset_path, path, path.stat().st_size / 1e9)
    return parts


def generate_relative_stats(
    datasets: list[tuple[Path, Any, str, str]], embodiment: str, action_horizon: int,
    max_episodes: int | None = None, sample_stride: int | None = None,
    num_workers: int = 0, scan_cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute relative pose stats for every relative-EEF action key of an
    embodiment, via the real ``RelativeEEFAction`` codec(s) applied to
    production-built windows. One scan computes BOTH ``chunk_relative`` and
    ``frame_relative``, plus the absolute model-facing scan (unaffected by
    domain). ``datasets`` is scanned sequentially, one ``(local_root, meta,
    dataset_path)`` at a time, accumulating into ONE shared set of buckets --
    a union stats set over all of them. Returns ``{filename: {key: stats}}``
    with one entry per sidecar file: ``meta/relative_stats.json`` and
    ``meta/delta_stats.json`` keyed by relative action sub-key,
    ``meta/stats.json`` keyed by the namespaced ``"state.<key>"``/
    ``"action.<key>"`` ABSOLUTE model-facing distribution scanned straight off
    the adapter-built ``VLAStepData`` (pre-codec)."""
    topology = get_topology(embodiment)
    spec = topology.action_transform
    if spec is None or spec.transform != "relative_eef":
        raise ValueError(
            f"Embodiment {embodiment!r} declares no 'relative_eef' action_transform."
        )
    action_keys = set(spec.refs)
    domains = ("chunk_relative", "frame_relative")
    state_keys = list(topology.state_keys)
    full_action_keys = list(topology.action_keys)

    accum: dict[str, dict[str, list[np.ndarray]]] = {
        dom: {akey: [] for akey in action_keys} for dom in domains
    }
    abs_accum: dict[str, list[np.ndarray]] = {f"state.{k}": [] for k in state_keys}
    abs_accum.update({f"action.{k}": [] for k in full_action_keys})
    for local_root, meta, dataset_path, ds_embodiment in datasets:
        episode_ids = _select_episodes(meta, max_episodes)
        if not episode_ids:
            raise FileNotFoundError(f"No eligible episodes for {local_root}")
        for part in _run_windows_cached(
            scan_cache_dir, dataset_path, ds_embodiment, action_horizon, "relative_eef",
            sample_stride, episode_ids, num_workers,
        ):
            for key, arr in part.items():
                kind, name = key.split("/", 1)
                if kind == "abs":
                    abs_accum[name].append(arr)
                else:
                    accum[kind][name].append(arr)

    result: dict[str, dict[str, Any]] = {}
    for dom in domains:
        filename = DOMAIN_FILENAMES[dom]
        entries: dict[str, Any] = {}
        for akey in action_keys:
            chunks = accum[dom][akey]
            if not chunks:
                raise ValueError(
                    f"No relative samples for {dom}/{akey!r}; are episodes longer than "
                    f"action_horizon={action_horizon}?"
                )
            entries[akey] = _nan_stats(np.concatenate(chunks, axis=0))
            logger.info("%s/%s: %d relative pose samples", dom, akey, entries[akey]["count"][0])
        result[filename] = entries

    abs_entries: dict[str, Any] = {}
    for name, chunks in abs_accum.items():
        if not chunks:
            raise ValueError(f"No absolute samples for model-facing {name!r}.")
        abs_entries[name] = _nan_stats(np.concatenate(chunks, axis=0))
        logger.info("%s: %d absolute samples", name, abs_entries[name]["count"][0])
    result[STATS_FILENAME] = abs_entries
    return result


# --------------------------------------------------------------------------- #
# hand48d codec: validity-filtered 48-D stats                                  #
# --------------------------------------------------------------------------- #


def generate_hand48d_stats(
    datasets: list[tuple[Path, Any, str, str]], embodiment: str, max_episodes: int | None, action_horizon: int,
    sample_stride: int | None = None, num_workers: int = 0,
    scan_cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """``{filename: {"hand48d": stats}}`` for a hand48d-codec embodiment, via the
    real ``Hand48DAction`` codec applied to production-built windows. The
    absolute bucket (``meta/stats.json``) is the raw pre-codec action rows; the
    frame-relative delta (``meta/delta_stats.json``) and chunk-relative
    (``meta/relative_stats.json``) buckets are the codec-transformed rows.
    ``datasets`` is scanned sequentially, accumulating into one union stats set."""
    topology = get_topology(embodiment)
    spec = topology.action_transform
    if spec is None or spec.transform != "hand48d":
        raise ValueError(f"Embodiment {embodiment!r} declares no 'hand48d' action_transform.")
    refs = list(spec.refs)
    if len(refs) != 1:
        raise ValueError(f"hand48d stats support exactly one action ref, got {refs!r}")

    abs_acc: list[np.ndarray] = []
    delta_acc: list[np.ndarray] = []
    rel_acc: list[np.ndarray] = []
    n_windows = 0
    n_episodes = 0

    for local_root, meta, dataset_path, ds_embodiment in datasets:
        episode_ids = _select_episodes(meta, max_episodes)
        if not episode_ids:
            raise FileNotFoundError(f"No eligible episodes for {local_root}")
        n_episodes += len(episode_ids)
        for part in _run_windows_cached(
            scan_cache_dir, dataset_path, ds_embodiment, action_horizon, "hand48d",
            sample_stride, episode_ids, num_workers,
        ):
            if not part:
                continue
            abs_acc.append(part["abs"])
            delta_acc.append(part["delta"])
            rel_acc.append(part["rel"])
            n_windows += int(part["n_windows"][0])

    if not abs_acc:
        raise ValueError(f"No hand48d windows sampled for {embodiment!r}.")
    abs_all = np.concatenate(abs_acc, axis=0).astype(np.float32)
    s_abs = _nan_stats(abs_all)
    s_delta = _nan_stats(np.concatenate(delta_acc, axis=0).astype(np.float32)) if delta_acc else None
    s_rel = _nan_stats(np.concatenate(rel_acc, axis=0).astype(np.float32)) if rel_acc else None
    logger.info(
        "%s: %d episodes, %d windows, %d abs samples, valid frac %.3f", embodiment,
        n_episodes, n_windows, abs_all.shape[0], float(np.mean(~np.isnan(abs_all))),
    )

    result: dict[str, dict[str, Any]] = {STATS_FILENAME: {"hand48d": s_abs}}
    if s_delta is not None:
        result[DELTA_STATS_FILENAME] = {"hand48d": s_delta}
    if s_rel is not None:
        result[DOMAIN_FILENAMES["chunk_relative"]] = {"hand48d": s_rel}
    return result


def generate_absolute_stats(
    datasets: list[tuple[Path, Any, str, str]], embodiment: str, action_horizon: int,
    max_episodes: int | None = None, sample_stride: int | None = None,
    num_workers: int = 0, scan_cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """``{meta/stats.json: {"state.<key>"/"action.<key>": stats}}`` for a
    codec-less embodiment (no ``action_transform``): absolute model-facing
    distribution only, scanned off the adapter-built ``VLAStepData`` exactly
    like the absolute bucket of :func:`generate_relative_stats`, minus the
    codec-dependent relative/delta sidecars. ``datasets`` is scanned
    sequentially, accumulating into one union stats set."""
    topology = get_topology(embodiment)
    state_keys = list(topology.state_keys)
    full_action_keys = list(topology.action_keys)

    abs_accum: dict[str, list[np.ndarray]] = {f"state.{k}": [] for k in state_keys}
    abs_accum.update({f"action.{k}": [] for k in full_action_keys})
    for local_root, meta, dataset_path, ds_embodiment in datasets:
        episode_ids = _select_episodes(meta, max_episodes)
        if not episode_ids:
            raise FileNotFoundError(f"No eligible episodes for {local_root}")
        for part in _run_windows_cached(
            scan_cache_dir, dataset_path, ds_embodiment, action_horizon, "absolute",
            sample_stride, episode_ids, num_workers,
        ):
            for key, arr in part.items():
                _, name = key.split("/", 1)
                abs_accum[name].append(arr)

    abs_entries: dict[str, Any] = {}
    for name, chunks in abs_accum.items():
        if not chunks:
            raise ValueError(f"No absolute samples for model-facing {name!r}.")
        abs_entries[name] = _nan_stats(np.concatenate(chunks, axis=0))
        logger.info("%s: %d absolute samples", name, abs_entries[name]["count"][0])
    return {STATS_FILENAME: abs_entries}


def write_store_stats(
    store_key: str, stats: dict[str, dict[str, Any]], overwrite: bool, filename: str,
) -> Path:
    """Merge ``stats`` into ``<stats store>/<store_key>/<name>.json`` only -- the
    per-dataset store dirs and the datasets' ``meta/`` sidecars stay untouched."""
    from z_sight.data.stats_store import stats_store_root

    path = stats_store_root() / store_key / Path(filename).name
    existing: dict[str, Any] = {}
    if path.exists() and path.read_text().strip():
        existing = json.loads(path.read_text())
    for key, value in stats.items():
        if key in existing and not overwrite:
            logger.info("Keeping existing %s (pass --overwrite to replace)", key)
            continue
        existing[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(existing, indent=4) + "\n")
    os.replace(tmp, path)
    return path


def write_relative_stats(
    dataset_path: Path,
    stats: dict[str, dict[str, Any]],
    overwrite: bool,
    filename: str = REL_STATS_FILENAME,
    write_dataset_copy: bool = True,
) -> None:
    """Merge into the domain's stats sidecar (per-key; keep existing unless --overwrite).

    Writes the dataset's ``meta/`` sidecar (best-effort — read-only mounts skip it)
    AND mirrors into the repo stats store so other machines don't recompute."""
    from z_sight.data.stats_store import find_stats_file, mirror_to_store

    path = dataset_path / filename
    existing: dict[str, Any] = {}
    src = find_stats_file(dataset_path, filename)  # merge against dataset or store copy
    if src is not None and src.read_text().strip():
        existing = json.loads(src.read_text())
    for key, value in stats.items():
        if key in existing and not overwrite:
            logger.info("Keeping existing %s (pass --overwrite to replace)", key)
            continue
        existing[key] = value
    if write_dataset_copy:
        try:
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text(json.dumps(existing, indent=4) + "\n")
            os.replace(tmp, path)
        except OSError as e:
            logger.warning("Could not write %s (%s); repo stats store still updated.", path, e)
    else:
        logger.info("Streaming source: repo stats store is the only copy for %s.", filename)
    stored = mirror_to_store(dataset_path, filename, existing)
    logger.info("Mirrored %s -> %s", filename, stored)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-path", required=True, nargs="+",
                    help="v3 dataset directory, or hf://datasets/<owner>/<name> to stream it. "
                         "Repeatable: multiple paths are scanned sequentially into ONE union "
                         "stats set, written to every path.")
    ap.add_argument("--embodiment", required=True, nargs="+",
                    help="One value (applied to every --dataset-path) or one per path, zipped "
                         "1:1. Multiple embodiments must share the same codec identity "
                         "(transform/domain/route/refs).")
    ap.add_argument("--action-horizon", type=int, default=30, help="Match training action_horizon.")
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="Cap episodes per dataset, sampled uniformly across each dataset (None = all).")
    ap.add_argument("--sample-stride", type=int, default=None,
                    help="Model-step spacing between window anchors (default: --action-horizon, i.e. "
                         "non-overlapping windows). --sample-stride 1 gives the densest sampling.")
    ap.add_argument("--num-workers", type=int, default=8,
                    help="DataLoader worker processes for the episode-batch scan. 0 = in-process. "
                         "Workers inherit the (local or hf:// streaming) dataset context via fork, "
                         "same as production training -- no restriction for streaming roots.")
    ap.add_argument("--scan-cache-dir", default=None,
                    help="Per-dataset scan cache dir so a killed multi-dataset run resumes "
                         "without re-scanning finished datasets (default: <stats store>/"
                         ".scan_cache; pass '' to disable). Caches can be large (~= the "
                         "scan's RAM footprint); delete the dir after changing adapters/"
                         "codecs -- episode-list changes invalidate automatically.")
    ap.add_argument("--store-key", default=None,
                    help="Write the union stats ONLY into <stats store>/<store-key>/ "
                         "(assets/stats by default) instead of into every dataset's "
                         "store dir + meta/ sidecar. Existing per-dataset stats are "
                         "left untouched.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.sample_stride is not None and args.sample_stride < 1:
        ap.error("--sample-stride must be >= 1")
    if args.num_workers < 0:
        ap.error("--num-workers must be >= 0")

    embodiments = args.embodiment
    if len(embodiments) == 1:
        embodiments = embodiments * len(args.dataset_path)
    if len(embodiments) != len(args.dataset_path):
        ap.error(f"--embodiment takes 1 value or one per --dataset-path "
                 f"(got {len(args.embodiment)} for {len(args.dataset_path)} paths)")
    # A union stats set only makes sense over one shared codec identity: every
    # embodiment must produce rows in the same representation. (The topologies /
    # adapters may differ -- that is the point of per-path embodiments.)
    specs = [get_topology(e).action_transform for e in embodiments]
    idents = {
        (s.transform, s.domain, s.route, tuple(sorted(s.refs))) if s is not None
        else ("absolute",
              tuple(get_topology(e).state_keys), tuple(get_topology(e).action_keys))
        for e, s in zip(embodiments, specs)
    }
    if len(idents) != 1:
        ap.error(f"--embodiment values disagree on codec identity: {sorted(idents)}")
    spec = specs[0]
    if args.scan_cache_dir == "":
        scan_cache = None
    elif args.scan_cache_dir is None:
        from z_sight.data.stats_store import stats_store_root

        scan_cache = stats_store_root() / ".scan_cache"
    else:
        scan_cache = Path(args.scan_cache_dir)
    resolved = [(p, *open_dataset(p, e)) for p, e in zip(args.dataset_path, embodiments)]
    datasets = [(root, meta, path, e)
                for (path, root, meta, _streaming), e in zip(resolved, embodiments)]
    if spec is None:
        result = generate_absolute_stats(
            datasets, embodiments[0], args.action_horizon,
            max_episodes=args.max_episodes, sample_stride=args.sample_stride,
            num_workers=args.num_workers, scan_cache_dir=scan_cache,
        )
    elif spec.transform == "hand48d":
        result = generate_hand48d_stats(
            datasets, embodiments[0], args.max_episodes, args.action_horizon,
            sample_stride=args.sample_stride, num_workers=args.num_workers,
            scan_cache_dir=scan_cache,
        )
    else:
        result = generate_relative_stats(
            datasets, embodiments[0], args.action_horizon,
            max_episodes=args.max_episodes, sample_stride=args.sample_stride,
            num_workers=args.num_workers, scan_cache_dir=scan_cache,
        )

    for filename, entries in result.items():
        for key, s in entries.items():
            logger.info("%s/%s q01=%s q99=%s", filename, key,
                        np.round(s["q01"], 4).tolist(), np.round(s["q99"], 4).tolist())
        if args.store_key:
            out = write_store_stats(args.store_key, entries,
                                    overwrite=args.overwrite, filename=filename)
            logger.info("Wrote %d entries into %s", len(entries), out)
        else:
            for _path, root, _meta, streaming in resolved:
                write_relative_stats(root, entries, overwrite=args.overwrite, filename=filename,
                                     write_dataset_copy=not streaming)
                logger.info("Wrote %d entries into %s", len(entries), root / filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
