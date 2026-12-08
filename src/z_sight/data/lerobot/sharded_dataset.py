"""Sharded loading path: weighted shard schedule + in-RAM shard caches with
background prefetch.

ShardedV3SingleDataset: one dataset's metadata + shard assembly + cache builds.
ShardedLeRobotV3Mixture (IterableDataset): infinite epochs of a weighted,
seed-deterministic shard schedule, partitioned disjointly across
rank x dataloader-worker slots. The schedule itself is identical on every
rank — the SAME seed must be configured everywhere. Shards are sampled WITH
replacement (a shard can appear more than once per epoch). Per shard: samples
are shuffled, processed into a buffer, and emitted only in complete groups of
batch_size (the partial group at shard end is discarded), so every DataLoader
batch comes from exactly one shard (V-homogeneous batches; no cross-shard
straddling). With ``require_valid_actions`` the buffer also lets rejected
samples be backfilled from the rest of the shard without breaking that
alignment. The next scheduled shard's cache is built in a
background thread while the current one drains; when the consumer abandons
the generator mid-shard, the executor's shutdown waits for the in-flight
prefetch build to finish before returning (no orphaned threads).

Cross-rank V-uniformity per step is NOT enforced here (all current datasets
share one V); revisit with a V-grouped schedule when a multi-V model lands.

DataLoader usage: the mixture yields PROCESSED per-step dicts (processor
applied per sample), so wrap it as ``DataLoader(mixture,
batch_size=<same batch_size as the mixture>, collate_fn=processor.collator)``.
The DataLoader batch_size must equal the mixture's batch_size or the
per-shard drop-tail alignment guarantee (every batch from one shard) breaks.
"""
from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
from z_sight.data.gr00t.types import MessageType, ModalityConfig, VLAStepData
from z_sight.data.lerobot.hf_source import resolve_dataset_root
from z_sight.data.lerobot.meta import V3DatasetMeta
from z_sight.data.lerobot.modality import ModalitySchema
from z_sight.data.lerobot.shard_cache import ShardCache
from z_sight.data.lerobot.sharding import generate_shards, task_keep_probs, val_episode_indices
from z_sight.data.lerobot.stats import load_dataset_statistics, merge_dataset_statistics

logger = logging.getLogger(__name__)


def resolve_window_stride(native_fps: float, target_fps: float | None) -> int:
    """Frames to advance per model step: round(native/target); 1 = native rate."""
    if target_fps is None:
        return 1
    stride = max(1, round(native_fps / target_fps))
    assert abs(native_fps / stride - target_fps) < 1e-6, (
        f"target_fps {target_fps:.3g} not an integer divisor of native {native_fps:.3g} fps; "
        f"got stride {stride} (actual {native_fps / stride:.3g} fps)"
    )
    logger.warning(
        f"subsampling dataset from native {native_fps:.3g} fps -> target {target_fps:.3g} fps with stride {stride}"
    )
    return stride


def to_uint8_hwc(frames: torch.Tensor) -> np.ndarray:
    """(T,C,H,W) or (C,H,W), float[0,1] or uint8 -> (T,H,W,C) uint8 numpy."""
    x = frames if frames.dim() == 4 else frames.unsqueeze(0)
    if x.dtype != torch.uint8:
        x = (x * 255.0).round().clamp(0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous().numpy()


def assemble_video(
    item: dict, modality_configs: dict[str, ModalityConfig], schema: ModalitySchema
) -> tuple[dict[str, list[np.ndarray]], dict[str, np.ndarray]]:
    """Video windows -> ``(images {cam: [frames]}, pad {"video.<cam>": is_pad bool})``."""
    images: dict[str, list[np.ndarray]] = {}
    pad: dict[str, np.ndarray] = {}
    vc = modality_configs.get("video")
    if vc is not None:
        for cam in vc.modality_keys:
            feat = schema.video_original_key(cam)
            frames = to_uint8_hwc(item[feat])
            images[cam] = [frames[i] for i in range(frames.shape[0])]
            if f"{feat}_is_pad" in item:
                pad[f"video.{cam}"] = np.asarray(item[f"{feat}_is_pad"], dtype=bool)
    return images, pad


def assemble_vla_step(
    item: dict,
    modality_configs: dict[str, ModalityConfig],
    schema: ModalitySchema,
    embodiment_tag: EmbodimentTag,
    episode_index: int,
    step_index: int,
) -> VLAStepData:
    """Assemble a VLAStepData from a raw backend window dict.

    Handles video (to_uint8_hwc), state/action slicing, pad masks, task text,
    and metadata. Pure function — no I/O.
    """
    images, pad = assemble_video(item, modality_configs, schema)
    states: dict[str, np.ndarray] = {}
    actions: dict[str, np.ndarray] = {}

    for modality, target in (("state", states), ("action", actions)):
        cfg = modality_configs.get(modality)
        if cfg is None:
            continue
        for key in cfg.modality_keys:
            r = schema.subkey_range(modality, key)
            arr = item[r.original_key]
            if isinstance(arr, torch.Tensor):
                arr = arr.unsqueeze(0) if arr.dim() == 1 else arr
                target[key] = arr[:, r.start : r.end].to(torch.float32).numpy()
            else:
                arr = np.atleast_2d(np.asarray(arr, dtype=np.float32))
                target[key] = arr[:, r.start : r.end]
            if f"{r.original_key}_is_pad" in item:
                pad[f"{modality}.{key}"] = np.asarray(item[f"{r.original_key}_is_pad"], dtype=bool)

    return VLAStepData(
        images=images,
        states=states,
        actions=actions,
        text=item.get("task"),
        embodiment=embodiment_tag,
        pad_masks=pad or None,
        metadata={"episode_index": episode_index, "step_index": step_index},
    )


class DefaultSliceAdapter:
    """Built-in fallback SourceAdapter: plain modality-spec slicing (assemble_vla_step) +
    per-column stats from meta/stats.json. Used for any dataset without a registered adapter."""

    def build(self, item, modality_configs, schema, embodiment_tag, episode_index, step_index):
        return assemble_vla_step(
            item, modality_configs, schema, embodiment_tag, episode_index, step_index
        )

    def statistics(self, dataset_path, schema):
        return load_dataset_statistics(dataset_path, schema)


class ShardedV3SingleDataset:
    def __init__(
        self,
        dataset_path: Path | str,
        embodiment_tag: EmbodimentTag,
        modality_configs: dict[str, ModalityConfig],
        columns: dict,
        adapter: object | None = None,
        shard_size: int = 1024,
        seed: int = 42,
        video_backend: str = "torchcodec",
        discard_bad_trajectories: bool = True,
        target_fps: float | None = None,
        val_fraction: float = 0.0,
        val_split_seed: int = 42,
        split: str = "train",
        absent_action_dims: Mapping[str, tuple[int, ...]] | None = None,
        stats_key: str | None = None,
        task_names: list[str] | None = None,
        episode_split: str | None = None,
        task_sample_power: float = 1.0,
    ):
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.absent_action_dims = dict(absent_action_dims or {})
        self.dataset_path, url_for = resolve_dataset_root(
            dataset_path, alias=embodiment_tag.value
        )
        if stats_key is not None:
            from z_sight.data.stats_store import register_stats_key

            register_stats_key(self.dataset_path, stats_key)
        self.embodiment_tag = embodiment_tag
        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.meta = V3DatasetMeta(self.dataset_path, url_for=url_for)
        self.window_stride = resolve_window_stride(self.meta.fps, target_fps)

        # Dataset-specific conversion; ``None`` => plain identity slicing.
        self.adapter = adapter or DefaultSliceAdapter()
        self.schema = ModalitySchema.from_topology(self.dataset_path, columns)
        # Idle-step filter (always applied when present) and bad-trajectory
        # discard (toggleable)
        self.step_filter = self.meta.step_filter
        discard = self.meta.discarded_episode_indices if discard_bad_trajectories else None
        selected = self.meta.episode_ids(task_names=task_names, episode_split=episode_split)
        if selected is not None:
            discard = set(discard or ()) | (set(range(self.meta.num_episodes)) - selected)
        self.split = split
        if val_fraction > 0.0:
            n_eps = len(self.meta.episode_lengths)
            val_eps = val_episode_indices(n_eps, val_fraction, val_split_seed)
            held_out = val_eps if split == "train" else set(range(n_eps)) - val_eps
            discard = set(discard or ()) | held_out
            if len(discard) >= n_eps:
                raise ValueError(
                    f"{self.dataset_path}: split={split!r} with val_fraction="
                    f"{val_fraction} leaves no episodes ({n_eps} total)."
                )
        self.shards, self.shard_lengths = generate_shards(
            self.meta.episode_lengths, shard_size, seed,
            step_filter=self.step_filter, discard_indices=discard,
        )
        # Tempered per-task sampling (data.task_sample_power): a per-episode keep
        # probability that the mixture's shard loop applies to every (episode, step) draw.
        # None = every frame is kept.
        self.episode_keep_prob: np.ndarray | None = None
        if task_sample_power != 1.0:
            kept = set(range(self.meta.num_episodes)) - set(discard or ())
            self.episode_keep_prob = self._task_keep_probs(kept, task_sample_power)

    def _task_keep_probs(self, kept: set[int], power: float) -> np.ndarray:
        """Per-episode keep probabilities over ``kept`` from each task's SAMPLED frame
        count (the step filter applied); every kept episode needs exactly one task id."""
        task_ids = self.meta.episode_task_indices
        missing = sorted(ep for ep in kept if task_ids[ep] is None)
        if missing:
            raise ValueError(
                f"{self.dataset_path}: task_sample_power={power} needs a task id for every "
                f"episode (meta/episodes 'tasks'); {len(missing)} of {len(kept)} kept episodes "
                f"have none, e.g. {missing[:5]}"
            )
        multi = sorted(
            ep for ep in kept if len(self.meta.episodes["tasks"].iloc[ep]) > 1
        )
        if multi:
            raise ValueError(
                f"{self.dataset_path}: task_sample_power keys every episode by its single "
                f"task, but episodes {multi[:5]} list several"
            )
        lengths = [
            len(self.step_filter[ep]) if ep in self.step_filter else n
            for ep, n in enumerate(self.meta.episode_lengths)
        ]
        keep = task_keep_probs(lengths, task_ids, power, include=kept)
        frames: dict[int, float] = {}
        sampled: dict[int, float] = {}
        keep_of_task: dict[int, float] = {}
        for ep in kept:
            t = int(task_ids[ep])
            frames[t] = frames.get(t, 0.0) + lengths[ep]
            sampled[t] = sampled.get(t, 0.0) + lengths[ep] * keep[ep]
            keep_of_task[t] = float(keep[ep])
        total, total_sampled = sum(frames.values()), sum(sampled.values())
        names = self.meta.task_strings(np.array(sorted(frames)))
        logger.info(
            "%s: task_sample_power=%.2f -> per-task share of samples "
            "(frames%% -> sampled%%, keep): %s",
            self.dataset_path, power,
            "; ".join(
                f"t{t} {name[:24]!r} {100 * frames[t] / total:.1f}->"
                f"{100 * sampled[t] / total_sampled:.1f} keep {keep_of_task[t]:.2f}"
                for t, name in zip(sorted(frames), names)
            ),
        )
        return keep

    @property
    def num_frames(self) -> int:
        return int(np.sum(self.shard_lengths))

    def get_dataset_statistics(self) -> dict:
        return self.adapter.statistics(self.dataset_path, self.schema)

    def build_vla_step(self, item, ep, step) -> VLAStepData:
        return self.adapter.build(
            item, self.modality_configs, self.schema, self.embodiment_tag, ep, step
        )

    def shard_samples(self, shard_idx: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for ep in self.shards[shard_idx]:
            # step_filter keys give allowed steps; absent episodes use full range.
            steps = self.step_filter.get(ep)
            if steps is None:
                steps = range(self.meta.episode_lengths[ep])
            out.extend((ep, int(step)) for step in steps)
        return out

    def build_cache(self, shard_idx: int, attempts: int = 3) -> ShardCache:
        for attempt in range(1, attempts + 1):
            try:
                return ShardCache.build(
                    self.meta, self.schema, self.modality_configs, self.shards[shard_idx],
                    video_backend=self.video_backend,
                    window_stride=self.window_stride,
                )
            except Exception as e:
                if attempt == attempts:
                    raise
                logger.warning(
                    "shard %d build failed (attempt %d/%d), retrying in %ds: %s",
                    shard_idx, attempt, attempts, 2 ** (attempt - 1), e,
                )
                time.sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")  # loop returns or raises


@lru_cache(maxsize=None)
def _absent_dim_mask(dim: int, absent: tuple[int, ...]) -> np.ndarray:
    m = np.zeros(dim, dtype=bool)
    m[list(absent)] = True
    m.setflags(write=False)
    return m


def _actions_all_valid(
    vla: VLAStepData, absent_action_dims: Mapping[str, tuple[int, ...]] | None = None
) -> bool:
    """False when ANY action dim of the chunk — or of the anchor state — is invalid.

    ``valid_masks["action.<key>"]`` is (H, D) with True = trustworthy; producers
    (e.g. the 48-D hand builders, for untracked hand keypoints) zero-fill the
    invalid entries. A flow-matching loss can simply mask those dims out, but a
    FAST token is a joint DCT+BPE code over the WHOLE (H, D) chunk, so one bad dim
    contaminates every token of the sample — the only correct response is to drop
    the sample. Steps with no ``valid_masks`` are fully valid by construction.

    ``valid_masks["state.<key>"]`` (D,) is checked too: chunk_relative codecs
    compute every action row relative to the anchor state, so a zero-filled anchor
    dim turns that dim's whole relative chunk into near-absolute garbage (which the
    normalization then silently clips into the FAST supervision), and the state
    prompt token would carry the same garbage.

    ``absent_action_dims`` (the embodiment topology's) exempts dims the hardware
    structurally never reports: they are zero for every frame of the dataset, so
    they cost the FAST code nothing and dropping over them would discard 100% of
    the embodiment rather than the untrustworthy tail. The exemption is keyed by
    the feature name, so it applies to the state mask of the same feature as well.
    """
    valid = vla.valid_masks
    if not valid:
        return True
    absent_action_dims = absent_action_dims or {}
    for k, v in valid.items():
        if not (isinstance(k, str) and k.startswith(("action.", "state."))):
            continue
        v = np.asarray(v)
        absent = absent_action_dims.get(k.split(".", 1)[1])
        if absent:
            v = v | _absent_dim_mask(v.shape[-1], absent)
        if not bool(np.all(v)):
            return False
    return True


class ShardedLeRobotV3Mixture(IterableDataset):
    def __init__(
        self,
        datasets: list[ShardedV3SingleDataset],
        weights: list[float],
        processor: Any,
        batch_size: int,
        seed: int = 42,
        shards_per_epoch: int | None = None,
        training: bool = True,
        shard_sampling_rate: float = 1.0,
        require_valid_actions: bool = False,  # drop samples with any invalid action/anchor-state dim
        exhaustive: bool = False,  # one deterministic pass over every shard, then stop
        _slot_override: tuple[int, int] | None = None,  # (slot, total) for tests
    ):
        assert len(datasets) == len(weights) and datasets
        assert 0.0 < shard_sampling_rate <= 1.0, (
            f"shard_sampling_rate must be in (0, 1], got {shard_sampling_rate}"
        )
        self.shard_sampling_rate = float(shard_sampling_rate)
        self.datasets = list(datasets)
        self.weights = np.asarray([float(w) for w in weights])
        self.processor = processor
        self.transform = (
            (processor.train_chain if training else processor.eval_chain)
            if hasattr(processor, "train_chain")
            else None
        )
        self.training = training
        self.exhaustive = bool(exhaustive)
        self.require_valid_actions = bool(require_valid_actions)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shards_per_epoch = (
            shards_per_epoch
            if shards_per_epoch is not None
            else sum(len(d.shards) for d in datasets)
        )
        # Stream-resume offset: the first epoch index __iter__ uses. The
        # trainer calls set_stream_offset(resume_step) before iteration; a segment
        # starting at offset o and running s optimizer steps consumes epoch indices
        # in [o, o+s) at most (>= 1 batch per epoch per slot), so successive
        # segments' epoch ranges never overlap.
        self._epoch_offset = 0
        self._slot_override = _slot_override
        for d in self.datasets:
            if int(np.min(d.shard_lengths)) < self.batch_size:
                logger.warning(
                    "dataset %s has shards smaller than batch_size=%d; those shards "
                    "contribute no samples (drop-tail batch alignment)",
                    d.dataset_path, self.batch_size,
                )
        self.global_stats = merge_dataset_statistics(self.datasets, list(self.weights))
        processor.set_statistics(self.global_stats)

    def _schedule(self, epoch: int) -> list[tuple[int, int]]:
        """Weighted (dataset, shard) sequence; identical on every rank."""
        rng = np.random.default_rng([self.seed, 0x5C4D, epoch])
        # normalize weights by mean shard length so sample-level mixing follows
        # the configured weights
        mean_len = np.asarray([float(np.mean(d.shard_lengths)) for d in self.datasets])
        p = self.weights / mean_len
        p = p / p.sum()
        out = []
        for _ in range(self.shards_per_epoch):
            d = int(rng.choice(len(self.datasets), p=p))
            s = int(rng.integers(len(self.datasets[d].shards)))
            out.append((d, s))
        return out

    def _slot(self) -> tuple[int, int]:
        if self._slot_override is not None:
            return self._slot_override
        from z_sight.data.dist_utils import resolve_rank_world

        rank, world = resolve_rank_world()
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        return rank * nw + wid, world * nw

    def set_stream_offset(self, offset: int) -> None:
        """Start the infinite stream at epoch index ``offset`` (see __init__ note).

        Call before iteration begins (DataLoader workers snapshot the dataset at
        fork). Training-only concern; the val loader keeps offset 0 so validation
        stays deterministic across resumes.
        """
        self._epoch_offset = int(offset)

    def __iter__(self):
        self._dropped_total = 0
        self._considered_total = 0
        slot, total = self._slot()
        if self.exhaustive:
            # Validation semantics: ONE deterministic pass — every (dataset, shard)
            # pair exactly once, without replacement or weighting, split across the
            # rank*worker slots — then stop. Within-shard sampling stays governed by
            # shard_sampling_rate with a fixed (epoch=0) rng, so the pass is
            # identical every time it is materialized.
            pairs = [
                (d, s)
                for d in range(len(self.datasets))
                for s in range(len(self.datasets[d].shards))
            ]
            # Put one shard from every source first, including sources with fewer
            # shards than slots, so short validation covers them across ranks.
            pairs.sort(key=lambda p: (p[1], p[0]))
            schedule = [(i, d, s) for i, (d, s) in enumerate(pairs) if i % total == slot]
            if schedule:  # a slot may own no shards on tiny splits; it just ends
                yield from self._iter_schedule(schedule, 0, slot, total)
            return
        if self.shards_per_epoch < total:
            # slots >= shards_per_epoch would get an empty schedule EVERY epoch
            # and spin forever without yielding
            raise ValueError(
                f"shards_per_epoch={self.shards_per_epoch} < rank*worker slots={total} "
                f"(= world_size * num_workers); this slot would never yield a sample. "
                "Increase shards_per_epoch (or shard count via smaller shard_size), "
                "or reduce world_size/num_workers."
            )
        # shard_lengths already accounts for step filters (not for task_sample_power
        # thinning, which only shortens an already complete batch stream). Every shard
        # drops its incomplete batch; reject streams that would rescan forever without one.
        if not any(
            int(length * self.shard_sampling_rate) >= self.batch_size
            for ds, weight in zip(self.datasets, self.weights)
            if weight > 0
            for length in ds.shard_lengths
        ):
            raise ValueError(
                "No complete training batch remains after step filtering, "
                f"shard_sampling_rate={self.shard_sampling_rate}, and per-shard "
                f"drop-last (batch_size={self.batch_size}). Increase shard_size, "
                "reduce batch_size, or adjust the sampling filters."
            )
        for epoch in itertools.count(self._epoch_offset):
            schedule = [
                (i, d, s) for i, (d, s) in enumerate(self._schedule(epoch)) if i % total == slot
            ]
            if not schedule:  # unreachable after the guard above; kept as dead-safety
                continue
            yield from self._iter_schedule(schedule, epoch, slot, total)

    def _iter_schedule(self, schedule, epoch: int, slot: int, total: int):
        """Iterate (draw_index, dataset, shard) triples; repeated draws shuffle independently."""
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(self.datasets[schedule[0][1]].build_cache, schedule[0][2])
            for j, (draw, d, s) in enumerate(schedule):
                wait_start = time.time()
                try:
                    cache = fut.result()
                except Exception as e:
                    cache = None
                    logger.warning(
                        "slot=%d/%d: shard %d (ds=%d) unbuildable after retries, skipping: %s",
                        slot, total, s, d, e,
                    )
                wait_s = time.time() - wait_start
                if wait_s > 0.1:
                    logger.info(
                        "slot=%d/%d: waited %.2f sec for shard %d (ds=%d)",
                        slot, total, wait_s, s, d,
                    )
                if j + 1 < len(schedule):
                    _, nd, ns = schedule[j + 1]
                    fut = pool.submit(self.datasets[nd].build_cache, ns)
                if cache is None:  # bad shard skipped; keep the pipeline moving
                    continue
                ds = self.datasets[d]
                samples = ds.shard_samples(s)
                rng = np.random.default_rng([self.seed, 0x5A11, epoch, draw, d, s])
                order = rng.permutation(len(samples))
                # Subsample a fraction of the shard's steps
                n = int(len(samples) * self.shard_sampling_rate)

                picks = order[:n]
                thinned = 0
                if ds.episode_keep_prob is not None:
                    # Tempered per-task sampling: thin the frames of longer tasks with a
                    # fresh draw per pass, so every frame is still visited over the run.
                    episodes = np.fromiter(
                        (samples[int(i)][0] for i in picks), dtype=np.int64, count=len(picks)
                    )
                    kept_mask = rng.random(len(picks)) < ds.episode_keep_prob[episodes]
                    picks = picks[kept_mask]
                    thinned = int(len(kept_mask) - kept_mask.sum())

                group: list[Any] = [] # host a batch of samples
                considered = dropped = 0
                for i in picks:
                    ep, step = samples[int(i)]
                    vla = ds.build_vla_step(cache.get_window(ep, step), ep, step)
                    considered += 1
                    if self.require_valid_actions and not _actions_all_valid(
                        vla, ds.absent_action_dims
                    ):
                        dropped += 1
                        continue
                    vla.metadata["shard"] = (d, s)
                    if self.transform is not None:
                        group.append(self.transform(vla))
                    else:  # processor without pre-built chains
                        group.append(self.processor(
                            [{"type": MessageType.EPISODE_STEP.value, "content": vla}]
                        ))
                    if len(group) == self.batch_size:
                        yield from group
                        group = []

                if self.require_valid_actions or thinned:
                    self._dropped_total += dropped
                    self._considered_total += considered
                    logger.info(
                        "slot=%d/%d shard (ds=%d, s=%d): thinned %d / %d draws (task "
                        "sampling); dropped %d / %d samples with invalid action dims "
                        "(run total %d / %d); tail discarded: %d",
                        slot, total, d, s, thinned, n, dropped, considered,
                        self._dropped_total, self._considered_total, len(group),
                    )
