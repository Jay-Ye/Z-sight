"""Build a DataLoader over a LeRobot v3 multi-embodiment mix (sharded path).

One production route: per-entry ShardedV3SingleDataset
(embodiment-tagged, modality configs from the processor — single source of
truth), combined by ShardedLeRobotV3Mixture — an infinite IterableDataset
over a weighted, seed-deterministic shard schedule with in-RAM shard caches
and background prefetch. Stats are merged into the processor by the mixture;
drop-tail alignment guarantees every DataLoader batch comes from one shard.
"""
from __future__ import annotations

import logging

from torch.utils.data import DataLoader

from z_sight.data.embodiment_topology import get_topology
from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
from z_sight.data.lerobot.sharded_dataset import (
    ShardedLeRobotV3Mixture,
    ShardedV3SingleDataset,
)

logger = logging.getLogger(__name__)


def build_lerobot_v3_dataloader(
    *,
    entries,
    processor,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int = 2,
    video_backend: str = "torchcodec",
    seed: int = 42,
    shard_size: int = 1024,
    shards_per_epoch: int | None = None,
    training: bool = True,
    shard_sampling_rate: float = 1.0,
    discard_bad_trajectories: bool = True,
    require_valid_actions: bool = False,
    exhaustive: bool = False,
    val_fraction: float = 0.0,
    val_split_seed: int = 42,
    task_sample_power: float = 1.0,
) -> DataLoader:
    if shard_size < 256:
        logger.warning(
            "lerobot_v3 path with shard_size=%d — tiny shards defeat the "
            "decode-cache amortization; set data.shard_size >= 512 for v3 runs.",
            shard_size,
        )

    mcs = processor.get_modality_configs()

    datasets = []
    for e in entries:
        if e.dataset_path is None:
            raise ValueError(
                f"lerobot_v3 entry for embodiment {e.embodiment!r} requires dataset_path."
            )
        tag = EmbodimentTag.resolve(e.embodiment)
        topo = get_topology(e.embodiment)
        datasets.append(
            ShardedV3SingleDataset(
                dataset_path=str(e.dataset_path),
                embodiment_tag=tag,
                modality_configs=mcs[tag.value],
                columns=topo.columns,      # name-derived slice spec (declared on the topology)
                adapter=topo.adapter,      # dataset-specific conversion; None => identity slice
                target_fps=topo.target_fps,  # None = native rate; else all windows strided
                shard_size=shard_size,
                seed=seed,
                video_backend=video_backend,
                discard_bad_trajectories=discard_bad_trajectories,
                val_fraction=val_fraction,
                val_split_seed=val_split_seed,
                split="train" if training else "val",
                absent_action_dims=topo.absent_action_dims,
                stats_key=e.stats_key,
                task_names=e.task_names,
                episode_split=e.episode_split,
                # Thinning is a training-time sampling choice; validation stays exhaustive.
                task_sample_power=task_sample_power if training else 1.0,
            )
        )
    mixture = ShardedLeRobotV3Mixture(
        datasets,
        [e.weight for e in entries],
        processor,
        batch_size=batch_size,
        seed=seed,
        shards_per_epoch=shards_per_epoch,
        training=training,
        shard_sampling_rate=shard_sampling_rate,
        require_valid_actions=require_valid_actions,
        exhaustive=exhaustive,
    )
    return DataLoader(
        mixture,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=processor.collator,
        persistent_workers=(num_workers > 0),
        **({"prefetch_factor": prefetch_factor} if num_workers > 0 else {}),
    )
