"""Datamodule wiring the gr00t sharded data loader into a processor-dispatched model.

``build_lerobot_mix_dataloader`` constructs a :class:`ShardedSingleStepDataset`, wraps it in a 
:class:`ShardedMixtureDataset` (which merges the per-embodiment statistics and pushes 
them into the processor via ``processor.set_statistics`` during ``__init__``), and 
returns a plain ``DataLoader`` that batches the per-step processor outputs with the 
processor's nested collator.

Batch -> model-input conversion is **processor-dispatched**: call
``processor.to_model_input(batch)`` on the result. This keeps ``datamodule.py``
model-agnostic (no dependency on any ``z_sight.models.*`` package).

Notes:
  - Statistics flow automatically: ``ShardedMixtureDataset.__init__`` calls
    ``merge_statistics`` -> ``processor.set_statistics`` -> ``ds.set_processor``,
    so no explicit stats wiring is needed here.
  - ``ShardedMixtureDataset`` is an infinite ``IterableDataset`` (its ``__iter__``
    loops forever with epoch rollover), so iterate it with ``next(iter(loader))``
    or an explicit step budget rather than ``for batch in loader``.
  - Single-process only requires no ``torch.distributed`` init: the dataset's
    seed-symmetry check is a no-op when ``world_size <= 1``. Use ``num_workers=0``
    for deterministic single-process iteration.
"""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader

from z_sight.data.gr00t.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from z_sight.data.gr00t.dataset.sharded_mixture_dataset import ShardedMixtureDataset
from z_sight.data.gr00t.embodiment_tags import EmbodimentTag


def build_lerobot_mix_dataloader(*, entries, processor, batch_size: int, num_workers: int,
                                 prefetch_factor: int = 2,
                                 shard_size: int = 64, video_backend: str = "torchcodec",
                                 allow_padding: bool = True, episode_sampling_rate: float = 0.1,
                                 seed: int = 42, training: bool = True) -> DataLoader:
    """Build a DataLoader mixing N LeRobot datasets (possibly different embodiments).

    Each entry becomes its own ``ShardedSingleStepDataset`` tagged with its real
    embodiment and fed that embodiment's modality config (from the processor — the
    single source of truth). ``ShardedMixtureDataset`` merges per-embodiment
    statistics into the processor during construction.
    """
    mcs = processor.get_modality_configs()
    datasets, weights = [], []
    for e in entries:
        if e.dataset_path is None:
            raise ValueError(
                f"LeRobot dataset entry for embodiment {e.embodiment!r} requires dataset_path."
            )
        tag = EmbodimentTag.resolve(e.embodiment)
        datasets.append(ShardedSingleStepDataset(
            dataset_path=str(e.dataset_path),
            embodiment_tag=tag,
            modality_configs=mcs[tag.value],
            shard_size=shard_size,
            seed=seed,
            video_backend=video_backend,
            allow_padding=allow_padding,
            episode_sampling_rate=episode_sampling_rate,
        ))
        weights.append(e.weight)
    mixture = ShardedMixtureDataset(
        datasets=datasets, weights=weights, processor=processor, seed=seed, training=training,
    )
    loader_kwargs = {"prefetch_factor": prefetch_factor} if num_workers > 0 else {}
    return DataLoader(mixture, batch_size=batch_size, num_workers=num_workers,
                      collate_fn=processor.collator, **loader_kwargs)


def build_lerobot_v3_dataloader(**kwargs):
    """LeRobot v3 path (official-reader backend). See z_sight.data.lerobot.factory."""
    from z_sight.data.lerobot.factory import build_lerobot_v3_dataloader as _build

    return _build(**kwargs)

