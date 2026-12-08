"""Pydantic config system for training.

Defines TrainConfig, DataConfig, ModelConfig (base), and LaunchConfig.
Model-specific configs extend ModelConfig.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal, Optional

import tyro
from pydantic import BaseModel, Field, model_validator

_STRICT = {"arbitrary_types_allowed": True, "extra": "forbid"}


class WandbConfig(BaseModel):
    """Weights & Biases logging."""

    enabled: bool = False
    project: str = "z-sight"
    entity: Optional[str] = None
    group: Optional[str] = None
    # wandb run id — managed by the trainer (persisted per run, reused on resume);
    # set explicitly only to force-attach to a specific existing run.
    id: Optional[str] = None
    resume: str = "allow"  # allow | must | never. The trainer overrides this per run.

    model_config = _STRICT


class LoggingConfig(BaseModel):
    """Console / metric logging cadence."""

    log_interval: int = 1
    # Every N steps time data-wait + forward on every rank and log rank/* (0 = off).
    rank_timing_interval: int = 10

    model_config = _STRICT


class DatasetEntry(BaseModel):
    """One dataset in a (possibly multi-embodiment) mix.

    ``backend`` selects the loader:

    - ``"lerobot"`` — ShardedSingleStepDataset (infinite IterableDataset, sharded).
    - ``"lerobot_v3"`` — LeRobot v3 sharded loader (infinite IterableDataset, shard caches).

    ``embodiment`` is the single dataset identity: it resolves to an ``EmbodimentTag`` and to
    the registered ``EmbodimentTopology`` (keys + v3 ``columns`` spec + source ``adapter``).
    """

    backend: str
    embodiment: str
    weight: float = 1.0
    dataset_path: Optional[str] = None
    # Pin this dataset's NORMALIZATION sidecars (stats/delta_stats/relative_stats.json)
    # to <stats store>/<stats_key>/ instead of its own store dir — e.g. several
    # entries sharing one merged stat set (scripts/data/generate_relative_stats.py
    # --store-key). Per-dataset metadata (info.json, step_filter.jsonl) is unaffected.
    stats_key: Optional[str] = None
    # Keep episodes whose metadata ``tasks`` list contains one of these strings.
    # None keeps every task.
    task_names: Optional[list[str]] = None
    # Keep one named range from the dataset ``info.json`` ``splits`` map, such as
    # ``"train"`` or ``"val"``. None keeps every episode. This is the dataset's own
    # split, independent of ``DataConfig.val_fraction``.
    episode_split: Optional[str] = None

    model_config = _STRICT


class LocalCacheSpec(BaseModel):
    """Copy an immutable dataset tree to node-local storage before data workers start.

    The trainer copies ``source_root`` to ``<cache_root>/<identity>`` once per node (see
    ``data/local_cache.py``) and rewrites every ``dataset_path`` under ``source_root``
    to the copy. Config and checkpoint metadata keep the source paths.
    """

    source_root: str
    identity: str
    cache_root: str = "/dev/shm/z-sight-data"
    workers: int = 8

    model_config = _STRICT


class DataConfig(BaseModel):
    """Dataset and modality configuration."""

    datasets: Annotated[list[DatasetEntry], tyro.conf.Suppress]
    local_cache: Annotated[Optional[LocalCacheSpec], tyro.conf.Suppress] = None
    val_datasets: Annotated[Optional[list[DatasetEntry]], tyro.conf.Suppress] = None
    # Alternative to `val_datasets` (lerobot_v3 only): hold out this fraction of
    # each training dataset's EPISODES for validation. The val loader is then
    # built from the same `datasets` entries with split="val", using the same
    # processor and the same require_valid_actions as training. 0.0 = off.
    # Episodes are assigned by hashing (val_split_seed, episode id), so the split
    # is reproducible and stable when episodes are appended to a dataset.
    # Setting both `val_datasets` and `val_fraction` is an error.
    val_fraction: float = 0.0
    val_split_seed: int = 42
    # Dataloader knobs.
    num_workers: int = 4
    val_num_workers: Optional[int] = None
    prefetch_factor: int = 2
    shard_size: int = 2000
    video_backend: str = "torchcodec"
    allow_padding: bool = True
    shard_sampling_rate: float = 1.0 # fraction of each shard's steps to sample per pass
    # Tempered per-task sampling inside a lerobot_v3 dataset: a task's share of the samples
    # is proportional to (its frame count) ** task_sample_power. 1.0 = every frame equally
    # likely (long tasks dominate in proportion to their length); 0.5 = square-root
    # tempering (a task with 4x the frames gets 2x the samples); 0.0 = every task equally
    # likely. Implemented by thinning the frames of longer tasks per shard pass, so the
    # shortest task keeps every frame and training steps, not epochs, set the budget.
    # Per dataset (the shortest task of EACH dataset keeps every frame), train loader only
    # (validation stays exhaustive), and it needs one task id per episode (meta/episodes
    # ``tasks``): a dataset without them is rejected.
    task_sample_power: float = Field(1.0, ge=0.0, le=1.0)
    discard_bad_trajectories: bool = True # whether to drop info.json's discarded_episode_indices
    # Drop any sample whose action chunk has ANY invalid (untracked/zero-filled) dim.
    # Flow-matching runs leave this False: they mask invalid dims out of the loss and
    # keep the rest of the chunk. Token-space (FAST) runs MUST set it True — a FAST
    # code is a joint DCT+BPE over the whole (H, D) chunk, so a single invalid dim
    # corrupts every token and there is no per-dim mask to hide behind.
    require_valid_actions: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)

    model_config = _STRICT

    @model_validator(mode="after")
    def _check_val_source(self) -> "DataConfig":
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"data.val_fraction must be in [0, 1), got {self.val_fraction}")
        if self.val_datasets and self.val_fraction > 0.0:
            raise ValueError(
                "data.val_datasets and data.val_fraction are alternative ways to get a "
                "validation loader; set exactly one (got val_datasets with "
                f"{len(self.val_datasets)} entries and val_fraction={self.val_fraction})."
            )
        return self


class TrainConfig(BaseModel):
    """Training loop hyperparameters."""

    batch_size: int = 32
    num_train_steps: int = 100_000
    weight_decay: float = 1e-10
    warmup_steps: int = 1000
    seed: int = 42
    extra: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Shared Accelerate trainer knobs                                    #
    # ------------------------------------------------------------------ #
    # AdamW
    peak_lr: float = 2.5e-5
    decay_lr: float = 2.5e-6 # only works with lr_schedule="cosine"
    decay_steps: int = 30_000 # only works with lr_schedule="cosine"
    lr_schedule: Literal["cosine", "constant"] = "cosine"
    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    clip_grad_norm: float = 1.0
    # Per-module LR multipliers: {parameter-name substring: scale}. A matching
    # parameter trains at ``scale * <scheduled lr>``, so the warmup/decay shape
    # is shared and only the magnitude differs. Empty = one group at peak_lr
    lr_scales: dict[str, float] = Field(default_factory=dict)

    # Runtime knobs.
    mixed_precision: str = "bf16"        # accelerate: "no"|"fp16"|"bf16"
    # Hold every TRAINABLE parameter in fp32 (frozen ones keep the model's bf16)
    trainable_params_fp32: bool = True
    gradient_checkpointing: bool = True
    fused_adamw: bool = False  # torch.optim.AdamW(fused=True); CUDA params only
    # NCCL collective timeout; must outlast the slowest rank-0 checkpoint save.
    nccl_timeout_minutes: int = 60
    # DDP only: let the reducer tolerate trainable parameters that receive no
    # gradient in a step. Costs an autograd-graph walk per step.
    ddp_find_unused_parameters: bool = False
    # Effective batch = batch_size * gradient_accumulation_steps * world_size.
    gradient_accumulation_steps: int = 1
    save_interval: int = 1000
    checkpoint_base_dir: str = "./checkpoints"
    # Background-copy each finished <step>/ to <mirror>/<name>/<run>/. None = off.
    checkpoint_mirror_dir: Optional[str] = os.environ.get("ZSIGHT_CHECKPOINT_MIRROR_DIR")
    resume: bool = False

    # Validation: every `validation_interval` steps (0 disables), run val set
    validation_interval: int = 0
    val_num_batches: Optional[int] = None
    # Also run the val pass once on the INITIAL weights of a fresh run (logged at
    # step 0, before the first optimizer step) so val/* starts at the init_from
    # checkpoint's held-out loss; a resumed run skips it. Needs validation_interval.
    validate_at_start: bool = False

    # Weight EMA of every TRAINABLE parameter, updated once per optimizer step
    # (None = off; base Accelerate loop only).
    # The averaged weights are what ``model.safetensors`` holds, i.e. what serving,
    # eval and a later ``init_from`` load, and what ``val/*`` is measured on; the
    # live weights keep training and are saved next to them as
    # ``model_raw.safetensors`` for resume (``val_raw/*`` tracks them). Effective
    # window ~ 1/(1-decay) optimizer steps, with a (1+n)/(10+n) warm-up so a short
    # run is not dominated by its init: 0.999 ~ 1k steps.
    ema_decay: Optional[float] = None

    # Checkpoint keep-policy: keep the latest `save_total_limit`
    # checkpoints, plus any whose step is a multiple of `keep_period` (None disables
    # the period rule). Older checkpoints are pruned in `_save`.
    save_total_limit: int = 5
    keep_period: Optional[int] = 5000

    model_config = _STRICT

    @model_validator(mode="after")
    def _check_ema(self) -> "TrainConfig":
        if self.ema_decay is not None:
            if not 0.0 < self.ema_decay < 1.0:
                raise ValueError(f"train.ema_decay must be in (0, 1), got {self.ema_decay}")
        return self

    @model_validator(mode="after")
    def _check_validate_at_start(self) -> "TrainConfig":
        if self.validate_at_start and not self.validation_interval:
            raise ValueError(
                "train.validate_at_start needs train.validation_interval > 0 "
                "(the periodic val pass it precedes)."
            )
        return self


class ModelConfig(BaseModel):
    """Base class for all model configs. Model-specific configs subclass this.
    """

    model_config = _STRICT


class LaunchConfig(BaseModel):
    """Top-level experiment config — ties together model, data, and training."""

    name: str  # model name, e.g. "z_sight"
    exp_name: str  # unique experiment identifier
    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    output_dir: Optional[str] = None
    resume_from: Optional[str] = None
    # Stage chaining: warm-start the model WEIGHTS from a previous run's checkpoint
    # (a run dir -> its latest step, or a specific step dir). Weights-only and
    # strict=False: optimizer, LR schedule, and the step counter start fresh, and
    # keys absent from the checkpoint (e.g. the action/vision experts when chaining
    # a "fast" pretrain into a "flow_fast" midtrain) keep their build-time init.
    # Applied only when the run itself is FRESH — a crash-relaunch with
    # train.resume=True that finds this run's own checkpoint resumes it and skips
    # init_from, so the flag is safe to leave in the launch command.
    init_from: Optional[str] = None
    # Exact continuation: with train.resume + resume_from, the run dir's latest step
    # must be this one, unless later steps were written by this same continuation
    # (crash relaunch). Enforced by the trainer only when extra["strict_sim_resume"].
    resume_step: Optional[int] = None
    extra: dict[str, Any] = Field(default_factory=dict)

    model_config = _STRICT
