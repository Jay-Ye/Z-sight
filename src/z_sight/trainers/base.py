"""Shared Accelerate training loop.

`Trainer.build()` resolves the model via the registry, builds the
model + processor + wrapper (applying freeze flags), builds the 
datamodule loader, and constructs an AdamW optimizer over
the wrapper's trainable parameters.

`Trainer.train()` runs the Accelerate loop: per-step warmup/cosine LR,
`wrapper.compute_loss(batch)`, `acc.backward`, grad-clip, optimizer step,
periodic checkpointing, and resume.

Model-specific behaviour (freeze filter, loss combination, EMA) lives in
the wrapper.

IterableDataset note: the ``ShardedMixtureDataset`` is an *infinite*
``IterableDataset``. We deliberately do NOT pass the loader through
``Accelerator.prepare`` (which can wrap/split it oddly); only ``(model, optim)``
are prepared, and we iterate the raw loader ourselves. Batch device movement
is handled inside the wrapper's ``compute_loss`` (it moves the ``Observation``
to the model's device).
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import safetensors.torch
import torch
from accelerate import Accelerator

from z_sight.config.registry import get_baseline
from z_sight.models.base import SupportsVisionEMA

_VAL_SEED = 1234
# Hard stop per validation pass: a split this large (or a non-v3 val loader, which
# never terminates) must not silently stall the training loop.
_VAL_MAX_BATCHES = 2000


def lr_at(step: int, tc) -> float:
    """
    Warmup: linear from ``peak_lr / (warmup_steps + 1)`` to ``peak_lr`` over
    ``warmup_steps``. Then either cosine decay to ``decay_lr`` over
    ``decay_steps - warmup_steps``, or a constant hold at ``peak_lr``.
    """
    if step < tc.warmup_steps:
        init = tc.peak_lr / (tc.warmup_steps + 1)
        return init + (tc.peak_lr - init) * step / max(1, tc.warmup_steps)
    if getattr(tc, "lr_schedule", "cosine") == "constant":
        return tc.peak_lr
    progress = min(1.0, (step - tc.warmup_steps) / max(1, tc.decay_steps - tc.warmup_steps))
    return tc.decay_lr + (tc.peak_lr - tc.decay_lr) * 0.5 * (1 + math.cos(math.pi * progress))


# The mirror is an off-site copy for serving/eval, not a resume point: optimizer state and the
# raw (pre-EMA) weights stay in the primary run dir only. They were 60% of a 14 TB spool.
MIRROR_FILES = ("model.safetensors", "metadata.pt", "norm_stats.pt")


def _mirror_step(src_run: Path, dst_run: Path, step: int) -> None:
    """Copy the inference files of ``src_run/<step>`` + run-level files to ``dst_run``; write
    the ``<step>/.complete`` {name: size} manifest last. Never raises."""
    t0 = time.time()
    try:
        src, dst = src_run / str(step), dst_run / str(step)
        if not src.is_dir():
            raise FileNotFoundError(src)
        dst.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for f in sorted(src / name for name in MIRROR_FILES if (src / name).is_file()):
            shutil.copyfile(f, dst / f.name)
            manifest[f.name] = f.stat().st_size
        (dst / ".complete").write_text(json.dumps(manifest, indent=1))
        for name in ("wandb_id.txt", "argv.txt"):
            if (src_run / name).is_file():
                shutil.copyfile(src_run / name, dst_run / name)
        gb = sum(manifest.values()) / 1e9
        print(f"mirrored step {step} -> {dst} ({gb:.1f} GB, {time.time() - t0:.0f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"mirror of step {step} FAILED: {type(e).__name__}: {e}", flush=True)


def _rss_gb() -> float:
    """Current resident set size of this process in GB."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 1e9


class _GcPauses:
    """Longest gen-2 GC pause since the last ``pop()`` (per process)."""

    def __init__(self) -> None:
        self._t0 = 0.0
        self.max_pause = 0.0
        gc.callbacks.append(self._cb)

    def _cb(self, phase: str, info: dict) -> None:
        if info.get("generation") != 2:
            return
        if phase == "start":
            self._t0 = time.perf_counter()
        else:
            self.max_pause = max(self.max_pause, time.perf_counter() - self._t0)

    def pop(self) -> float:
        v, self.max_pause = self.max_pause, 0.0
        return v


def _new_wandb_id() -> str:
    """Fresh 8-char [a-z0-9] wandb run id, independent of the wandb version.

    ``wandb.util.generate_id`` was removed in newer wandb (it moved to
    ``wandb.sdk.lib.runid``), and venv-z_sight installs wandb unpinned — so prefer
    wandb's own generator where it exists and otherwise draw from the same
    alphabet/length ourselves. Generated on rank 0 only and broadcast.
    """
    try:
        from wandb.sdk.lib.runid import generate_id

        return generate_id()
    except ImportError:
        pass
    import wandb

    if hasattr(wandb.util, "generate_id"):
        return wandb.util.generate_id()
    import secrets
    import string

    return "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))


def _fmt_eta(seconds: float) -> str:
    """Compact ``HhMMm`` / ``MmSSs`` / ``Ss`` duration for the training log."""
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class _StepTimer:
    """EMA step-rate tracker for throughput + ETA in the training log.

    ``tick`` is called once per logged step; it measures wall-clock per
    optimizer step (smoothed) so the rate stays stable across logging gaps and
    survives a mid-run resume (``start_step`` seeds the counter).
    """

    def __init__(self, total: int, start_step: int) -> None:
        self.total = total
        self._ema: "float | None" = None
        self._last_t = time.perf_counter()
        self._last_step = start_step

    def tick(self, step: int) -> None:
        now = time.perf_counter()
        ds = step - self._last_step
        if ds > 0:
            per = (now - self._last_t) / ds
            self._ema = per if self._ema is None else 0.9 * self._ema + 0.1 * per
        self._last_t = now
        self._last_step = step

    def rate(self) -> float:
        return 1.0 / self._ema if self._ema else float("nan")

    def eta(self, step: int) -> float:
        if not self._ema:
            return float("inf")
        return self._ema * max(0, self.total - step)


class _ProgressReporter:
    """Rank-0 training progress with a live bar on a terminal, clean lines on a pipe.

    On a TTY it drives a ``tqdm`` bar (percentage, ``it/s``, ETA, live metric
    postfix). When stdout is redirected (log file / ``nohup``)
    a ``\\r`` bar just floods the log, so it falls back to a periodic
    structured line that stays grep-able. ``rate()`` is always available (from an
    internal EMA timer) so the wandb ``it_per_s`` series is identical in both modes.
    """

    def __init__(self, total: int, start_step: int, *, enabled: bool) -> None:
        self.enabled = enabled
        self.total = total
        self._timer = _StepTimer(total, start_step)
        self._bar = None
        if not enabled:
            return
        # A bar belongs on the terminal; in a pipe it would mangle the log.
        if sys.stderr.isatty():
            try:
                from tqdm.auto import tqdm

                self._bar = tqdm(
                    total=total, initial=start_step, dynamic_ncols=True,
                    smoothing=0.1, unit="step", desc="train",
                )
            except Exception:
                self._bar = None  # tqdm missing -> structured-line fallback

    def advance(self) -> None:
        """Move the bar one optimizer step (no-op in pipe/non-rank-0 mode)."""
        if self._bar is not None:
            self._bar.update(1)

    def log(self, step: int, metrics: "dict[str, float]", lr: float) -> float:
        """Emit metrics at a logging step. Returns the current it/s for wandb."""
        self._timer.tick(step)
        if not self.enabled:
            return self._timer.rate()
        if self._bar is not None:
            post = {k: f"{v:.4f}" for k, v in metrics.items()}
            post["lr"] = f"{lr:.2e}"
            self._bar.set_postfix(post, refresh=True)
        else:
            parts = " ".join(f"{k} {v:.4f}" for k, v in metrics.items())
            pct = 100.0 * step / max(1, self.total)
            print(
                f"step {step}/{self.total} ({pct:.1f}%) {parts} lr {lr:.2e} | "
                f"{self._timer.rate():.2f} it/s ETA {_fmt_eta(self._timer.eta(step))}",
                flush=True,
            )
        return self._timer.rate()

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


def enable_perf_flags() -> None:
    """Enable TF32 (matmul + cuDNN conv) + cuDNN autotuning — standard A100/H100
    training speedups, numerically safe under bf16/TF32 training. Applied
    unconditionally (no-op on non-Ampere GPUs / CPU). Effective per-op, so calling
    it inside the loop setup is fine (unlike PYTORCH_CUDA_ALLOC_CONF, which must be
    set at process start — see scripts/train.py)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def promote_trainable_to_fp32(model: torch.nn.Module) -> tuple[int, int]:
    """Hold every trainable parameter in fp32; leave frozen ones as they are.

    Returns ``(elements promoted, frozen reduced-precision elements left alone)``.
    """
    promoted = kept = 0
    for p in model.parameters():
        if not p.is_floating_point() or p.dtype == torch.float32:
            continue
        if p.requires_grad:
            p.data = p.data.float()
            promoted += p.numel()
        else:
            kept += p.numel()
    return promoted, kept


def _explain_shape_mismatch(model, checkpoint: Path) -> str:
    """Name the tensors whose shapes differ, before safetensors' opaque size error.

    A vocab-row difference means the checkpoint's FAST action-token block was not
    reserved in this build (``model.reserve_fast_tokens`` for pure-flow runs).
    """
    from safetensors import safe_open

    have = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    bad = []
    with safe_open(str(checkpoint), framework="pt") as f:
        for k in f.keys():
            want = tuple(f.get_slice(k).get_shape())
            if k in have and have[k] != want:
                bad.append((k, want, have[k]))
    if not bad:
        return ""
    lines = [f"  {k}: checkpoint {w} vs model {h}" for k, w, h in bad[:6]]
    hint = ""
    if any(w[0] != h[0] for _, w, h in bad if len(w) == 2):
        hint = ("\nVocabulary rows differ: a FAST-lineage checkpoint reserves an action-token "
                "block in the embedding and lm_head. Set model.reserve_fast_tokens=True (and keep "
                "the same model.fast_tokenizer_path) when warm-starting a pure-flow run from one.")
    return (f"{len(bad)} tensor(s) in {checkpoint} do not match this model:\n"
            + "\n".join(lines) + ("\n  ..." if len(bad) > 6 else "") + hint)


class _WeightEMA:
    """Exponential moving average of the trainable parameters (``train.ema_decay``).

    One fp32 shadow per trainable parameter, on the parameter's device (trainable
    params are already fp32 masters under ``trainable_params_fp32``; the shadow must
    be fp32 regardless because ``1 - decay`` is below bf16 resolution). ``update``
    runs once per OPTIMIZER step, after ``optim.step``. ``swapped_in`` points the
    parameters at the shadows for the duration (no copy; validation and the
    ``model.safetensors`` export use it) and restores the live weights after.

    Decay warm-up: the shadow starts as a copy of the initial weights, so the
    effective decay is ``min(decay, (1 + n) / (10 + n))`` at update ``n`` (timm
    ModelEmaV3 style) -- otherwise the first ~1/(1-decay) steps of the export would
    be dominated by the init, incl. any fresh-init projections of a warm start.

    Base Accelerate loop only: under DDP every rank holds an identical shadow
    (identical params + deterministic update).
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = decay
        self.num_updates = 0
        # named_parameters() de-duplicates tied weights (e.g. lm_head <-> embed_tokens):
        # one shadow per storage, so a swap updates every alias at once.
        self.names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.names.append(name)
                self.params.append(p)
        if not self.params:
            raise ValueError("weight EMA: the model has no trainable parameters")
        self.shadows = [p.detach().clone().float() for p in self.params]

    @torch.no_grad()
    def update(self) -> float:
        """One EMA step from the live weights; returns the decay actually used."""
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        src = [p.detach() if p.dtype == torch.float32 else p.detach().float() for p in self.params]
        torch._foreach_mul_(self.shadows, d)
        torch._foreach_add_(self.shadows, src, alpha=1.0 - d)
        return d

    @torch.no_grad()
    def copy_from_model(self) -> None:
        """shadow := live weights (resume: after loading the averaged export)."""
        for s, p in zip(self.shadows, self.params):
            s.copy_(p.detach())

    @contextmanager
    def swapped_in(self):
        """Temporarily make the averaged weights the model's weights.

        Swaps ``.data`` pointers, so nothing is copied and the live weights are
        restored exactly on exit. Callers must not run a training forward/backward
        inside: the DDP reducer and the optimizer keep the Parameter objects, which
        are untouched, but a gradient step taken here would land on the shadow.
        """
        live = [p.data for p in self.params]
        for p, s in zip(self.params, self.shadows):
            p.data = s if p.dtype == s.dtype else s.to(p.dtype)
        try:
            yield
        finally:
            for p, raw in zip(self.params, live):
                p.data = raw


class _MetricAccumulator:
    """Detached batch means, averaged across ranks and the current microbatch window."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._sums: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}

    def update(self, metrics: dict) -> None:
        for key, value in metrics.items():
            if torch.is_tensor(value):
                value = value.detach().float().mean().to(device=self.device, dtype=torch.float64)
                self._sums[key] = self._sums.get(key, 0) + value
                self._counts[key] = self._counts.get(key, 0) + 1

    def reduce(self) -> dict[str, float]:
        """Collective on every rank, including empty ranks; consume/reset the window."""
        import torch.distributed as dist

        sums, counts = self._sums, self._counts
        self._sums, self._counts = {}, {}
        distributed = dist.is_available() and dist.is_initialized()
        keys = sorted(sums)
        if distributed:
            rank_keys = [None] * dist.get_world_size()
            dist.all_gather_object(rank_keys, keys)
            keys = sorted({key for group in rank_keys for key in group})
        if not keys:
            return {}
        zero = torch.zeros((), device=self.device, dtype=torch.float64)
        totals = torch.stack((
            torch.stack([sums.get(key, zero) for key in keys]),
            torch.tensor([counts.get(key, 0) for key in keys], device=self.device, dtype=torch.float64),
        ), dim=1)
        if distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        return {key: total / count for key, (total, count) in zip(keys, totals.cpu().tolist())}


class Trainer:
    """Shared Accelerate training loop. Model-specific behaviour lives in the wrapper."""

    def __init__(self, launch_cfg) -> None:
        self.cfg = launch_cfg
        self.tc = launch_cfg.train
        # Weight EMA of the trainable parameters (``train.ema_decay``); built in
        # ``train()`` once the weights to average are final (init_from / resume).
        self._ema: "_WeightEMA | None" = None

    # ------------------------------------------------------------------ #
    # build                                                               #
    # ------------------------------------------------------------------ #

    def build(self) -> "Trainer":
        # Reproduce fresh parameter initialization across launches and ranks.
        torch.manual_seed(self.tc.seed)
        spec = get_baseline(self.cfg.name)
        self.model_nn = spec.build_model(self.cfg.model)
        self.processor = spec.build_processor(self.cfg.model, self.cfg.data)
        self.wrapper = spec.wrapper_cls(self.model_nn, self.processor, self.tc)
        self.wrapper.apply_freeze()
        if self.tc.trainable_params_fp32:
            promoted, kept = promote_trainable_to_fp32(self.model_nn)
            print(
                f"fp32 master weights: {promoted / 1e6:.0f}M trainable params promoted to fp32, "
                f"{kept / 1e6:.0f}M frozen params kept in reduced precision",
                flush=True,
            )
        self.wrapper.set_gradient_checkpointing(self.tc.gradient_checkpointing)
        # Vision-encoder EMA teacher (vision-expert pretrain): created here
        # because it depends on the freeze flags + must follow apply_freeze and
        # precede _maybe_resume. (Vision-expert weight init lives in build_model.)
        # Optional capability — only SupportsVisionEMA wrappers have it.
        if isinstance(self.wrapper, SupportsVisionEMA):
            self.wrapper.setup_vision_ema()

        entries = self.cfg.data.datasets
        if not entries:
            raise ValueError("data.datasets must contain at least one DatasetEntry.")
        entries = self._localize_entries(entries)
        backends = {e.backend for e in entries}
        if backends == {"lerobot"}:
            from z_sight.data.datamodule import build_lerobot_mix_dataloader

            def _lr_loader(ents, training):
                return build_lerobot_mix_dataloader(
                    entries=ents, processor=self.processor,
                    batch_size=self.tc.batch_size,
                    num_workers=self.cfg.data.num_workers,
                    prefetch_factor=self.cfg.data.prefetch_factor,
                    shard_size=self.cfg.data.shard_size,
                    video_backend=self.cfg.data.video_backend,
                    allow_padding=self.cfg.data.allow_padding,
                    seed=self.tc.seed, training=training,
                )

            self.loader = _lr_loader(entries, True)
            self.val_loader = (
                _lr_loader(self.cfg.data.val_datasets, False)
                if self.cfg.data.val_datasets else None
            )
        elif backends == {"lerobot_v3"}:
            from z_sight.data.datamodule import build_lerobot_v3_dataloader

            def _lr3_loader(ents, seed, training, exhaustive=False):
                # The val holdout has proportionally fewer shards than train, and the
                # mixture requires shards_per_epoch >= world_size * num_workers.
                workers = self.cfg.data.num_workers
                if not training and self.cfg.data.val_num_workers is not None:
                    workers = self.cfg.data.val_num_workers
                return build_lerobot_v3_dataloader(
                    entries=ents, processor=self.processor,
                    batch_size=self.tc.batch_size,
                    num_workers=workers,
                    prefetch_factor=self.cfg.data.prefetch_factor,
                    video_backend=self.cfg.data.video_backend,
                    seed=seed,
                    shard_size=self.cfg.data.shard_size,
                    training=training,
                    exhaustive=exhaustive,
                    shard_sampling_rate=self.cfg.data.shard_sampling_rate,
                    discard_bad_trajectories=self.cfg.data.discard_bad_trajectories,
                    require_valid_actions=self.cfg.data.require_valid_actions,
                    val_fraction=self.cfg.data.val_fraction,
                    val_split_seed=self.cfg.data.val_split_seed,
                    task_sample_power=self.cfg.data.task_sample_power,
                )

            # Two mutually exclusive ways to get a val loader (enforced in
            # DataConfig): an explicit `val_datasets` list, or an episode-level
            # holdout of the SAME `datasets` entries via `val_fraction`.
            # Val first: each mixture pushes its merged stats into the shared
            # processor, so the train mixture must be constructed LAST (train
            # statistics win for normalization).
            if self.cfg.data.val_datasets:
                self.val_loader = _lr3_loader(
                    self.cfg.data.val_datasets, self.tc.seed + 1, training=False,
                    exhaustive=True,
                )
            elif self.cfg.data.val_fraction > 0.0:
                self.val_loader = _lr3_loader(
                    entries, self.tc.seed + 1, training=False,
                    exhaustive=True,
                )
            else:
                self.val_loader = None
            self.loader = _lr3_loader(entries, self.tc.seed, training=True)
        else:
            raise ValueError(
                f"A run must be all-lerobot or all-lerobot_v3; "
                f"got mixed backends {backends}. "
                f"Cross-source single-run mixing is not supported yet."
            )

        params = self._build_param_groups()
        self.optim = torch.optim.AdamW(
            params,
            lr=self.tc.peak_lr,
            betas=(self.tc.b1, self.tc.b2),
            eps=self.tc.eps,
            weight_decay=self.tc.weight_decay,
            fused=self.tc.fused_adamw or None,
        )
        return self

    def _localize_entries(self, entries):
        """Node-local copy of the mix when ``data.local_cache`` is set (every rank calls
        it; one copy per node, flock-serialized). The config keeps source paths."""
        if self.cfg.data.local_cache is None:
            return entries
        from z_sight.data.local_cache import localize_entries

        return localize_entries(entries, self.cfg.data.local_cache)

    def _build_param_groups(self) -> list:
        """Trainable params, split into LR-scaled groups per ``TrainConfig.lr_scales``.

        Returns a plain parameter list when no scales are configured, so the
        no-scaling path stays byte-for-byte what it was. Each group carries its
        ``lr_scale``; the schedule multiplies by it every step (see ``lr_at``
        call sites) rather than assigning one LR to every group.
        """
        named = list(self.wrapper.trainable_named_parameters())
        scales = dict(self.tc.lr_scales)
        if not scales:
            return [p for _, p in named]

        buckets: dict[float, list] = {}
        hits: dict[str, int] = {pat: 0 for pat in scales}
        for name, p in named:
            scale = 1.0
            for pattern, s in scales.items():  # first match wins
                if pattern in name:
                    scale, hits[pattern] = float(s), hits[pattern] + 1
                    break
            buckets.setdefault(scale, []).append(p)

        # A pattern that matches nothing is almost always a typo'd module path,
        # and it fails silently as "trains at full LR" — exactly the mistake
        # that is invisible until the run is finished.
        unmatched = [pat for pat, n in hits.items() if n == 0]
        if unmatched:
            raise ValueError(
                f"train.lr_scales pattern(s) matched no trainable parameter: {unmatched}. "
                f"Check the module path against the model's parameter names "
                f"(e.g. '.prefix.model.visual.'), and note that a frozen "
                f"module has no trainable parameters to scale."
            )
        for pattern, n in hits.items():
            print(f"lr_scales: {n} params match {pattern!r} -> lr x{scales[pattern]:g}")
        groups = []
        for scale, ps in sorted(buckets.items(), reverse=True):
            groups.append({"params": ps, "lr": self.tc.peak_lr * scale, "lr_scale": scale})
        return groups

    # ------------------------------------------------------------------ #
    # train                                                               #
    # ------------------------------------------------------------------ #

    def _ddp_kwargs(self):
        """DistributedDataParallel options from ``TrainConfig`` (multi-GPU only)."""
        from accelerate.utils import DistributedDataParallelKwargs

        return DistributedDataParallelKwargs(
            find_unused_parameters=self.tc.ddp_find_unused_parameters,
            gradient_as_bucket_view=True,
        )

    def _pg_kwargs(self):
        """NCCL collective timeout (``train.nccl_timeout_minutes``)."""
        from datetime import timedelta

        from accelerate.utils import InitProcessGroupKwargs

        return InitProcessGroupKwargs(timeout=timedelta(minutes=self.tc.nccl_timeout_minutes))

    def train(self) -> list[float]:
        import numpy as np
        torch.manual_seed(self.tc.seed)
        np.random.seed(self.tc.seed)
        enable_perf_flags()
        acc = Accelerator(
            mixed_precision=self.tc.mixed_precision,
            gradient_accumulation_steps=self.tc.gradient_accumulation_steps,
            kwargs_handlers=[self._ddp_kwargs(), self._pg_kwargs()],
        )
        # Independent noise/dropout streams; the data schedule retains its shared seed.
        torch.manual_seed(self.tc.seed + acc.process_index)
        global_batch = self.tc.batch_size * self.tc.gradient_accumulation_steps * acc.num_processes
        if acc.is_main_process:
            print(f"Effective batch size: {self.tc.batch_size} x {acc.num_processes} ranks "
                  f"x {self.tc.gradient_accumulation_steps} accumulation = {global_batch}", flush=True)

        # Prepare only (model, optim). The loader is an infinite IterableDataset;
        # we iterate it raw and let the wrapper move each batch to the device.
        model, optim = acc.prepare(self.model_nn, self.optim)
        self.wrapper.model = acc.unwrap_model(model)
        self.wrapper.forward_model = model

        # Vision EMA is not passed through acc.prepare; move it onto the
        # accelerator device so its update() reads/writes match the live modules.
        if self.wrapper.vision_ema is not None:
            self.wrapper.vision_ema.to(acc.device)

        # Resolve the run dir / wandb id / resume decision on rank 0 and broadcast
        run_dir, wandb_id, resumed = self._resolve_run(acc)

        run = None
        if acc.is_main_process and self.cfg.wandb.enabled:
            import wandb
            w = self.cfg.wandb
            run = wandb.init(
                project=w.project,
                name=run_dir.name,  # exp_name-<ts>, consistent with the run dir
                entity=w.entity,
                group=w.group,
                id=wandb_id,  # persisted per-run -> the SAME wandb run resumes
                resume="allow",
                config=json.loads(self.cfg.model_dump_json()),
            )

        if acc.is_main_process:  # reproducibility: persist the launch command
            argv = self.cfg.extra.get("argv")
            if argv is not None:
                (run_dir / "argv.txt").write_text(" ".join(map(str, argv)) + "\n")

        if self.cfg.init_from and not resumed:
            self._init_from_checkpoint(acc, model)
        if self.tc.ema_decay is not None:
            # Shadow := the weights as of now (fresh build or init_from); a resume
            # below replaces it with the checkpoint's averaged weights.
            self._ema = _WeightEMA(acc.unwrap_model(model), self.tc.ema_decay)
            if acc.is_main_process:
                n = sum(s.numel() for s in self._ema.shadows)
                print(f"weight EMA: decay {self.tc.ema_decay:g} over {len(self._ema.params)} "
                      f"trainable tensors ({n / 1e6:.0f}M params, fp32 shadow)", flush=True)
        step = self._maybe_resume(acc, model, optim, run_dir) if self.tc.resume else 0
        self._advance_data_stream(step)

        model.train()
        losses: list[float] = []
        reporter = _ProgressReporter(
            self.tc.num_train_steps, step, enabled=acc.is_main_process
        )
        it = iter(self.loader)
        rt_every = self.cfg.logging.rank_timing_interval
        gc_pauses = _GcPauses() if rt_every else None
        # Setup-time objects (dataset meta, model, optimizer) live for the whole run;
        # freezing them keeps gen-2 collections from re-scanning them every few steps.
        gc.collect()
        gc.freeze()
        last_saved = -1
        train_metrics = _MetricAccumulator(acc.device)
        self._maybe_validate_at_start(acc, step, run)
        while step < self.tc.num_train_steps:
            timed = bool(rt_every) and step % rt_every == 0
            log_step = step % self.cfg.logging.log_interval == 0
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(self.loader)
                batch = next(it)
            t_data = time.perf_counter() - t0

            with acc.accumulate(model):
                for pg in optim.param_groups:
                    pg["lr"] = lr_at(step, self.tc) * pg.get("lr_scale", 1.0)
                t1 = time.perf_counter()
                out = self.wrapper.compute_loss(batch)
                loss = out["loss"]
                if log_step:
                    train_metrics.update(out)
                if timed:
                    torch.cuda.synchronize()
                t_fwd = time.perf_counter() - t1
                t2 = time.perf_counter()
                acc.backward(loss)
                grad_norm = (
                    acc.clip_grad_norm_(model.parameters(), self.tc.clip_grad_norm)
                    if acc.sync_gradients else None
                )
                optim.step()
                optim.zero_grad(set_to_none=True)
                if timed:
                    torch.cuda.synchronize()
                t_bwd = time.perf_counter() - t2

            # Mid-accumulation micro-step: don't advance the optimizer-step counter.
            if not acc.sync_gradients:
                continue

            if isinstance(self.wrapper, SupportsVisionEMA) and self.wrapper.vision_ema is not None:
                self.wrapper.vision_ema_update()
            if self._ema is not None:
                self._ema.update()  # once per optimizer step, after optim.step

            losses.append(float(loss.detach().cpu()))
            reporter.advance()
            timing = self._gather_rank_timing(acc, t_data, t_fwd, t_bwd, gc_pauses.pop()) if timed else None
            # All ranks reduce the full update window; only rank 0 emits the log.
            if log_step:
                logs = train_metrics.reduce()
            if acc.is_main_process and log_step:
                lr = optim.param_groups[0]["lr"]
                if grad_norm is not None:
                    logs["grad_norm"] = float(grad_norm)
                logs["it_per_s"] = reporter.log(step, logs, lr)
                logs["learning_rate"] = lr
                if timing:
                    logs.update(timing)
                if run is not None:
                    run.log(logs, step=step)

            step += 1

            if self.tc.validation_interval and step % self.tc.validation_interval == 0:
                self._validate(acc, step, run)

            if acc.is_main_process and step % self.tc.save_interval == 0:
                self._save(acc, model, optim, step, run_dir)
                last_saved = step

        reporter.close()
        if acc.is_main_process:
            if step != last_saved:
                self._save(acc, model, optim, step, run_dir)
            self._join_mirror()
        if run is not None:
            run.finish()
        return losses

    # ------------------------------------------------------------------ #
    # validation                                                          #
    # ------------------------------------------------------------------ #

    def _maybe_validate_at_start(self, acc, step: int, run) -> bool:
        """``train.validate_at_start``: one val pass on the initial weights of a FRESH
        run, logged at step 0 before the first optimizer step. A resumed run (step > 0)
        already has that point from its first segment."""
        if not self.tc.validate_at_start or step != 0:
            return False
        self._validate(acc, step, run)
        return True

    def _validate(self, acc, step: int, run) -> None:
        """Evaluate up to the cap; log global batch means under ``val/*``.

        With a weight EMA, ``val/*`` is measured on the AVERAGED weights (what
        ``model.safetensors`` holds and serving loads) and ``val_raw/*`` on the live
        training weights -- same batches, same per-batch RNG. No-op if no
        validation loader was built (``data.val_datasets`` unset).
        """
        if self.val_loader is None:
            return
        if self._ema is None:
            logs = {f"val/{k}": v for k, v in self._val_pass(acc).items()}
        else:
            with self._ema.swapped_in():
                logs = {f"val/{k}": v for k, v in self._val_pass(acc).items()}
            logs.update({f"val_raw/{k}": v for k, v in self._val_pass(acc).items()})
        if not logs:
            return
        if acc.is_main_process:
            parts = " ".join(f"{k} {logs[k]:.4f}" for k in sorted(logs))
            print(f"[val] step {step} {parts}", flush=True)
            if run is not None:
                run.log(logs, step=step)

    def _val_pass(self, acc) -> dict[str, float]:
        """One pass over the val loader with the CURRENT weights -> global means."""
        was_training = self.wrapper.model.training
        self.wrapper.model.eval()
        metrics = _MetricAccumulator(acc.device)
        try:
            with torch.no_grad(), self._forward_unwrapped():
                for i, batch in enumerate(self._val_batches()):
                    with self._val_rng(i, acc):
                        out = self.wrapper.compute_loss(batch)
                    metrics.update(out)
        finally:
            self.wrapper.model.train(was_training)
        # Uneven (even empty) ranks finish all local forwards before any collective.
        return metrics.reduce()

    def _val_batches(self):
        cap = self.tc.val_num_batches
        for i, batch in enumerate(self.val_loader):
            if cap is not None and i >= cap:
                print(f"[val] pass truncated at val_num_batches={cap}", flush=True)
                return
            if i >= _VAL_MAX_BATCHES:
                raise RuntimeError(
                    f"validation exceeded {_VAL_MAX_BATCHES} batches without exhausting "
                    "the loader — the val split is too large for in-loop validation, or "
                    "the loader does not terminate (only the lerobot_v3 backend supports "
                    "exhaustive validation). Shrink val_fraction/val_datasets or set "
                    "train.val_num_batches as a cap."
                )
            yield batch

    @contextmanager
    def _forward_unwrapped(self):
        """Route the wrapper's forward through the bare module for the duration.

        Validation runs per rank over uneven batch counts with no collectives; a
        DDP forward would broadcast buffers on some ranks and not others and hang.
        """
        prev = self.wrapper.forward_model
        self.wrapper.forward_model = self.wrapper.model
        try:
            yield
        finally:
            self.wrapper.forward_model = prev

    @contextmanager
    def _val_rng(self, i: int, acc):
        devices = [acc.device] if acc.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(_VAL_SEED + i)
            if acc.device.type == "cuda":
                torch.cuda.manual_seed_all(_VAL_SEED + i)
            yield

    # ------------------------------------------------------------------ #
    # checkpoint                                                          #
    # ------------------------------------------------------------------ #

    def _save(self, acc, model, optim, step: int, ckpt_dir: Path) -> None:
        d = ckpt_dir / str(step)
        tmp = ckpt_dir / f"tmp_{step}"
        tmp.mkdir(parents=True, exist_ok=True)
        m = acc.unwrap_model(model)
        if self._ema is None:
            safetensors.torch.save_model(m, str(tmp / "model.safetensors"))
        else:
            # model.safetensors = the AVERAGED weights (serving / eval / init_from all
            # read it); the live training weights go to model_raw.safetensors for resume.
            with self._ema.swapped_in():
                safetensors.torch.save_model(m, str(tmp / "model.safetensors"))
            safetensors.torch.save_model(m, str(tmp / "model_raw.safetensors"))
        torch.save(optim.state_dict(), tmp / "optimizer.pt")
        torch.save(
            {
                "global_step": step,
                "timestamp": time.time(),
                "config": json.loads(self.cfg.model_dump_json()),
                "ema_num_updates": self._ema.num_updates if self._ema is not None else None,
            },
            tmp / "metadata.pt",
        )
        # Vision-encoder EMA (vision-expert pretrain), if wired.
        if self.wrapper.vision_ema is not None:
            torch.save(self.wrapper.vision_ema.state_dict(), tmp / "vision_ema.pt")
        # Norm stats — persist the processor's merged per-embodiment statistics so
        # serving can reload them (Policy.infer reuses the processor). torch.save
        # round-trips the nested {emb: {modality: {group: {stat: array}}}} losslessly.
        stats = getattr(self.processor, "statistics", None)
        if stats is not None:
            torch.save(stats, tmp / "norm_stats.pt")

        if d.exists():
            shutil.rmtree(d)
        tmp.rename(d)

        self._prune_checkpoints(ckpt_dir)
        self._mirror_checkpoint(ckpt_dir, step)

    @staticmethod
    def _gather_rank_timing(acc, t_data: float, t_fwd: float, t_bwd: float, gc_pause: float) -> dict | None:
        """All-gather per-rank step timings + process counters (collective on every
        rank); rank 0 returns the ``rank/*`` summary, others None."""
        ms = torch.cuda.memory_stats()
        hs = torch.cuda.host_memory_stats() if hasattr(torch.cuda, "host_memory_stats") else {}
        mine = (t_data, t_fwd, t_bwd, gc_pause,
                ms.get("num_alloc_retries", 0), hs.get("num_host_alloc", 0),
                hs.get("host_alloc_time.total", 0) / 1e6,  # us -> s
                _rss_gb())
        if acc.num_processes > 1:
            import torch.distributed as dist

            allv: list = [None] * acc.num_processes
            dist.all_gather_object(allv, mine)
        else:
            allv = [mine]
        if not acc.is_main_process:
            return None
        data, fwd, bwd, gcp, retries, halloc, htime, rss = (list(c) for c in zip(*allv))
        return {
            "rank/data_wait_max": max(data),
            "rank/data_wait_mean": sum(data) / len(data),
            "rank/data_wait_argmax": data.index(max(data)),
            "rank/fwd_max": max(fwd),
            "rank/fwd_min": min(fwd),
            "rank/fwd_argmax": fwd.index(max(fwd)),
            "rank/bwd_max": max(bwd),
            "rank/bwd_min": min(bwd),
            "rank/gc2_pause_max": max(gcp),
            "rank/cuda_alloc_retries_max": max(retries),
            "rank/host_alloc_count_max": max(halloc),
            "rank/host_alloc_time_max_s": max(htime),
            "rank/rss_gb_max": max(rss),
            "rank/rss_gb_min": min(rss),
        }

    # ---- checkpoint mirror (background copy of a finished step) ---------- #
    _mirror_thread: threading.Thread | None = None

    def _mirror_checkpoint(self, run_dir: Path, step: int) -> None:
        """Background-copy ``run_dir/<step>`` to ``<mirror>/<name>/<run_dir.name>/``.
        Main process only; no-op unless ``train.checkpoint_mirror_dir`` is set."""
        if not self.tc.checkpoint_mirror_dir:
            return
        self._join_mirror()
        dst = Path(self.tc.checkpoint_mirror_dir) / self.cfg.name / run_dir.name
        self._mirror_thread = threading.Thread(
            target=_mirror_step, args=(run_dir, dst, step), name=f"mirror-{step}", daemon=True
        )
        self._mirror_thread.start()

    def _join_mirror(self) -> None:
        if self._mirror_thread is not None:
            self._mirror_thread.join()
            self._mirror_thread = None

    def _prune_checkpoints(self, ckpt_dir: Path) -> None:
        """Keep the latest ``save_total_limit`` + any step that is a multiple of
        ``keep_period``; remove the rest."""
        steps = sorted(
            int(p.name) for p in ckpt_dir.iterdir()
            if p.is_dir() and p.name.isdigit()
        )
        keep = set(steps[-self.tc.save_total_limit:]) if self.tc.save_total_limit else set(steps)
        if self.tc.keep_period:
            keep.update(s for s in steps if s % self.tc.keep_period == 0)
        for s in steps:
            if s not in keep:
                shutil.rmtree(ckpt_dir / str(s))
                print(f"pruned old checkpoint step {s}", flush=True)
        self._prune_mirror(ckpt_dir, keep)

    def _prune_mirror(self, ckpt_dir: Path, keep: set) -> None:
        """Apply the primary keep set to the mirror; only completed mirrored steps are touched."""
        if not self.tc.checkpoint_mirror_dir:
            return
        # No join: the step being copied right now has no .complete yet and is in ``keep`` anyway.
        dst_run = Path(self.tc.checkpoint_mirror_dir) / self.cfg.name / ckpt_dir.name
        if not dst_run.is_dir():
            return
        for p in dst_run.iterdir():
            if p.is_dir() and p.name.isdigit() and int(p.name) not in keep and (p / ".complete").is_file():
                shutil.rmtree(p, ignore_errors=True)
                print(f"pruned mirrored checkpoint step {p.name}", flush=True)

    @staticmethod
    def _has_checkpoint(d: Path) -> bool:
        """True if *d* contains at least one numeric step-checkpoint subdir."""
        return d.is_dir() and any(p.is_dir() and p.name.isdigit() for p in d.iterdir())

    def _resolve_run(self, acc) -> tuple[Path, str | None, bool]:
        """Decide (run_dir, wandb_id, resumed) on rank 0 and broadcast to all ranks.

        Fresh run -> ``<base>/<name>/<exp_name>-<ts>`` with ``ts`` generated HERE
        With ``--resume``: an explicit ``resume_from`` wins, else the latest
        ``<exp_name>-*`` dir that holds a valid checkpoint; if none, start fresh.
        The wandb run id is persisted in ``<run_dir>/wandb_id.txt`` and reused on
        resume so the SAME wandb run continues.
        """
        base = Path(self.tc.checkpoint_base_dir) / self.cfg.name

        # An explicit path is a required continuation, never a hint for the
        # implicit latest-run search. Rank 0 validates the shared path and
        # broadcasts any failure so other ranks do not hang in the subsequent
        # run-directory broadcast when the requested checkpoint is absent.
        if self.tc.resume and self.cfg.resume_from:
            resume_error: list = [None]
            if acc.is_main_process:
                cand = Path(self.cfg.resume_from)
                try:
                    if not self._has_checkpoint(cand):
                        resume_error[0] = (
                            f"Explicit resume_from {cand} must be an existing run directory "
                            "containing numeric step checkpoints; refusing to select another "
                            "run or start fresh."
                        )
                except OSError as error:
                    resume_error[0] = (
                        f"Cannot inspect explicit resume_from {cand}: "
                        f"{type(error).__name__}: {error}"
                    )
            if acc.num_processes > 1:
                from accelerate.utils import broadcast_object_list

                broadcast_object_list(resume_error, from_process=0)
            if resume_error[0] is not None:
                raise FileNotFoundError(resume_error[0])

        if self.tc.resume and self.cfg.extra.get("strict_sim_resume") and not self.cfg.resume_from:
            raise ValueError("strict_sim_resume: train.resume needs an explicit resume_from run directory")

        payload: list = [None]
        if acc.is_main_process:
            run_dir, resumed = None, False
            if self.tc.resume and self.cfg.resume_from:
                run_dir, resumed = Path(self.cfg.resume_from), True
            if run_dir is None and self.tc.resume:
                cands = sorted(
                    (p for p in base.glob(f"{self.cfg.exp_name}-*")
                     if self._has_checkpoint(p)),
                    key=lambda p: (p.name, p.stat().st_mtime),
                )
                if cands:
                    run_dir, resumed = cands[-1], True
                else:
                    print(
                        f"resume: no valid checkpoint under {base}/{self.cfg.exp_name}-* "
                        "-> starting a fresh run",
                        flush=True,
                    )
            if run_dir is None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_dir = base / f"{self.cfg.exp_name}-{ts}"
            run_dir.mkdir(parents=True, exist_ok=True)

            wandb_id = None
            if self.cfg.wandb.enabled:
                id_file = run_dir / "wandb_id.txt"
                if resumed and id_file.exists():
                    wandb_id = id_file.read_text().strip()
                else:
                    wandb_id = self.cfg.wandb.id or _new_wandb_id()
                    id_file.write_text(wandb_id + "\n")
            if resumed:
                print(f"resume: continuing run {run_dir.name} (wandb id {wandb_id})", flush=True)
            payload = [(str(run_dir), wandb_id, resumed)]

        if acc.num_processes > 1:
            from accelerate.utils import broadcast_object_list
            broadcast_object_list(payload, from_process=0)

        run_dir_s, wandb_id, resumed = payload[0]
        run_dir = Path(run_dir_s)
        run_dir.mkdir(parents=True, exist_ok=True)  # shared FS; all ranks ensure it
        return run_dir, wandb_id, resumed

    def _init_from_checkpoint(self, acc, model) -> None:
        """Weights-only warm start from a previous stage's checkpoint (``cfg.init_from``).

        Accepts a run dir (picks its latest numeric step) or a step dir holding
        ``model.safetensors``. strict=False: missing keys (e.g. the action/vision
        experts when chaining a "fast" pretrain into "flow_fast") keep their
        build-time init.

        Model-shape knowledge stays in the model package: after loading, the
        trainer calls the model's optional ``on_init_from(missing_keys)`` hook
        (duck-typed; no-op when absent) so a model can fix up modules the
        checkpoint did not cover — e.g. ZSightModel re-seeds its vision expert
        from the freshly loaded backbone instead of the HF base the build copied.
        """
        cand = Path(self.cfg.init_from)
        d = cand
        if not (d / "model.safetensors").exists():
            steps = sorted(
                (int(p.name) for p in d.iterdir() if p.is_dir() and p.name.isdigit())
            ) if d.is_dir() else []
            if steps:
                d = d / str(steps[-1])
            else:
                # Not on disk: fall back to the weights hub
                from z_sight.pretrained import resolve_pretrained

                d = Path(resolve_pretrained(str(cand)))
        m = acc.unwrap_model(model)
        ckpt = d / "model.safetensors"
        try:
            missing, unexpected = safetensors.torch.load_model(m, str(ckpt), strict=False)
        except RuntimeError as e:
            detail = _explain_shape_mismatch(m, ckpt)
            raise RuntimeError(f"init_from {ckpt} failed.\n{detail}" if detail else str(e)) from e
        hook = getattr(m, "on_init_from", None)
        notes = hook(missing) if callable(hook) else None
        if acc.is_main_process:
            print(f"init_from: loaded weights from {d}", flush=True)
            if missing:
                print(f"  init_from missing keys ({len(missing)}, keep build init): "
                      f"{sorted(missing)[:8]}{' ...' if len(missing) > 8 else ''}", flush=True)
            if unexpected:
                print(f"  init_from unexpected keys ({len(unexpected)}): "
                      f"{sorted(unexpected)[:8]}{' ...' if len(unexpected) > 8 else ''}", flush=True)
            for note in notes or ():
                print(f"  init_from: {note}", flush=True)

    def _advance_data_stream(self, step: int) -> None:
        """On resume, start the training shard stream at a fresh epoch range so the
        run does not byte-replay the deterministic schedule from epoch 0 (see
        ShardedLeRobotV3Mixture.set_stream_offset). No-op for step 0 / other backends."""
        ds = getattr(self.loader, "dataset", None)
        if step > 0 and hasattr(ds, "set_stream_offset"):
            ds.set_stream_offset(step)
            print(f"data stream: resuming at epoch offset {step} (no schedule replay)", flush=True)

    def _maybe_resume(self, acc, model, optim, ckpt_dir: Path) -> int:
        """Resume from the latest step dir in *ckpt_dir*; returns the step (0 if none).

        Loads ``load_model(model.safetensors)`` + ``optim.load_state_dict(optimizer.pt)``,
        then the vision-EMA state when present.
        """
        if not ckpt_dir.exists():
            return 0
        steps = sorted(
            int(p.name) for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()
        )
        if not steps:
            return 0
        strict_sim = bool(self.cfg.extra.get("strict_sim_resume"))
        d = self._select_strict_checkpoint(ckpt_dir, steps) if strict_sim else ckpt_dir / str(steps[-1])
        step = int(d.name)
        missing_keys, unexpected_keys = safetensors.torch.load_model(
            acc.unwrap_model(model), str(d / "model.safetensors"), strict=strict_sim
        )
        if acc.is_main_process:
            print(f"resume from step {step} ({d})", flush=True)
            if missing_keys:
                print(f"  resume missing keys ({len(missing_keys)}): {missing_keys}", flush=True)
            if unexpected_keys:
                print(f"  resume unexpected keys ({len(unexpected_keys)}): {unexpected_keys}", flush=True)
            if not missing_keys and not unexpected_keys:
                print("  resume: all keys matched", flush=True)
        if self._ema is not None:
            # model.safetensors holds the AVERAGED weights: take them as the shadow,
            # then put the live training weights (model_raw.safetensors) back.
            self._ema.copy_from_model()
            raw = d / "model_raw.safetensors"
            if raw.exists():
                safetensors.torch.load_model(acc.unwrap_model(model), str(raw), strict=False)
                meta = torch.load(d / "metadata.pt", map_location="cpu", weights_only=False)
                self._ema.num_updates = int(meta.get("ema_num_updates") or 0)
                if acc.is_main_process:
                    print(f"  resume: EMA shadow from model.safetensors, live weights from "
                          f"model_raw.safetensors ({self._ema.num_updates} EMA updates)", flush=True)
            elif acc.is_main_process:
                print("  resume: checkpoint predates weight EMA; shadow re-initialized "
                      "from its weights", flush=True)
        optim.load_state_dict(torch.load(d / "optimizer.pt", map_location="cpu"))
        ema_path = d / "vision_ema.pt"
        if (
            isinstance(self.wrapper, SupportsVisionEMA)
            and self.wrapper.vision_ema is not None
            and ema_path.exists()
        ):
            self.wrapper.vision_ema.load_state_dict(
                torch.load(ema_path, map_location="cpu", weights_only=False)
            )
            if acc.is_main_process:
                print("  resume: loaded vision_ema.pt", flush=True)
        return step

    def _select_strict_checkpoint(self, ckpt_dir: Path, steps: list[int]) -> Path:
        """Exact continuation (``extra["strict_sim_resume"]``): resume ``cfg.resume_step``.

        Later steps in the run dir are accepted only if this same continuation wrote
        them (crash relaunch); anything else would be silently overwritten, so refuse.
        The recipe (model, data mix, optimizer/schedule) must match the checkpoint.
        """
        expected = self.cfg.resume_step
        if expected is None or expected not in steps or self.tc.num_train_steps <= expected:
            raise ValueError(
                f"strict resume needs resume_step in {steps} and num_train_steps beyond it; "
                f"got resume_step={expected}, num_train_steps={self.tc.num_train_steps}"
            )
        current = json.loads(self.cfg.model_dump_json())
        d = ckpt_dir / str(steps[-1])

        def load_meta(path):
            return torch.load(path / "metadata.pt", map_location="cpu", weights_only=False)

        if steps[-1] != expected and load_meta(d)["config"] != current:
            raise ValueError(
                f"{ckpt_dir} has step {steps[-1]} after resume_step {expected} that this "
                "continuation did not write; resuming would overwrite it. Pick the latest "
                "step or move the later checkpoints out."
            )
        required = ["model.safetensors", "optimizer.pt", "metadata.pt", "norm_stats.pt"]
        if isinstance(self.wrapper, SupportsVisionEMA) and self.wrapper.vision_ema is not None:
            required.append("vision_ema.pt")
        if any(not (d / n).is_file() or (d / n).stat().st_size == 0 for n in required):
            raise FileNotFoundError(f"Incomplete checkpoint for strict resume: {d}")
        meta = load_meta(d)
        previous = meta["config"]
        if meta["global_step"] != int(d.name) or previous["model"] != current["model"]:
            raise ValueError("strict resume: step/model recipe differs from the selected checkpoint")
        if previous["data"]["datasets"] != current["data"]["datasets"]:
            raise ValueError("strict resume: data/statistics contract differs from the selected checkpoint")
        keys = ("peak_lr", "decay_lr", "decay_steps", "warmup_steps", "lr_schedule", "seed",
                "b1", "b2", "eps", "weight_decay", "clip_grad_norm", "lr_scales")
        if any(previous["train"].get(k) != current["train"].get(k) for k in keys):
            raise ValueError("strict resume: optimizer/schedule differs from the selected checkpoint")
        return d
