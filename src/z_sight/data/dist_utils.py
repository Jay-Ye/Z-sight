"""Robustly resolve the distributed ``(rank, world_size)``.

The trainer builds the dataloader in ``Trainer.build()`` BEFORE ``Accelerator()``
initializes the process group in ``train()``. At build time
``torch.distributed.is_initialized()`` is ``False``, so reading ``dist.get_rank()``
there wrongly returns rank 0 / world 1 — and every rank would then load the SAME
data (no sharding). ``torchrun`` / ``accelerate launch`` set ``RANK``/``WORLD_SIZE``
in the environment at process-spawn time, independent of process-group init, so we
fall back to those. This makes per-rank data sharding correct even when resolved
before ``init_process_group``.
"""

from __future__ import annotations

import os


def resolve_rank_world() -> tuple[int, int]:
    """Return ``(rank, world_size)``.

    Preference order: the initialized torch.distributed process group, else the
    ``RANK``/``WORLD_SIZE`` env vars (set by torchrun/accelerate before the group
    is created), else ``(0, 1)`` for a plain single-process run.
    """
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
