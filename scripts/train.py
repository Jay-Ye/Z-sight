"""Training entry point

Local usage::

    python scripts/train.py <exp> [--train.peak_lr 1e-4 --model.action_dim 36 ...]

where ``<exp>`` is the bare module name of a config under ``configs/train/``
(``pretrain``, ``midtrain``, ``robotwin``, ``libero``, ``simple``, ``real_g1``). The registry resolves
the model family (``cfg.name``) to its trainer class, which builds the
model/processor/datamodule/optimizer and runs the Accelerate loop.
"""

from __future__ import annotations

import os

# Reduce CUDA allocator fragmentation. MUST be set before any torch CUDA init.
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True"
)

# Raise the fd soft limit to the hard limit (in-process `ulimit -n`) — dataloader
# workers + checkpoint saves exceed the common 1024 default, esp. in k8s pods.
try:
    import resource

    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
except (ImportError, ValueError, OSError):
    pass

import sys
from pathlib import Path

# Make ``configs.*`` (repo root) and ``z_sight.*`` (src/) importable when this
# script is run directly, regardless of whether the package is installed.
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tyro  # noqa: E402

from configs.train import load_experiment  # noqa: E402
from z_sight.config.registry import get_baseline  # noqa: E402


def _load_dotenv() -> None:
    """Load ``<repo>/.env`` into ``os.environ`` (host convenience; no-op if absent)."""
    env_path = _REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        val = val.strip().strip('"').strip("'")
        if not val:  # `KEY=` placeholders (e.g. from .env.sample) must not export ""
            continue
        os.environ.setdefault(key.strip(), val)


def _git_sha() -> "str | None":
    import subprocess
    try:
        # `-c safe.directory=*` so it works when git runs as root in a container
        # on a differently-owned repo (otherwise: "detected dubious ownership").
        return subprocess.check_output(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT),
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return os.environ.get("ZSIGHT_CODE_SHA")

def _resolve_argv() -> list[str]:
    """Return ``[exp, *overrides]`` from the command line."""
    return sys.argv[1:]


def _setup_logging() -> None:
    """Attach a console handler so ``logger.info(...)`` is visible.

    Without any handler, stdlib logging falls back to the WARNING-level
    "last resort" handler and silently drops INFO/DEBUG.
    """
    import logging

    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.ERROR,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    # httpx logs one INFO line PER REQUEST (2KB signed CDN URLs included). HF-streamed
    # video training makes thousands of them, burying the training log. Failures still
    # surface: 4xx/5xx handling lives in our retry/backoff code, not in these lines.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    _setup_logging()
    # DataLoader workers hand tensors to the main process through shared memory.
    # The default "file_descriptor" strategy keeps one OPEN fd per in-flight
    # tensor; with large multi-camera image batches x ranks x workers x prefetch
    # this exhausts the SYSTEM-WIDE file table (OSError [Errno 23], which
    # ``ulimit -n`` cannot raise). "file_system" references shm by name instead,
    # so steady-state fd count stays flat. Must run before any DataLoader spawns.
    import torch.multiprocessing as _tmp

    _tmp.set_sharing_strategy("file_system")

    argv = _resolve_argv()
    if not argv:
        raise SystemExit(
            "usage: python scripts/train.py <exp_module> "
            "[--train.peak_lr 1e-4 --model.action_dim 36 --wandb.enabled ...]"
        )
    exp, overrides = argv[0], argv[1:]
    _load_dotenv()
    mod = load_experiment(exp)
    default = mod.get_config()
    launch_cfg = tyro.cli(type(default), default=default, args=overrides)  # tyro override

    # Provenance for reproducibility -> argv.txt (run dir) + metadata.pt.
    launch_cfg.extra["argv"] = [exp, *overrides]
    launch_cfg.extra["git_sha"] = _git_sha()

    from z_sight.utils.gpu_telemetry import record_gpu_telemetry

    with record_gpu_telemetry(launch_cfg.exp_name):
        trainer = get_baseline(launch_cfg.name).trainer_cls(launch_cfg) # load from src/z_sight/models/<model_name>/register.py
        trainer.build().train()


if __name__ == "__main__":
    main()
