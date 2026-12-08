"""Pretrained-weight resolution: local path first, weights-hub fallback.

Configs point ``init_from`` at a local path (``pretrained/...``). When the path is missing on the current machine, its
basename is looked up as a top-level folder of the weights hub repo
(``ZSIGHT_HF_WEIGHTS_REPO``, default ``Jay-Ye/Z-sight``) and downloaded into the
local hub cache — so a fresh node needs nothing but ``HF_TOKEN_WEIGHTS``.

Repo layout convention: one folder per weight set, named like the local
directory it mirrors, each holding ``model.safetensors``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_WEIGHTS_REPO = "Jay-Ye/Z-sight"


def resolve_pretrained(path: str | os.PathLike | None) -> str | None:
    """Return a local directory for ``path``, downloading from the hub if absent.

    - ``None`` passes through (callers treat it as "no pretrained weights").
    - A local path holding a ``*.safetensors`` wins
    - Otherwise ``basename(path)`` is fetched as a folder of the weights repo;
      raises ``FileNotFoundError`` if it exists in neither place.
    """
    if path is None:
        return None
    local = Path(path)
    if local.is_file() or (local.is_dir() and (local / "model.safetensors").is_file()):
        return str(local)

    name = local.name
    repo = os.environ.get("ZSIGHT_HF_WEIGHTS_REPO", _DEFAULT_WEIGHTS_REPO)
    logger.info(
        "pretrained weights not found locally at %s — fetching folder %r from "
        "hub repo %r (override via ZSIGHT_HF_WEIGHTS_REPO)",
        path, name, repo,
    )
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        snapshot = Path(
            snapshot_download(
                repo_id=repo,
                allow_patterns=[f"{name}/**"],
                token=os.environ.get("HF_TOKEN_WEIGHTS"),
            )
        )
    except (RepositoryNotFoundError, GatedRepoError) as e:
        raise FileNotFoundError(
            f"pretrained weights unavailable: {str(path)!r} does not exist locally and "
            f"hub repo {repo!r} is not accessible — the weights repo is read with "
            f"HF_TOKEN_WEIGHTS (set in .env), not HF_TOKEN. ({e})"
        ) from e
    target = snapshot / name
    if not target.is_dir() or not any(target.iterdir()):
        raise FileNotFoundError(
            f"pretrained weights unavailable: {str(path)!r} does not exist locally and "
            f"repo {repo!r} has no folder {name!r}. Upload it (folder name = local "
            f"basename) or fix the configured path."
        )
    logger.info("pretrained weights resolved to hub cache: %s", target)
    return str(target)
