"""Hub-backed dataset roots for the LeRobot-v3 loader.

A ``dataset_path`` of the form ``hf://datasets/<owner>/<name>`` is read straight
off the Hub over range requests — nothing but ``meta/`` ever lands on disk

Two halves, fetched differently:

* ``meta/`` is prefetched into the local hub cache. Building the shard schedule
  reads every episode's metadata anyway, and it is small next to the data
* ``data/`` and ``videos/`` resolve to ``hf://`` URLs. pyarrow reads only the
  parquet row groups and columns a shard asks for; torchcodec decodes video
  through an fsspec handle.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

HF_DATASETS_PREFIX = "hf://datasets/"

# Repo-relative posix path -> fsspec-readable URL.
UrlFor = Callable[[str], str]


def is_hf_uri(dataset_path: Path | str) -> bool:
    return isinstance(dataset_path, str) and dataset_path.startswith(HF_DATASETS_PREFIX)


def parse_hf_uri(uri: str) -> tuple[str, str | None]:
    """``hf://datasets/<owner>/<name>[@<revision>]`` -> ``(repo_id, revision)``."""
    rest = uri[len(HF_DATASETS_PREFIX) :].strip("/")
    repo_id, _, revision = rest.partition("@")
    parts = repo_id.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(
            f"{uri!r} must look like hf://datasets/<owner>/<name>[@<revision>] "
            f"(parsed repo_id={repo_id!r})"
        )
    return repo_id, revision or None


def resolve_source(local: str | None, repo: str, *, name: str = "") -> str:
    """Prefer a local copy; fall back to HF streaming.

    Configs give each dataset BOTH links, so a partially-mirrored bucket keeps
    working: mirrored datasets read from disk, the rest stream. The choice is
    logged per dataset — a silent fallback on a big mixture is hard to notice
    and costs a lot of bandwidth.
    """
    label = name or repo
    if local and Path(local).is_dir():
        logger.info("dataset %s -> local %s", label, local)
        return str(local)
    if local:
        logger.warning(
            "dataset %s: local copy %s not found — falling back to hf://%s",
            label, local, repo,
        )
    return f"{HF_DATASETS_PREFIX}{repo}"


def open_media(target: Path | str) -> tuple[Any, Any]:
    """``(decoder_input, closeable)`` for a local path or a remote URL.

    torchcodec's ``VideoDecoder`` takes a path or a file-like object, so a
    remote video decodes through an fsspec handle exactly as it does locally —
    seeks become range requests. The handle is returned separately because the
    caller must close it once the shard is built.
    """
    text = str(target)
    if "://" not in text:
        return target, None
    import fsspec

    handle = fsspec.open(text).open()
    return handle, handle


class HFDatasetSource:
    """One hub dataset repo: prefetched ``meta/`` plus URLs for everything else."""

    def __init__(
        self,
        uri: str,
        *,
        token: str | None = None,
        alias: str | None = None,
        meta_patterns: tuple[str, ...] = ("meta/**", "*.json"),
    ):
        from huggingface_hub import HfApi, snapshot_download

        repo_id, revision = parse_hf_uri(uri)
        self.repo_id = repo_id
        # Pin the commit so URLs stay valid — and keep pointing at the same
        # bytes — even if the repo is updated mid-run.
        self.revision = HfApi(token=token).dataset_info(repo_id, revision=revision).sha
        logger.info(
            "hf dataset %s pinned at %s; prefetching %s, streaming the rest",
            repo_id,
            self.revision[:8],
            list(meta_patterns),
        )
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=self.revision,
                allow_patterns=list(meta_patterns),
                token=token,
            )
        )
        self.local_root = _alias_root(snapshot, alias) if alias else snapshot
        if self.local_root != snapshot:
            logger.info("hf meta prefetched to %s (links into %s)", self.local_root, snapshot)
        else:
            logger.info("hf meta prefetched to %s", self.local_root)

    def url(self, relpath: str) -> str:
        return f"{HF_DATASETS_PREFIX}{self.repo_id}@{self.revision}/{relpath}"


def _alias_root(snapshot: Path, alias: str) -> Path:
    """A stably-named real directory whose ``meta/`` links into *snapshot*.
    """
    import os
    import uuid

    root = snapshot.parent.parent / "roots" / alias
    root.mkdir(parents=True, exist_ok=True)
    for entry in snapshot.iterdir():
        link = root / entry.name
        if link.is_symlink() and link.readlink() == entry:
            continue
        tmp = root / f".{entry.name}.{uuid.uuid4().hex[:8]}.tmp"
        tmp.symlink_to(entry, target_is_directory=entry.is_dir())
        try:
            os.replace(tmp, link)
        except OSError:
            tmp.unlink(missing_ok=True)
            # A real (non-symlink) directory at `link` cannot be atomically
            # replaced — surface that as before rather than deleting user data.
            if not (link.is_symlink() and link.readlink() == entry):
                raise
    return root


def resolve_dataset_root(
    dataset_path: Path | str, *, alias: str | None = None, token: str | None = None
) -> tuple[Path, UrlFor | None]:
    """Return ``(local_root, url_for)`` for a local directory or ``hf://`` URI.
    """
    if not is_hf_uri(dataset_path):
        return Path(dataset_path), None
    source = HFDatasetSource(str(dataset_path), alias=alias, token=token)
    return source.local_root, source.url
