"""Repo-managed statistics store: the git-versioned source of truth for stats sidecars.

Stats also live next to the data (``<dataset>/meta/*.json``)

    lookup order:  <store>/<key>/<name>.json  ->  <dataset>/meta/<name>.json
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

STATS_STORE_ENV = "ZSIGHT_STATS_STORE"
_REPO_ROOT = Path(__file__).resolve().parents[3]
# Container/split layer names that are NOT the dataset's name.
_GENERIC_SEGMENTS = {"merged", "data", "train", "val", "test"}


def stats_store_root() -> Path:
    return Path(os.environ.get(STATS_STORE_ENV, _REPO_ROOT / "assets" / "stats"))


def store_dir(dataset_path: Path | str) -> Path:
    parts = Path(dataset_path).resolve().parts
    i = len(parts) - 1
    while i > 0 and parts[i].lower() in _GENERIC_SEGMENTS:
        i -= 1
    return stats_store_root() / parts[i]


# Per-dataset stats-key overrides (``DatasetEntry.stats_key``): resolved dataset
# root -> store key. Only NORMALIZATION sidecars redirect; per-dataset metadata
# (info.json, step_filter.jsonl) always resolves to the dataset's own store dir.
_STATS_KEY_OVERRIDES: dict[str, str] = {}
# stats.json is required (no stats, no normalization)
_REQUIRED_SIDECAR = "stats.json"
_OPTIONAL_SIDECARS = {"delta_stats.json", "relative_stats.json"}
_OVERRIDABLE_SIDECARS = {_REQUIRED_SIDECAR} | _OPTIONAL_SIDECARS


def register_stats_key(dataset_path: Path | str, stats_key: str) -> None:
    """Pin ``dataset_path``'s normalization sidecars to ``<store>/<stats_key>/``."""
    _STATS_KEY_OVERRIDES[str(Path(dataset_path).resolve())] = stats_key


def find_stats_file(dataset_path: Path | str, sidecar: str) -> Path | None:
    """Resolve a stats sidecar (e.g. ``meta/stats.json``): store first, dataset second.

    A registered ``stats_key`` override redirects the normalization sidecars to the
    named store dir
    """
    name = Path(sidecar).name
    override = _STATS_KEY_OVERRIDES.get(str(Path(dataset_path).resolve()))
    if override is not None and name in _OVERRIDABLE_SIDECARS:
        pinned = stats_store_root() / override / name
        if pinned.exists():
            logger.info("Using pinned stats_key=%s for %s: %s", override, sidecar, pinned)
            return pinned
        if name == _REQUIRED_SIDECAR:
            raise FileNotFoundError(
                f"stats_key={override!r} is pinned for {dataset_path} but {pinned} "
                f"does not exist — generate it first (scripts/data/generate_relative_stats.py "
                f"--store-key {override})."
            )
        logger.info(
            "Pinned stats_key=%s has no %s (optional; absolute-action embodiments do "
            "not generate one) — treating as absent rather than reading the dataset's copy.",
            override, name,
        )
        return None
    stored = store_dir(dataset_path) / name
    if stored.exists():
        logger.info("Using repo stats store for %s: %s", sidecar, stored)
        return stored
    local = Path(dataset_path) / sidecar
    return local if local.exists() else None


def mirror_to_store(dataset_path: Path | str, sidecar: str, payload: dict) -> Path:
    """Write a sidecar's content into the repo store (atomic)."""
    path = store_dir(dataset_path) / Path(sidecar).name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def mirror_text_to_store(dataset_path: Path | str, sidecar: str, text: str) -> Path:
    """Write a sidecar's raw TEXT content into the repo store (atomic).

    Same store-key resolution as :func:`mirror_to_store`, for sidecars whose
    on-disk format is not a single JSON document (e.g. ``meta/step_filter.jsonl``,
    one JSON object per line).
    """
    path = store_dir(dataset_path) / Path(sidecar).name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return path
