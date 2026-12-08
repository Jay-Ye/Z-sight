"""Per-dataset statistics for the v3 loader.

Returned structure: ``{"state"|"action": {subkey: {stat: list}},
"relative_action": {...}}``.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from z_sight.data.gr00t.dataset.sharded_mixture_dataset import merge_statistics
from z_sight.data.gr00t.stats import (
    LE_ROBOT_DELTA_STATS_FILENAME,
    LE_ROBOT_REL_STATS_FILENAME,
)
from z_sight.data.lerobot.modality import ModalitySchema

STATS_FILENAME = "meta/stats.json"
_REQUIRED = ("mean", "std", "min", "max", "q01", "q99")

logger = logging.getLogger(__name__)


def _load_valid_stats(path: Path) -> dict[str, dict[str, list[float]]] | None:
    """Return per-feature stats at *path*, keeping only entries that carry all
    required stats."""
    if not path.exists():
        return None
    try:
        stats = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(stats, dict):
        return None
    valid = {
        k: v
        for k, v in stats.items()
        if isinstance(v, dict) and all(s in v for s in _REQUIRED)
    }
    return valid or None


def ensure_feature_stats(dataset_path: Path | str) -> dict[str, dict[str, list[float]]]:
    """Load per-feature per-dim statistics from ``meta/stats.json``.
    Args:
        dataset_path: Root directory of the LeRobot v3 dataset.

    Returns:
        Mapping of feature name → {stat: list[float]} for all float features.
    """
    from z_sight.data.stats_store import find_stats_file, store_dir

    dataset_path = Path(dataset_path)
    found = find_stats_file(dataset_path, STATS_FILENAME)  # repo store first, dataset meta/ second
    if found is not None:
        existing = _load_valid_stats(found)
        if existing is not None:
            return existing
    raise FileNotFoundError(
        f"No valid feature stats for {dataset_path} (checked {dataset_path / STATS_FILENAME} "
        f"and {store_dir(dataset_path) / 'stats.json'}). Generate stats.json first"
    )


def load_dataset_statistics(
    dataset_path: Path | str,
    schema: ModalitySchema,
    state_keys: Sequence[str] | None = None,
    action_keys: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the sub-key statistics dict consumed by the mixture layer.

    For each modality (state / action), every key in ``state_keys``/``action_keys``
    (default: every sub-key *schema* declares — the original, unchanged behavior)
    gets a stat dict:

    - If ``meta/stats.json`` has a ``"state.<key>"``/``"action.<key>"`` entry
      SCANNED by ``scripts/data/generate_relative_stats.py``, that entry is used. The
      scan computes frame-level quantiles over the same topology columns the
      trainer reads, so it is the reference; the dataset's own per-column stats
      are LeRobot's per-EPISODE aggregates, whose q01/q99 are a frame-weighted
      mean of per-episode quantiles and can be far from any quantile of the data.
    - Otherwise, if the key is natively sliceable from *schema*
      (``schema.subkey_range`` succeeds — true for every model-facing key whose
      adapter is a plain ``DefaultSliceAdapter``) AND the raw feature
      has an entry in ``meta/stats.json``, the stat dict is a slice of the raw
      per-FEATURE statistics from ``ensure_feature_stats``.
    - If neither is available, raises a ``ValueError`` naming the missing key
      and the command to fix it.

    If a relative-action sidecar (``meta/relative_stats.json``) exists it is
    passed through verbatim under the ``"relative_action"`` key; likewise a
    frame-wise delta sidecar (``meta/delta_stats.json``) under ``"delta_action"``.

    Args:
        dataset_path: Root directory of the LeRobot v3 dataset.
        schema: Modality schema describing sub-key → (original_key, start, end).
        state_keys: Model-facing state keys to build stats for (default: the
            schema's own state sub-keys).
        action_keys: Model-facing action keys to build stats for (default: the
            schema's own action sub-keys).

    Returns:
        ``{"state": {subkey: {stat: list}}, "action": {subkey: {stat: list}},
        "relative_action": {...}, "delta_action": {...}}`` (the last two only
        present when their sidecar exists).
    """
    dataset_path = Path(dataset_path)
    feature_stats = ensure_feature_stats(dataset_path)
    out: dict[str, dict[str, Any]] = {}
    for modality, keys in (("state", state_keys), ("action", action_keys)):
        native = schema._meta.get(modality, {})
        group = list(keys) if keys is not None else list(native)
        out[modality] = {}
        for key in group:
            raw_slice = None
            if key in native:
                r = schema.subkey_range(modality, key)
                raw = feature_stats.get(r.original_key)
                if raw is not None:
                    raw_slice = {stat: raw[stat][r.start : r.end] for stat in _REQUIRED}
            scanned_key = f"{modality}.{key}"
            scanned = feature_stats.get(scanned_key)
            if scanned is not None:
                out[modality][key] = {stat: scanned[stat] for stat in _REQUIRED}
            elif raw_slice is not None:
                out[modality][key] = raw_slice
            else:
                raise ValueError(
                    f"No stats for model-facing {modality}/{key!r} in {dataset_path}: "
                    f"not natively sliceable from the schema, and no {scanned_key!r} entry in "
                    f"meta/stats.json. Run scripts/data/generate_relative_stats.py --dataset-path "
                    f"{dataset_path} --embodiment <embodiment> ... to scan and write it."
                )
    from z_sight.data.stats_store import find_stats_file

    for modality, filename in (
        ("relative_action", LE_ROBOT_REL_STATS_FILENAME),
        ("delta_action", LE_ROBOT_DELTA_STATS_FILENAME),
    ):
        sidecar = find_stats_file(dataset_path, filename)
        if sidecar is not None:
            out[modality] = json.loads(sidecar.read_text())
    return out


def merge_dataset_statistics(datasets, weights) -> dict[str, dict]:
    """Group per-dataset stats by embodiment and merge them.

    Duck-typed: any dataset with .embodiment_tag and .get_dataset_statistics().
    """
    stats_by_emb: dict[str, list] = {}
    weights_by_emb: dict[str, list[float]] = {}
    for ds, w in zip(datasets, weights):
        emb = ds.embodiment_tag.value
        stats_by_emb.setdefault(emb, []).append(ds.get_dataset_statistics())
        weights_by_emb.setdefault(emb, []).append(w)
    merged: dict[str, dict] = {}
    for emb, stats in stats_by_emb.items():
        merged[emb] = {}
        for modality in ("state", "action", "relative_action", "delta_action"):
            if modality in stats[0]:
                merged[emb][modality] = merge_statistics(
                    per_dataset_stats=[s[modality] for s in stats],
                    dataset_sampling_weights=weights_by_emb[emb],
                    is_relative_stats=(modality in ("relative_action", "delta_action")),
                )
    return merged
