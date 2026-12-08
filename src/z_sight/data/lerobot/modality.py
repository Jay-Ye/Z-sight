"""Modality schema: maps named sub-keys onto LeRobot v3 feature vectors.

``_meta`` shape: ``{modality: {subkey: {start, end, original_key}}}`` plus
``{"video": {camera: {original_key}}}``. Built by ``from_topology``: DERIVE the slices from
the dataset's ``info.json`` ``names`` using the embodiment's ``columns`` selector spec (declared
on its :class:`~z_sight.data.embodiment_topology.EmbodimentTopology`). The conversion side stays
faithful (no ``meta/modality.json`` sidecar); the per-dim ``names`` written by the converter are
the single source of truth, so a layout change in the converter propagates automatically (no
hand-maintained start:end numbers to drift).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import prod
from pathlib import Path

from z_sight.data.gr00t.types import ModalityConfig

# Default feature column per modality when modality.json omits ``original_key``.
DEFAULT_ORIGINAL_KEYS = {"state": "observation.state", "action": "action"}


@dataclass(frozen=True)
class SubKeyRange:
    original_key: str
    start: int
    end: int


class ModalitySchema:
    def __init__(self, modality_meta: dict):
        self._meta = modality_meta

    @classmethod
    def from_topology(cls, dataset_path: Path | str, spec: dict):
        """Build the schema by deriving slices from the dataset's ``info.json`` names.

        ``spec`` is the embodiment's ``columns`` selector spec (declared on its
        ``EmbodimentTopology``): ``{modality: {subkey: (column, selector)}}`` for
        state/action/pose and ``{modality: {key: column}}`` for video/annotation.
        Selectors (PREFIX/FULL/RANGE) resolve ``start:end`` against the column's per-dim
        ``names`` in info.json.
        """
        info = json.loads((Path(dataset_path) / "meta" / "info.json").read_text())
        return cls(build_modality_meta(info["features"], spec))

    def subkey_range(self, modality: str, key: str) -> SubKeyRange:
        try:
            info = self._meta[modality][key]
        except KeyError:
            available = list(self._meta.get(modality, {}))
            raise KeyError(
                f"{modality!r}/{key!r} not found in modality schema; available: {available}"
            ) from None
        original_key = info.get("original_key", DEFAULT_ORIGINAL_KEYS.get(modality))
        if original_key is None:
            raise KeyError(
                f"modality {modality!r} entry {key!r} needs an explicit 'original_key' "
                f"(no default exists for this modality)"
            )
        return SubKeyRange(original_key=original_key, start=info["start"], end=info["end"])

    def column(self, modality: str, key: str) -> str:
        return self.subkey_range(modality, key).original_key

    def video_original_key(self, camera: str) -> str:
        info = self._meta.get("video", {}).get(camera, {})
        return info.get("original_key", f"observation.images.{camera}")

    def annotation_original_key(self, language_key: str) -> str | None:
        """Resolve a language/annotation modality key to its v3 per-step index column.

        ``language_key`` is the topology's instruction key, e.g.
        ``"annotation.human.action.task_description"``. The dataset's
        ``modality.json`` ``annotation`` section maps the sub-key (after the
        ``annotation.`` prefix) to an ``original_key`` — a per-step integer column
        (e.g. ``"task_index"``) that indexes the tasks table. Returns ``None`` when
        the dataset declares no such annotation, so the caller falls back to the
        native ``task_index``.
        """
        ann = self._meta.get("annotation", {})
        if not ann:
            return None
        subkey = (
            language_key.split(".", 1)[1]
            if language_key.startswith("annotation.")
            else language_key
        )
        info = ann.get(subkey)
        return info.get("original_key") if info else None

    def feat_window(
        self, modality_configs: dict[str, ModalityConfig]
    ) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        """Features to decode, split by load path: ``(tabular_window, video_window)``, each
        ``{original_key: delta_indices}``. Tabular (state/action/pose) is read from parquet;
        video is decoded via torchcodec — the caller loads them differently, hence two dicts.
        """
        tabular: dict[str, list[int]] = {}
        for modality in ("state", "action", "pose"):
            sub = self._meta.get(modality)
            cfg = modality_configs.get(modality)
            if not sub or cfg is None:
                continue
            for key in sub:
                feature = self.subkey_range(modality, key).original_key
                if feature in tabular and tabular[feature] != cfg.delta_indices:
                    # A feature declared by several modalities (e.g. hand48d anchor
                    # frame under "state" + future frames under "action") loads the
                    # sorted UNION window; adapters slice rows by delta value.
                    tabular[feature] = sorted(set(tabular[feature]) | set(cfg.delta_indices))
                else:
                    tabular[feature] = cfg.delta_indices

        vcfg = modality_configs.get("video")
        video = (
            {self.video_original_key(cam): vcfg.delta_indices for cam in vcfg.modality_keys}
            if vcfg else {}
        )
        return tabular, video


# --- name-derived selectors (training-side modality spec, single source of truth) --- #


@dataclass(frozen=True)
class PREFIX:
    """Contiguous dims of a CONCATENATED column whose info.json ``names`` equal the
    prefix or start with ``<prefix>/`` (e.g. ``effector/position`` -> the
    ``effector/position/0..1`` dims). Used for AgiBot's single ``observation.state``."""

    prefix: str

    def resolve(self, feat: dict) -> tuple[int, int]:
        names = feat.get("names")
        if not isinstance(names, list):
            raise ValueError(
                f"PREFIX({self.prefix!r}) needs a flat per-dim names list in info.json; got {type(names)}"
            )
        p = self.prefix
        idx = [i for i, n in enumerate(names) if n == p or (isinstance(n, str) and n.startswith(p + "/"))]
        if not idx:
            raise KeyError(f"no dims match prefix {p!r} in names {names!r}")
        if idx != list(range(idx[0], idx[-1] + 1)):
            raise ValueError(f"dims for prefix {p!r} are not contiguous: {idx}")
        return idx[0], idx[-1] + 1


@dataclass(frozen=True)
class FULL:
    """The whole column (``0:prod(shape)``). Used for SEPARATE columns like
    EgoVerse's ``observation.head_pose`` / ``observation.ee_pose.left``."""

    def resolve(self, feat: dict) -> tuple[int, int]:
        shape = list(feat["shape"])
        end = int(prod(shape)) if shape else 0
        if end <= 0:
            # A variable-length shape ([-1]) would otherwise become the slice
            # 0:-1 and SILENTLY drop the column's last dim (this bit
            # all_in_one_0422_v3, whose converter wrote shape [-1]).
            raise ValueError(
                f"FULL() cannot resolve a column width from info.json shape {shape!r}; "
                f"fix the dataset's feature shape to the true width."
            )
        return 0, end


@dataclass(frozen=True)
class RANGE:
    """Explicit ``start:end`` for columns whose training layout is NOT derivable
    from raw names -- e.g. EgoDex ``observation.pose``, consumed in a transformed
    9-per-joint space (the transform is a training concern, applied downstream)."""

    start: int
    end: int

    def resolve(self, feat: dict) -> tuple[int, int]:
        return self.start, self.end


def build_modality_meta(features: dict, spec: dict) -> dict:
    """Turn a training-side selector spec + the dataset's info.json ``features`` into
    the ``_meta`` dict ``ModalitySchema`` consumes (identical shape to modality.json).

    ``spec`` = ``{"state"|"action": {subkey: (column, selector)}, "video": {key:
    column}, "annotation": {key: column}}``. Selectors resolve ``start:end`` from the
    column's per-dim ``names``; video/annotation are direct column aliases.
    """
    meta: dict = {}
    for modality in ("state", "action", "pose"):
        sub = spec.get(modality)
        if not sub:
            continue
        meta[modality] = {}
        for key, (column, selector) in sub.items():
            if column not in features:
                raise KeyError(
                    f"modality spec {modality}/{key}: column {column!r} not in info.json features"
                )
            start, end = selector.resolve(features[column])
            meta[modality][key] = {"original_key": column, "start": start, "end": end}
    if "video" in spec:
        meta["video"] = {k: {"original_key": v} for k, v in spec["video"].items()}
    if "annotation" in spec:
        meta["annotation"] = {k: {"original_key": v} for k, v in spec["annotation"].items()}
    return meta
