"""Action-space codec registry, driven by ``EmbodimentTopology.action_transform``.

A codec is an invertible chain transform that converts absolute action keys into a
relative encoding before normalization (and back at decode, referenced to the live
state). Each entry declares the transform class and its supported domains; the
stats bucket follows the domain (``RELATIVE_STATS_MODALITY``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from z_sight.data.transforms.base import InvertibleModalityTransform
from z_sight.data.transforms.state_action import RELATIVE_STATS_MODALITY, RelativeEEFAction

if TYPE_CHECKING:
    from z_sight.data.embodiment_topology import ActionTransformSpec


_HAND48D_MODE = {"frame_relative": "frame", "chunk_relative": "chunk"}


class Hand48DAction(InvertibleModalityTransform):
    """48-D hand action codec (see ``embodiments/hand48d.py``); ``domain`` picks the encoding.

    ``"frame_relative"`` / ``"chunk_relative"``: apply calls
    :func:`~z_sight.data.embodiments.hand48d.encode_hand48d_chunk` on ``[action;
    state_ref]`` — a right-multiply rot6d relative encoding of the wrist pose
    (``R_ref^T @ R_t``) plus a plain xyz difference for wrist and fingertips,
    referenced either to the previous frame (``frame``) or to the chunk's anchor
    state (``chunk``, per ``route``); unapply decodes back to absolute from the
    ``_relative_ref`` live state.

    ``"absolute"``: identity both ways — the hand48d builders already emit
    anchor-camera absolute values, which normalize against the absolute ``action``
    stats bucket (``RELATIVE_STATS_MODALITY["absolute"]``) and need no live ref.
    """

    def __init__(
        self,
        relative_refs: dict[str, dict[str, tuple]],
        domains: Mapping[str, str] | str = "chunk_relative",
        routes: Mapping[str, str | None] | str | None = None,
    ):
        super().__init__()
        self.relative_refs = relative_refs or {}
        self.domains = (
            dict(domains) if isinstance(domains, Mapping)
            else {emb: domains for emb in self.relative_refs}
        )
        self.routes = routes

    def _refs(self, emb: str) -> dict[str, tuple]:
        return self.relative_refs.get(emb, {})

    def _domain(self, emb: str) -> str:
        return self.domains.get(emb, "chunk_relative")

    def _route(self, emb: str) -> str:
        r = self.routes if isinstance(self.routes, str) else (self.routes or {}).get(emb)
        return r or "world_frame"

    def _mode(self, emb: str) -> str:
        return _HAND48D_MODE[self._domain(emb)]

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        from z_sight.data.embodiments.hand48d import (
            HAND48D_DIM,
            encode_hand48d_chunk,
            propagate_delta_validity,
        )

        emb = data["embodiment"]
        if self._domain(emb) == "absolute":
            return data  # anchor-camera absolute values pass through untouched
        route, mode = self._route(emb), self._mode(emb)
        for akey, (ref_key, *_meta) in self._refs(emb).items():
            k = f"action.{akey}"
            if k not in data:
                continue
            ref = data.get(f"state.{ref_key}")
            if ref is None:
                raise KeyError(
                    f"Hand48DAction: state reference {ref_key!r} for action {akey!r} "
                    f"missing for embodiment {emb!r}."
                )
            act = np.asarray(data[k], dtype=np.float32)
            ref = np.asarray(ref, dtype=np.float32).reshape(-1)
            data[k] = encode_hand48d_chunk(act, ref, route, mode)
            # A relative value references two frames: contaminate validity accordingly.
            avalid = data.get("_action_valid")
            if isinstance(avalid, dict) and akey in avalid:
                sv = data.get("_state_valid", {}).get(ref_key)
                sv = np.ones(HAND48D_DIM, dtype=bool) if sv is None else np.asarray(sv, dtype=bool)
                avalid[akey] = propagate_delta_validity(
                    np.concatenate([sv[None], avalid[akey]], axis=0), mode=mode
                )
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        from z_sight.data.embodiments.hand48d import decode_hand48d_chunk

        emb = data["embodiment"]
        if self._domain(emb) == "absolute":
            return data  # decode is denormalize-only; no live reference needed
        route, mode = self._route(emb), self._mode(emb)
        provided = data.get("_relative_ref", {})
        for akey, (_ref_key, *_meta) in self._refs(emb).items():
            k = f"action.{akey}"
            if k not in data:
                continue
            if akey not in provided:
                raise KeyError(
                    f"Hand48DAction.unapply: no reference for {akey!r}. "
                    f"Pass the live state to decode_action so it can supply '_relative_ref'."
                )
            data[k] = decode_hand48d_chunk(
                np.asarray(data[k], dtype=np.float32),
                np.asarray(provided[akey], dtype=np.float32).reshape(-1),
                route, mode,
            )
        return data


_CODECS: dict[str, dict[str, Any]] = {
    "relative_eef": {"cls": RelativeEEFAction, "domains": {"chunk_relative", "frame_relative"}},
    "hand48d": {"cls": Hand48DAction, "domains": {"frame_relative", "chunk_relative", "absolute"}},
}


def validate_spec(spec: "ActionTransformSpec") -> None:
    entry = _CODECS.get(spec.transform)
    if entry is None:
        raise ValueError(
            f"Unknown action transform {spec.transform!r}; available: {sorted(_CODECS)}"
        )
    if spec.domain not in entry["domains"]:
        raise ValueError(
            f"{spec.transform!r} does not support domain {spec.domain!r} "
            f"(supported: {sorted(entry['domains'])})"
        )
    if not spec.refs:
        raise ValueError(f"{spec.transform!r} spec needs non-empty refs")
    if spec.route is not None and spec.route not in ("ref_frame", "world_frame"):
        raise ValueError(
            f"{spec.transform!r} spec has unknown route {spec.route!r} "
            f"(want 'ref_frame'|'world_frame')."
        )


def build_action_transforms(
    specs: Mapping[str, "ActionTransformSpec"],
) -> tuple[list[InvertibleModalityTransform], dict[str, set[str]], dict[str, str]]:
    """{emb: spec} -> (codec transform instances, {emb: {action_key}}, {emb: stats bucket}).

    One instance per codec class, holding every embodiment that uses it.
    """
    for spec in specs.values():
        validate_spec(spec)
    by_codec: dict[str, dict[str, "ActionTransformSpec"]] = {}
    for emb, spec in specs.items():
        by_codec.setdefault(spec.transform, {})[emb] = spec
    transforms = [
        _CODECS[name]["cls"](
            {e: dict(s.refs) for e, s in embs.items()},
            {e: s.domain for e, s in embs.items()},
            {e: s.route for e, s in embs.items()},
        )
        for name, embs in by_codec.items()
    ]
    relative_keys = {e: set(s.refs) for e, s in specs.items()}
    stats_modality = {e: RELATIVE_STATS_MODALITY[s.domain] for e, s in specs.items()}
    return transforms, relative_keys, stats_modality
