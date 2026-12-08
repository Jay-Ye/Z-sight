"""``FlattenVLAStep`` — the chain's input adapter.

Turns a canonical :class:`~z_sight.data.gr00t.types.VLAStepData` (the loader's raw
per-step output) into the flat sample dict the rest of the transform chain consumes.
This is always the *first* transform, so a chain is self-contained: ``chain(vla)``
takes a VLAStepData and returns the model sample.

Camera windows are re-keyed from the embodiment's raw ``video_keys`` to their
semantic :class:`~z_sight.data.view_roles.ViewRole` name (``video.ego`` etc.), so
downstream transforms select cameras by *role* (e.g. geometric aug on non-wrist
roles) regardless of how many cameras an embodiment has. Pad masks are re-keyed to
roles too and carried under the reserved ``_video_pad`` / ``_action_pad`` keys.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from z_sight.data.transforms.base import ModalityTransform
from z_sight.data.view_roles import default_roles_for, role_key


class FlattenVLAStep(ModalityTransform):
    """VLAStepData -> flat dict ``{video.<role>, state.<key>, action.<key>, ...}``.

    Embodiment-agnostic at construction; reads ``vla.embodiment`` per call to pick
    that embodiment's video-key order + roles. ``modality_configs`` gives the
    canonical video-key order; ``video_roles`` maps ``{emb_value: [ViewRole int]}``.
    """

    def __init__(self, modality_configs: dict, video_roles: dict[str, list[int]] | None = None):
        super().__init__()
        self.modality_configs = modality_configs
        self.video_roles = video_roles or {}

    def apply(self, vla: Any) -> dict[str, Any]:
        emb = vla.embodiment.value
        video_keys = list(self.modality_configs[emb]["video"].modality_keys)
        cam_roles = self.video_roles.get(emb)
        if not cam_roles:
            cam_roles = [int(r) for r in default_roles_for(len(video_keys))]

        out: dict[str, Any] = {"embodiment": emb, "text": vla.text or ""}
        pad = vla.pad_masks or {}

        # ---- video: re-key each camera window to its ViewRole name ----
        video_pad: dict[str, np.ndarray] = {}
        for video_key, role in zip(video_keys, cam_roles):
            slot = role_key(int(role))
            frames = vla.images[video_key]
            # (T, H, W, C) uint8 — full loaded window (history + current + future).
            out[f"video.{slot}"] = np.stack(
                [np.asarray(f, dtype=np.uint8) for f in frames], axis=0
            )
            p = pad.get(f"video.{video_key}")
            if p is not None:
                video_pad[slot] = np.asarray(p, dtype=bool)
        if video_pad:
            out["_video_pad"] = video_pad

        # ---- state / action (raw; normalization happens downstream) ----
        for k, v in vla.states.items():
            out[f"state.{k}"] = np.asarray(v, dtype=np.float32)
        for k, v in vla.actions.items():
            out[f"action.{k}"] = np.asarray(v, dtype=np.float32)

        # ---- action padding (same is_pad for every action key; take the first) ----
        for k in vla.actions:
            ap = pad.get(f"action.{k}")
            if ap is not None:
                out["_action_pad"] = np.asarray(ap, dtype=bool).reshape(-1)  # True = padded
                break

        # ---- per-dim value validity (sentinel / low-confidence; True = trustworthy) ----
        valid = vla.valid_masks or {}
        action_valid = {
            k: np.asarray(valid[f"action.{k}"], dtype=bool)
            for k in vla.actions if f"action.{k}" in valid
        }
        state_valid = {
            k: np.asarray(valid[f"state.{k}"], dtype=bool)
            for k in vla.states if f"state.{k}" in valid
        }
        if action_valid:
            out["_action_valid"] = action_valid  # {key: (H, D)}
        if state_valid:
            out["_state_valid"] = state_valid    # {key: (D,)}

        return out
