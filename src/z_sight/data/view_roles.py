"""Canonical camera *view roles* — the semantic identity of a camera, shared
across embodiments and datasets.

This replaces the old positional ``video_keys[i] -> IMAGE_KEYS[i]`` convention:
a camera is identified by *what it is* (ego / left-wrist / external) rather than
*where it sits* in a fixed slot list. Models add a learnable embedding indexed by
``ViewRole`` so a wrist camera in dataset A and a wrist camera in dataset B land in
the same representation regardless of how many cameras each dataset has — which also
removes the need to pad every embodiment to a fixed camera count.

``VIEW_ROLE_VOCAB_SIZE`` is the model's camera *capacity* (size of the learnable role
table); each embodiment uses only the subset of roles its cameras map to.
"""

from __future__ import annotations

import enum


class ViewRole(enum.IntEnum):
    """Semantic identity of a camera. Stable integer values — they index the
    model's learnable role embedding, so do NOT renumber existing entries; only
    append new roles at the end (and bump nothing else)."""

    EGO = 0          # first-person / head-mounted (the legacy ``base_0_rgb`` slot)
    LEFT_WRIST = 1
    RIGHT_WRIST = 2
    EXTERNAL_0 = 3   # external / third-person rigs
    EXTERNAL_1 = 4
    EXTERNAL_2 = 5


VIEW_ROLE_VOCAB_SIZE = len(ViewRole)

# Positional fallback for topologies that don't declare ``video_roles`` yet: maps
# camera index -> role in the legacy (base, left_wrist, right_wrist) order.
_LEGACY_ROLE_ORDER = (ViewRole.EGO, ViewRole.LEFT_WRIST, ViewRole.RIGHT_WRIST)


def role_key(role: "ViewRole | int") -> str:
    """Transport/dict key for a camera = its ViewRole name lowercased (e.g. ``"ego"``,
    ``"left_wrist"``, ``"external_0"``).

    Roles are unique per embodiment (enforced by ``EmbodimentTopology``), so these keys
    never collide within a sample, and the key itself carries the camera's identity
    """
    return ViewRole(role).name.lower()


def default_roles_for(num_cameras: int) -> list[ViewRole]:
    """Legacy positional role assignment for ``num_cameras`` cameras.

    Used as a back-compat fallback when a topology predates ``video_roles``. Raises
    if an embodiment has more cameras than the legacy 3-slot order can name — such an
    embodiment must declare ``video_roles`` explicitly.
    """
    if num_cameras > len(_LEGACY_ROLE_ORDER):
        raise ValueError(
            f"{num_cameras} cameras exceed the legacy positional fallback "
            f"({len(_LEGACY_ROLE_ORDER)} slots); declare video_roles explicitly."
        )
    return list(_LEGACY_ROLE_ORDER[:num_cameras])
