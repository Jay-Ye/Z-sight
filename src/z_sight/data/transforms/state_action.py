"""State/action transforms: quantile normalization and per-key concat.

Both are :class:`InvertibleModalityTransform` so the model's output action vector
decodes back to the raw per-key space via the chain's ``unapply``. Both are
*embodiment-aware at apply time*: they read ``data["embodiment"]`` and look up
``statistics[emb][modality][key][stat]`` — a run can mix embodiments, so stats cannot
be baked per key at construction.

Key selection is by modality prefix (``state.`` / ``action.``), not an explicit
allow-list, so any embodiment's key set is handled without enumerating it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from z_sight.data.transforms.base import InvertibleModalityTransform, ModalityTransform


# --------------------------------------------------------------------------- #
# relative EEF pose math                                                      #
# --------------------------------------------------------------------------- #
# A pose is ``[xyz(3), rotation]`` — rotation is a 3-vector (rotvec, axis-angle)
# or the cols-convention 6-D encoding (rot6d, first two columns of R). "Relative"
# is route-parameterized: rotation is always right-multiplied, ``R_rel = R_ref^-1 @
# R_action``; position is ``R_ref^-1 @ (p_action - p_ref)`` on route "ref_frame" or the
# plain ambient difference ``p_action - p_ref`` on route "world_frame" (the default).
# (gripper columns are left absolute by the caller). The inverse
# (:func:`absolute_eef_pose_actions`) recovers the absolute action from a relative
# one + the reference, used at decode. chunk_relative references the chunk's
# initial state pose; frame_relative the previous frame's pose (per-frame deltas).
# Each domain has its own stats bucket.

ACTION_DOMAINS = ("absolute", "chunk_relative", "frame_relative")
RELATIVE_STATS_MODALITY = {
    "chunk_relative": "relative_action",
    "frame_relative": "delta_action",
    "absolute": "action",
}


def _split_pose(pose: np.ndarray, rotation_type: str) -> tuple[np.ndarray, "Rotation"]:  # noqa: F821
    from scipy.spatial.transform import Rotation

    pose = np.asarray(pose, dtype=np.float64)
    xyz = pose[:, :3]
    if rotation_type == "rotvec":
        rot = Rotation.from_rotvec(pose[:, 3:6])
    elif rotation_type == "rot6d":
        rot = rot6d_to_rotation(pose[:, 3:9])
    else:
        raise ValueError(f"Unsupported EEF rotation_type {rotation_type!r} (want 'rotvec'|'rot6d').")
    return xyz, rot


def _join_pose(xyz: np.ndarray, rot: "Rotation", rotation_type: str) -> np.ndarray:  # noqa: F821
    if rotation_type == "rotvec":
        return np.concatenate([xyz, rot.as_rotvec()], axis=1)
    return np.concatenate([xyz, rotation_to_rot6d(rot.as_matrix())], axis=1)


def _tile_reference(reference_pose: np.ndarray, horizon: int) -> np.ndarray:
    ref = np.asarray(reference_pose, dtype=np.float64)
    if ref.ndim == 1 or ref.shape[0] == 1:
        return np.tile(ref.reshape(-1), (horizon, 1))
    if ref.shape[0] != horizon:
        raise ValueError(
            f"reference_pose has {ref.shape[0]} rows but the action horizon is {horizon}."
        )
    return ref


# --------------------------------------------------------------------------- #
# SE(3) relative-pose kernel (batched, rot6d-agnostic)                        #
# --------------------------------------------------------------------------- #

from typing import Literal

Route = Literal["ref_frame", "world_frame"]


def encode_relative_pose(R_pose, p_pose, R_ref, p_ref, route: Route):
    """Per-row batched encode, right-multiply only.

    R_pose, R_ref: (N,3,3). p_pose, p_ref: (N,3). Same N, already aligned
    row-for-row by the caller.
    Returns (R_rel, p_rel) with the same shapes.
    """
    R_rel = np.einsum('nji,njk->nik', R_ref, R_pose)              # R_ref^T @ R_pose
    if route == "ref_frame":
        p_rel = np.einsum('nji,nj->ni', R_ref, p_pose - p_ref)    # R_ref^T (p_pose - p_ref)
    elif route == "world_frame":
        p_rel = p_pose - p_ref
    else:
        raise ValueError(f"unknown route {route!r}")
    return R_rel, p_rel


def decode_relative_pose(R_rel, p_rel, R_ref, p_ref, route: Route):
    """Exact inverse of encode_relative_pose, same row-alignment contract."""
    R_pose = np.einsum('nij,njk->nik', R_ref, R_rel)              # R_ref @ R_rel
    if route == "ref_frame":
        p_pose = p_ref + np.einsum('nij,nj->ni', R_ref, p_rel)    # p_ref + R_ref @ p_rel
    elif route == "world_frame":
        p_pose = p_ref + p_rel
    else:
        raise ValueError(f"unknown route {route!r}")
    return R_pose, p_pose


Mode = Literal["chunk", "frame"]


def encode_chunk_slots(R_pose, p_pose, R_anchor, p_anchor, route, mode):
    """R_pose, p_pose: (H,S,3,3)+(H,S,3). R_anchor, p_anchor: (S,3,3)+(S,3) — one
    anchor pose per slot (for hand48d: current wrist pose + current fingertip
    positions, each with its own slot). Returns (H,S,3,3)+(H,S,3)."""
    H, S = R_pose.shape[:2]
    if mode == "chunk":
        R_ref = np.broadcast_to(R_anchor[None], (H, S, 3, 3))
        p_ref = np.broadcast_to(p_anchor[None], (H, S, 3))
    else:  # "frame"
        R_ref = np.concatenate([R_anchor[None], R_pose[:-1]], axis=0)
        p_ref = np.concatenate([p_anchor[None], p_pose[:-1]], axis=0)
    R_rel, p_rel = encode_relative_pose(
        R_pose.reshape(-1, 3, 3), p_pose.reshape(-1, 3),
        R_ref.reshape(-1, 3, 3), p_ref.reshape(-1, 3), route,
    )
    return R_rel.reshape(H, S, 3, 3), p_rel.reshape(H, S, 3)


def decode_chunk_slots(R_rel, p_rel, R_anchor, p_anchor, route, mode):
    H, S = R_rel.shape[:2]
    if mode == "chunk":
        R_ref = np.broadcast_to(R_anchor[None], (H, S, 3, 3)).reshape(-1, 3, 3)
        p_ref = np.broadcast_to(p_anchor[None], (H, S, 3)).reshape(-1, 3)
        R_pose, p_pose = decode_relative_pose(
            R_rel.reshape(-1, 3, 3), p_rel.reshape(-1, 3), R_ref, p_ref, route
        )
        return R_pose.reshape(H, S, 3, 3), p_pose.reshape(H, S, 3)
    # "frame": sequential over H (each slot only depends on its OWN history, so this
    # is still fully vectorized across S within every step)
    R_out = np.empty_like(R_rel); p_out = np.empty_like(p_rel)
    R_prev, p_prev = R_anchor, p_anchor          # (S,3,3), (S,3)
    for t in range(H):
        R_prev, p_prev = decode_relative_pose(R_rel[t], p_rel[t], R_prev, p_prev, route)
        R_out[t], p_out[t] = R_prev, p_prev
    return R_out, p_out


# --------------------------------------------------------------------------- #
# relative EEF pose wrappers (thin: delegate to the SE(3) kernel above)       #
# --------------------------------------------------------------------------- #
# A pose is ``[xyz(3), rotation]`` — rotation is a 3-vector (rotvec, axis-angle)
# or the cols-convention 6-D encoding (rot6d, first two columns of R). Route
# "world_frame" (the default) is right-multiply-only relative rotation with xyz left
# as a plain difference in the world frame; Route "ref_frame" additionally expresses
# xyz in the reference frame (``ref_inv.apply(...)``, the legacy behavior — see
# :func:`encode_relative_pose`). chunk_relative references the chunk's initial
# state pose; frame_relative the previous frame's pose (per-frame deltas).


def relative_eef_pose_actions(
    action_pose: np.ndarray,
    reference_pose: np.ndarray,
    rotation_type: str = "rotvec",
    route: Route = "world_frame",
) -> np.ndarray:
    """Absolute EEF poses -> reference-relative poses.

    ``action_pose`` is ``(H, D)`` (D=6 rotvec / 9 rot6d), ``reference_pose`` a
    single ``(D,)`` pose broadcast over the horizon or a per-row ``(H, D)``
    reference array. Returns ``(H, D)``.
    """
    from scipy.spatial.transform import Rotation

    action_pose = np.asarray(action_pose, dtype=np.float64).reshape(-1, action_pose.shape[-1])
    ref_tiled = _tile_reference(reference_pose, action_pose.shape[0])
    p, rot = _split_pose(action_pose, rotation_type)
    p_ref, rot_ref = _split_pose(ref_tiled, rotation_type)
    R_rel, p_rel = encode_relative_pose(rot.as_matrix(), p, rot_ref.as_matrix(), p_ref, route)
    return _join_pose(p_rel, Rotation.from_matrix(R_rel), rotation_type).astype(np.float32)


def absolute_eef_pose_actions(
    relative_pose: np.ndarray,
    reference_pose: np.ndarray,
    rotation_type: str = "rotvec",
    route: Route = "world_frame",
) -> np.ndarray:
    """Inverse of :func:`relative_eef_pose_actions`."""
    from scipy.spatial.transform import Rotation

    relative_pose = np.asarray(relative_pose, dtype=np.float64).reshape(-1, relative_pose.shape[-1])
    ref_tiled = _tile_reference(reference_pose, relative_pose.shape[0])
    p_rel, rot_rel = _split_pose(relative_pose, rotation_type)
    p_ref, rot_ref = _split_pose(ref_tiled, rotation_type)
    R_pose, p_pose = decode_relative_pose(rot_rel.as_matrix(), p_rel, rot_ref.as_matrix(), p_ref, route)
    return _join_pose(p_pose, Rotation.from_matrix(R_pose), rotation_type).astype(np.float32)


def frame_relative_eef_pose_actions(
    action_pose: np.ndarray,
    reference_pose: np.ndarray,
    rotation_type: str = "rotvec",
    route: Route = "world_frame",
) -> np.ndarray:
    """Absolute EEF poses -> frame-wise deltas.

    ``rel[0]`` is relative to ``reference_pose``; ``rel[t]`` is relative to
    ``action_pose[t-1]`` for t > 0. ``reference_pose`` is the single ``(D,)``
    initial state pose. Returns ``(H, D)``.
    """
    action_pose = np.asarray(action_pose, dtype=np.float64).reshape(-1, action_pose.shape[-1])
    ref = np.asarray(reference_pose, dtype=np.float64).reshape(1, -1)
    refs = np.concatenate([ref, action_pose[:-1]], axis=0)
    return relative_eef_pose_actions(action_pose, refs, rotation_type, route)


def frame_absolute_eef_pose_actions(
    relative_pose: np.ndarray,
    reference_pose: np.ndarray,
    rotation_type: str = "rotvec",
    route: Route = "world_frame",
) -> np.ndarray:
    """Inverse of :func:`frame_relative_eef_pose_actions`: chain ``T[t] = T[t-1] @ T_rel[t]``
    forward from the reference pose (``T[-1] = T_ref``)."""
    relative_pose = np.asarray(relative_pose, dtype=np.float64).reshape(-1, relative_pose.shape[-1])
    prev = np.asarray(reference_pose, dtype=np.float64).reshape(-1)
    out = np.empty(relative_pose.shape, dtype=np.float32)
    for t in range(relative_pose.shape[0]):
        prev = absolute_eef_pose_actions(relative_pose[t : t + 1], prev, rotation_type, route)[0]
        out[t] = prev
    return out


def normalize_quantile(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Naive quantile scaling to [-1, 1]: ``(x - q01) / (q99 - q01) * 2 - 1``.

    No clipping (out-of-[q01,q99] values stay out of [-1,1]) and no constant-dim
    special case (a constant dim where q01==q99 maps to -1).
    """
    x, q01, q99 = np.asarray(x), np.asarray(q01), np.asarray(q99)
    return ((x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)


def unnormalize_quantile(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_quantile`."""
    return (np.asarray(x) + 1.0) / 2.0 * (np.asarray(q99) - np.asarray(q01) + 1e-6) + np.asarray(q01)


def normalize_bounds(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """psi0's ``action_norm_type=bounds``: ``(x - min) / (max - min) * 2 - 1`` CLIPPED to [-1, 1].

    Unlike :func:`normalize_quantile` the range is the stats' min/max (every value the stats
    were computed from lands inside [-1, 1]) and values outside it are clipped. A constant
    dim (min == max) maps to -1 and decodes back to that value.
    """
    x, lo, hi = (np.asarray(v, dtype=np.float32) for v in (x, lo, hi))
    return np.clip((x - lo) / (hi - lo + 1e-6) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def unnormalize_bounds(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_bounds`; the model output is clipped to [-1, 1] first so a
    decoded value never leaves [min, max] (psi0 decodes the same way)."""
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    lo, hi = np.asarray(lo, dtype=np.float32), np.asarray(hi, dtype=np.float32)
    return ((x + 1.0) / 2.0 * (hi - lo + 1e-6) + lo).astype(np.float32)


# --------------------------------------------------------------------------- #
# basic rotation / quaternion / pose math (dataset-agnostic)                  #
# --------------------------------------------------------------------------- #
# Generic building blocks only. 
#
# NOTE: this rot6d encoding is the first two *columns* of R


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> 6D (first two columns, flattened column-major)."""
    R = np.asarray(R, dtype=np.float32)
    return R[:, :2].T.reshape(6).astype(np.float32)


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """6D -> 3x3 via Gram-Schmidt (inverse of :func:`matrix_to_rot6d`)."""
    a = np.asarray(r6, dtype=np.float32).reshape(2, 3)
    b0 = a[0] / (np.linalg.norm(a[0]) + 1e-8)
    b1 = a[1] - np.dot(b0, a[1]) * b0
    b1 = b1 / (np.linalg.norm(b1) + 1e-8)
    b2 = np.cross(b0, b1)
    return np.stack([b0, b1, b2], axis=1).astype(np.float32)


def rot6d_to_rotation(rot6d: np.ndarray):
    """``(..., 6) -> scipy Rotation`` (cols convention, Gram-Schmidt, safe on degenerate)."""
    from scipy.spatial.transform import Rotation

    c0, c1 = rot6d[..., 0:3], rot6d[..., 3:6]
    bad = (np.linalg.norm(c0, axis=-1) < 1e-6) | (np.linalg.norm(c1, axis=-1) < 1e-6)
    c0 = c0 / (np.linalg.norm(c0, axis=-1, keepdims=True) + 1e-8)
    c1 = c1 - (np.einsum('...i,...i->...', c1, c0)[..., None] * c0)
    c1 = c1 / (np.linalg.norm(c1, axis=-1, keepdims=True) + 1e-8)
    c2 = np.cross(c0, c1)
    R = np.stack([c0, c1, c2], axis=-1)
    if bad.any():
        R = np.where(bad[..., None, None], np.eye(3, dtype=R.dtype), R)
    return Rotation.from_matrix(R)


def rotation_to_rot6d(R: np.ndarray) -> np.ndarray:
    """(...,3,3) -> (...,6), cols convention (inverse of :func:`rot6d_to_rotation`)."""
    R = np.asarray(R)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def quat_xyzw_to_rot6d(quat_xyzw: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return matrix_to_rot6d(Rotation.from_quat(np.asarray(quat_xyzw, dtype=float)).as_matrix())


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """(4,) wxyz quaternion -> (3,3) rotation matrix (numpy-only)."""
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def quat_wxyz_to_matrix_batch(q: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz quaternions -> (N, 3, 3) rotation matrices; vectorized twin of
    :func:`quat_wxyz_to_matrix` (same float64 math, same zero-norm guard)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.sqrt(np.sum(q * q, axis=-1, keepdims=True))
    n[n == 0.0] = 1.0
    w, x, y, z = np.moveaxis(q / n, -1, 0)
    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - w * z)
    out[..., 0, 2] = 2 * (x * z + w * y)
    out[..., 1, 0] = 2 * (x * y + w * z)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - w * x)
    out[..., 2, 0] = 2 * (x * z - w * y)
    out[..., 2, 1] = 2 * (y * z + w * x)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out.astype(np.float32)


def quat_wxyz_to_rot6d(q: np.ndarray) -> np.ndarray:
    """(4,) wxyz quaternion -> (6,) first two columns of the rotation matrix (numpy-only)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    col0 = np.array([1 - 2*(y*y + z*z), 2*(x*y + w*z),     2*(x*z - w*y)])
    col1 = np.array([2*(x*y - w*z),     1 - 2*(x*x + z*z), 2*(y*z + w*x)])
    return np.concatenate([col0, col1]).astype(np.float32)


def se3_from_9d(nine_d: np.ndarray) -> np.ndarray:
    """``(9,)=[xyz, rot6d]`` -> ``(4,4)`` SE(3) (Gram-Schmidt on the rot6d columns)."""
    pos, c0, c1 = nine_d[:3], nine_d[3:6], nine_d[6:9]
    c0 = c0 / (np.linalg.norm(c0) + 1e-8)
    c1 = c1 - (c1 @ c0) * c0
    c1 = c1 / (np.linalg.norm(c1) + 1e-8)
    c2 = np.cross(c0, c1)
    T = np.eye(4, dtype=nine_d.dtype)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = c0, c1, c2, pos
    return T


def se3_to_9d(T: np.ndarray) -> np.ndarray:
    """``(4,4)`` SE(3) -> ``(9,)=[xyz, rot6d col0, rot6d col1]``."""
    out = np.empty(9, dtype=T.dtype)
    out[:3], out[3:6], out[6:9] = T[:3, 3], T[:3, 0], T[:3, 1]
    return out


def pose7_wxyz_to_se3(pose7: np.ndarray) -> np.ndarray:
    """``[x,y,z, qw,qx,qy,qz]`` -> ``(4,4)`` SE(3)."""
    from scipy.spatial.transform import Rotation

    pos = np.asarray(pose7[:3], dtype=np.float64)
    quat_xyzw = np.asarray(pose7, dtype=np.float64)[[4, 5, 6, 3]]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = pos
    return T


class _StatsAware:
    """Mixin: store merged stats and look one up"""

    statistics: dict[str, Any] | None

    def set_statistics(self, statistics: dict[str, Any]) -> None:
        self.statistics = statistics

    def _stat(self, emb: str, modality: str, key: str, stat: str) -> np.ndarray:
        if self.statistics is None:
            raise ValueError(
                f"{type(self).__name__}: statistics not set; call set_statistics(...) first."
            )
        try:
            return np.asarray(self.statistics[emb][modality][key][stat], dtype=np.float32)
        except KeyError as e:
            raise KeyError(
                f"{type(self).__name__}: missing stat {emb}/{modality}/{key}/{stat}"
            ) from e


class QuantileNormalize(_StatsAware, InvertibleModalityTransform):
    """Per-key q01/q99 quantile normalize to [-1, 1] (and inverse for decode).

    Applies :func:`normalize_quantile` / :func:`unnormalize_quantile` to every
    ``<modality>.<key>`` present.

    ``relative_keys`` (``{emb: {sub_key}}``) marks action sub-keys that
    :class:`RelativeEEFAction` has relativized upstream: those look up
    ``statistics[emb][relative_modality][sub]`` (the active domain's stats bucket,
    see ``RELATIVE_STATS_MODALITY``) instead of the absolute
    ``statistics[emb]["action"][sub]``. Gripper keys stay absolute. Empty for ``state``.
    """

    def __init__(
        self,
        modality: str,
        relative_keys: dict[str, set[str]] | None = None,
        relative_modality: str | Mapping[str, str] = "relative_action",
    ):
        super().__init__()
        self.modality = modality
        self.relative_keys = relative_keys or {}
        self.relative_modality = relative_modality
        self.statistics = None

    def _keys(self, data: dict[str, Any]) -> list[str]:
        pre = self.modality + "."
        return [k for k in data if isinstance(k, str) and k.startswith(pre)]

    def _modality_for(self, emb: str, sub: str) -> str:
        """The relative stats bucket for a relativized sub-key, else this transform's modality."""
        if sub in self.relative_keys.get(emb, ()):
            if isinstance(self.relative_modality, str):
                return self.relative_modality
            return self.relative_modality.get(emb, "relative_action")
        return self.modality

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        for k in self._keys(data):
            sub = k.split(".", 1)[1]
            modality = self._modality_for(emb, sub)
            q01 = self._stat(emb, modality, sub, "q01")
            q99 = self._stat(emb, modality, sub, "q99")
            data[k] = normalize_quantile(np.asarray(data[k], dtype=np.float32), q01, q99)
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        for k in self._keys(data):
            sub = k.split(".", 1)[1]
            modality = self._modality_for(emb, sub)
            q01 = self._stat(emb, modality, sub, "q01")
            q99 = self._stat(emb, modality, sub, "q99")
            data[k] = unnormalize_quantile(np.asarray(data[k]), q01, q99).astype(np.float32)
        return data


class BoundsNormalize(QuantileNormalize):
    """Per-key min/max ("bounds") normalize to [-1, 1] WITH clipping, and the clipped inverse.

    psi0's ``action_norm_type=bounds`` (its SIMPLE decoupled-WBC recipe). Same key selection and
    relative-stats routing as :class:`QuantileNormalize`; reads the ``min``/``max`` stats instead of
    ``q01``/``q99`` and uses :func:`normalize_bounds` / :func:`unnormalize_bounds`. The decode
    clipping applies to relativized keys as well: a decoded delta never leaves its training range.
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        for k in self._keys(data):
            sub = k.split(".", 1)[1]
            modality = self._modality_for(emb, sub)
            lo = self._stat(emb, modality, sub, "min")
            hi = self._stat(emb, modality, sub, "max")
            data[k] = normalize_bounds(np.asarray(data[k], dtype=np.float32), lo, hi)
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        for k in self._keys(data):
            sub = k.split(".", 1)[1]
            modality = self._modality_for(emb, sub)
            lo = self._stat(emb, modality, sub, "min")
            hi = self._stat(emb, modality, sub, "max")
            data[k] = unnormalize_bounds(np.asarray(data[k]), lo, hi)
        return data


def propagate_pose_validity(valid_seq: np.ndarray, mode: str = "chunk") -> np.ndarray:
    """Validity of relative EEF poses from per-frame validity, whole-row block masking.

    ``valid_seq`` is ``(H+1, D)`` (row 0 = the state reference frame, rows 1.. the H
    action frames); a relative pose couples translation and rotation through the same
    reference, so any invalid dim in either the frame itself or the frame it's relative
    to invalidates the WHOLE output row (mirrors ``hand48d.propagate_delta_validity``'s
    rot-slot handling, generalized to the single-block EEF-pose case). ``mode="chunk"``:
    every row references row 0 (the anchor); ``mode="frame"``: row ``i`` (1-indexed into
    ``valid_seq``) references row ``i-1``, i.e. output row 0 references the state, output
    row ``i>0`` references action row ``i-1``. Returns ``(H, D)``.
    """
    valid_seq = np.asarray(valid_seq, dtype=bool)
    if valid_seq.ndim != 2:
        raise ValueError(f"expected (H+1, D), got {valid_seq.shape}")
    ref_valid = (
        np.broadcast_to(valid_seq[:1], valid_seq[1:].shape) if mode == "chunk" else valid_seq[:-1]
    )
    row_valid = valid_seq[1:].all(axis=-1) & ref_valid.all(axis=-1)
    return np.broadcast_to(row_valid[:, None], valid_seq[1:].shape).copy()


class RelativeEEFAction(InvertibleModalityTransform):
    """Convert absolute EEF pose action sub-keys to reference-relative poses.

    Driven by ``relative_refs`` (``{emb: {action_sub_key: (state_ref_key,
    rotation_type)}}``). At :meth:`apply` (training) it reads the *raw* reference
    pose from ``state.<state_ref_key>`` (the current-frame state pose, delta 0) and
    replaces ``action.<action_sub_key>`` (``(H, D)`` absolute) with its relative
    encoding. Grippers (not listed in ``relative_refs``) are untouched.

    ``domain`` selects the encoding per embodiment (str broadcasts to all):
    ``"chunk_relative"`` (all poses in the reference frame) or ``"frame_relative"``
    (per-frame deltas). Must run BEFORE :class:`QuantileNormalize` (needs raw poses);
    relativized keys normalize against the domain's stats bucket downstream
    (``RELATIVE_STATS_MODALITY``).

    :meth:`unapply` (decode) inverts each relativized key back to absolute using the
    reference pose passed under the reserved ``_relative_ref`` key
    (``{action_sub_key: ref_pose_array}``) — the caller (``decode_action``) supplies
    it from the live observation state, since state is absent from the decode dict.
    """

    def __init__(
        self,
        relative_refs: dict[str, dict[str, tuple[str, str]]],
        domain: str | Mapping[str, str] = "chunk_relative",
        route: str | Mapping[str, str | None] = "world_frame",
    ):
        super().__init__()
        domains = [domain] if isinstance(domain, str) else list(domain.values())
        bad = [d for d in domains if d not in RELATIVE_STATS_MODALITY]
        if bad:
            raise ValueError(
                f"RelativeEEFAction: unsupported domain(s) {bad} "
                f"(want one of {sorted(RELATIVE_STATS_MODALITY)})."
            )
        self.relative_refs = relative_refs or {}
        self.domain = domain
        self.route = route

    def _refs(self, emb: str) -> dict[str, tuple[str, str]]:
        return self.relative_refs.get(emb, {})

    def _route(self, emb: str) -> str:
        r = self.route if isinstance(self.route, str) else self.route.get(emb)
        return r or "world_frame"

    def _domain(self, emb: str) -> str:
        return self.domain if isinstance(self.domain, str) else self.domain.get(emb, "chunk_relative")

    def _mode(self, emb: str) -> str:
        return "frame" if self._domain(emb) == "frame_relative" else "chunk"

    def _encoder(self, emb: str):
        if self._domain(emb) == "frame_relative":
            return frame_relative_eef_pose_actions, frame_absolute_eef_pose_actions
        return relative_eef_pose_actions, absolute_eef_pose_actions

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        encode, _ = self._encoder(emb)
        route = self._route(emb)
        mode = self._mode(emb)
        for akey, (ref_key, rot) in self._refs(emb).items():
            k = f"action.{akey}"
            if k not in data:
                continue
            ref = data.get(f"state.{ref_key}")
            if ref is None:
                raise KeyError(
                    f"RelativeEEFAction: state reference {ref_key!r} for action {akey!r} "
                    f"is not a state key of embodiment {emb!r}; add it to the topology state_keys."
                )
            act = np.asarray(data[k], dtype=np.float32)
            data[k] = encode(act, ref, rot, route)
            # A relative value references two frames: contaminate validity accordingly
            # (mirrors Hand48DAction.apply -- this codec predates validity-aware EEF data).
            avalid = data.get("_action_valid")
            if isinstance(avalid, dict) and akey in avalid:
                D = np.asarray(avalid[akey]).shape[-1]
                sv = data.get("_state_valid", {}).get(ref_key)
                sv = np.ones(D, dtype=bool) if sv is None else np.asarray(sv, dtype=bool)
                avalid[akey] = propagate_pose_validity(
                    np.concatenate([sv[None], np.asarray(avalid[akey], dtype=bool)], axis=0), mode=mode
                )
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        provided = data.get("_relative_ref", {})
        _, decode = self._encoder(emb)
        route = self._route(emb)
        for akey, (_ref_key, rot) in self._refs(emb).items():
            k = f"action.{akey}"
            if k not in data:
                continue
            if akey not in provided:
                raise KeyError(
                    f"RelativeEEFAction.unapply: no reference pose for {akey!r}. "
                    f"Pass the live state to decode_action so it can supply '_relative_ref'."
                )
            data[k] = decode(np.asarray(data[k], dtype=np.float32), provided[akey], rot, route)
        return data


class ConcatStateAction(_StatsAware, InvertibleModalityTransform):
    """Concatenate per-key ``<modality>.<key>`` arrays into a single ``<modality>``
    vector along the last axis, in the canonical modality-config order.

    ``unapply`` splits a model-output vector back into per-key arrays using per-key
    dims (length of the q01 stat), so decoding is exact and order-stable. The split
    output feeds :class:`QuantileNormalize.unapply` to recover raw values.
    """

    def __init__(self, modality: str, modality_configs: dict):
        super().__init__()
        self.modality = modality
        self.modality_configs = modality_configs
        self.statistics = None

    def _order(self, emb: str) -> list[str]:
        return list(self.modality_configs[emb][self.modality].modality_keys)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        parts = []
        valid_in = data.get("_action_valid") if self.modality == "action" else None
        vparts = []
        for sub in self._order(emb):
            k = f"{self.modality}.{sub}"
            if k in data:
                arr = np.asarray(data.pop(k), dtype=np.float32)
                parts.append(arr)
                if isinstance(valid_in, dict):
                    v = valid_in.get(sub)
                    vparts.append(
                        np.ones(arr.shape, dtype=bool) if v is None else np.asarray(v, dtype=bool)
                    )
        if parts:
            data[self.modality] = np.concatenate(parts, axis=-1).astype(np.float32)
            # Per-dim validity concatenated in the same key order as the action vector.
            if vparts:
                data["_action_valid"] = np.concatenate(vparts, axis=-1)
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.modality not in data:
            return data
        emb = data["embodiment"]
        vec = np.asarray(data.pop(self.modality), dtype=np.float32)
        offset = 0
        for sub in self._order(emb):
            dim = int(np.asarray(self._stat(emb, self.modality, sub, "q01")).reshape(-1).shape[0])
            data[f"{self.modality}.{sub}"] = vec[..., offset : offset + dim]
            offset += dim
        return data


class PadActionDim(ModalityTransform):
    """Zero-pad the concatenated ``action`` (H, d) to a fixed ``action_dim`` on the last axis.

    Lets embodiments with different native action widths (e.g. a 20-D bimanual EEF action vs the
    48-D hand action) share one model action projection of width ``action_dim``. The
    padded dims are zeros; the model learns to predict ~0 there (standard multi-embodiment
    padding — no per-dim loss mask). No-op when already at ``action_dim``. Not invertible
    (decode returns the padded width; unused for training)."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = int(action_dim)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        act = data.get("action")
        if act is None:
            return data
        act = np.asarray(act, dtype=np.float32)
        d = act.shape[-1]
        if d < self.action_dim:
            pad = [(0, 0)] * (act.ndim - 1) + [(0, self.action_dim - d)]
            act = np.pad(act, pad, mode="constant", constant_values=0.0)
            valid = data.get("_action_valid")
            if isinstance(valid, np.ndarray):
                # padded dims keep their zero targets supervised (matches unmasked behavior)
                data["_action_valid"] = np.pad(valid, pad, constant_values=True)
        elif d > self.action_dim:
            raise ValueError(
                f"action width {d} exceeds model action_dim {self.action_dim}; raise action_dim"
            )
        data["action"] = act
        return data


class PadStateDim(ModalityTransform):
    """Zero-pad the concatenated ``state`` to a fixed ``state_dim`` on the last axis.
    """
    def __init__(self, state_dim: int):
        super().__init__()
        self.state_dim = int(state_dim)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        state = data.get("state")
        if state is None:
            return data
        state = np.asarray(state, dtype=np.float32)
        d = state.shape[-1]
        if d < self.state_dim:
            pad = [(0, 0)] * (state.ndim - 1) + [(0, self.state_dim - d)]
            state = np.pad(state, pad, mode="constant", constant_values=0.0)
        elif d > self.state_dim:
            raise ValueError(
                f"state width {d} exceeds model state_dim {self.state_dim}; "
                f"raise state_dim (or action_dim, its fallback)"
            )
        data["state"] = state
        return data
