"""The unified 48-D hand-keypoint action REPRESENTATION (dataset-agnostic layout + ops).

Layout (left hand then right, 24-D each):
    [0:3]   wrist xyz
    [3:6]   rot6d col0 (R[:,0])
    [6:9]   rot6d col1 (R[:,1])
    [9:24]  5 fingertip xyz (thumb, index, middle, ring, little)

This module owns everything that knows the 48-D LAYOUT
"""
from __future__ import annotations

import numpy as np

from z_sight.data.transforms.state_action import rot6d_to_rotation

HAND48D_DIM = 48
_HAND_DIM = 24
_WRIST_XYZ_START = 0
_WRIST_ROT6D_START = 3
_TIPS_START = 9
_N_TIPS = 5

_N_SLOTS_PER_HAND = 1 + _N_TIPS
N_SLOTS = 2 * _N_SLOTS_PER_HAND
ROT_VALID = np.tile(np.array([True] + [False] * _N_TIPS), 2)

TIP_NAMES = ("thumb", "index", "middle", "ring", "little")


def tip_dims(*names: str) -> tuple[int, ...]:
    """Flat 48-D dim indices of the named fingertips, both hands.

    Lets a topology name the fingertips its hardware cannot report
    """
    unknown = [n for n in names if n not in TIP_NAMES]
    if unknown:
        raise ValueError(f"unknown fingertip(s) {unknown}; expected any of {list(TIP_NAMES)}")
    out: list[int] = []
    for name in names:
        i = TIP_NAMES.index(name)
        for h in (0, _HAND_DIM):
            t = h + _TIPS_START + i * 3
            out.extend(range(t, t + 3))
    return tuple(sorted(out))


def hand48d_to_pose_slots(hand48d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., 48) -> R (..., 12, 3, 3), p (..., 12, 3).

    Slot order per hand: wrist, thumb..little. Fingertip slots feed an all-zero
    rot6d into rot6d_to_rotation, whose degenerate-input fallback yields identity."""
    x = np.asarray(hand48d)
    lead = x.shape[:-1]
    r6 = np.zeros((*lead, N_SLOTS, 6), dtype=np.float64)
    p = np.empty((*lead, N_SLOTS, 3), dtype=np.float64)
    for hand, h in enumerate((0, _HAND_DIM)):
        s0 = hand * _N_SLOTS_PER_HAND
        p[..., s0, :] = x[..., h:h + 3]
        r6[..., s0, :] = x[..., h + _WRIST_ROT6D_START:h + _WRIST_ROT6D_START + 6]
        for i in range(_N_TIPS):
            t = h + _TIPS_START + i * 3
            p[..., s0 + 1 + i, :] = x[..., t:t + 3]
    r6_flat = r6.reshape(-1, 6)
    R_flat = rot6d_to_rotation(r6_flat).as_matrix()
    R = R_flat.reshape(*lead, N_SLOTS, 3, 3)
    return R, p


def pose_slots_to_hand48d(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(..., 12, 3, 3) + (..., 12, 3) -> (..., 48); fingertip rotations are dropped."""
    from z_sight.data.transforms.state_action import rotation_to_rot6d

    lead = p.shape[:-2]
    out = np.empty((*lead, HAND48D_DIM), dtype=np.float32)
    for hand, h in enumerate((0, _HAND_DIM)):
        s0 = hand * _N_SLOTS_PER_HAND
        out[..., h:h + 3] = p[..., s0, :]
        out[..., h + _WRIST_ROT6D_START:h + _WRIST_ROT6D_START + 6] = rotation_to_rot6d(R[..., s0, :, :])
        for i in range(_N_TIPS):
            t = h + _TIPS_START + i * 3
            out[..., t:t + 3] = p[..., s0 + 1 + i, :]
    return out


def apply_T_to_48d(action_48d: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply an SE(3) ``T`` to every row of a ``(T_n, 48)`` action sequence.

    Wrist: rotate the two rot6d columns + affine on translation. Fingertips: rigid affine."""
    if action_48d.ndim != 2 or action_48d.shape[1] != HAND48D_DIM:
        raise ValueError(f"expected (T, 48), got {action_48d.shape}")
    T = T.astype(action_48d.dtype, copy=False)
    R, t = T[:3, :3], T[:3, 3]
    out = np.empty_like(action_48d)
    for h in (0, _HAND_DIM):
        xyz = action_48d[:, h + _WRIST_XYZ_START:h + _WRIST_XYZ_START + 3]
        out[:, h + _WRIST_XYZ_START:h + _WRIST_XYZ_START + 3] = xyz @ R.T + t
        c0 = action_48d[:, h + _WRIST_ROT6D_START + 0:h + _WRIST_ROT6D_START + 3]
        c1 = action_48d[:, h + _WRIST_ROT6D_START + 3:h + _WRIST_ROT6D_START + 6]
        out[:, h + _WRIST_ROT6D_START + 0:h + _WRIST_ROT6D_START + 3] = c0 @ R.T
        out[:, h + _WRIST_ROT6D_START + 3:h + _WRIST_ROT6D_START + 6] = c1 @ R.T
        ts, te = h + _TIPS_START, h + _TIPS_START + _N_TIPS * 3
        tips = action_48d[:, ts:te].reshape(-1, _N_TIPS, 3)
        out[:, ts:te] = (tips @ R.T + t).reshape(-1, _N_TIPS * 3)
    return out


def camera_to_world_48d(action_cam_48d: np.ndarray, cam_ext: np.ndarray) -> np.ndarray:
    """Bring camera-frame 48-D back to world via ``T_c2w = cam_ext``."""
    return apply_T_to_48d(action_cam_48d, cam_ext)


def reexpress_48d_to_anchor(
    action_48d: np.ndarray, ext_per_frame: np.ndarray, ext_anchor: np.ndarray
) -> np.ndarray:
    """Per-frame camera-frame rows ``(T, 48)`` -> the ANCHOR frame's camera, via
    ``T = E_anchor^-1 @ E_t`` (E = per-frame T_c2w extrinsic). Expresses a whole
    chunk in one camera before deltas; without this, deltas mix camera egomotion in."""
    if action_48d.ndim != 2 or action_48d.shape[1] != HAND48D_DIM:
        raise ValueError(f"expected (T, 48), got {action_48d.shape}")
    inv_anchor = np.linalg.inv(np.asarray(ext_anchor, dtype=np.float64))
    Ts = (inv_anchor @ np.asarray(ext_per_frame, dtype=np.float64)).astype(action_48d.dtype)
    R, t = Ts[:, :3, :3], Ts[:, :3, 3]
    out = np.empty_like(action_48d)
    for h in (0, _HAND_DIM):
        xyz = action_48d[:, h + _WRIST_XYZ_START:h + _WRIST_XYZ_START + 3]
        out[:, h + _WRIST_XYZ_START:h + _WRIST_XYZ_START + 3] = (
            np.einsum('nij,nj->ni', R, xyz) + t
        )
        c0 = action_48d[:, h + _WRIST_ROT6D_START + 0:h + _WRIST_ROT6D_START + 3]
        c1 = action_48d[:, h + _WRIST_ROT6D_START + 3:h + _WRIST_ROT6D_START + 6]
        out[:, h + _WRIST_ROT6D_START + 0:h + _WRIST_ROT6D_START + 3] = np.einsum('nij,nj->ni', R, c0)
        out[:, h + _WRIST_ROT6D_START + 3:h + _WRIST_ROT6D_START + 6] = np.einsum('nij,nj->ni', R, c1)
        ts, te = h + _TIPS_START, h + _TIPS_START + _N_TIPS * 3
        tips = action_48d[:, ts:te].reshape(-1, _N_TIPS, 3)
        out[:, ts:te] = (
            np.einsum('nij,nkj->nki', R, tips) + t[:, None, :]
        ).reshape(-1, _N_TIPS * 3)
    return out


def encode_hand48d_chunk(
    actions_48d: np.ndarray, ref_48d: np.ndarray, route: str, mode: str
) -> np.ndarray:
    """``(H,48)`` absolute anchor-camera actions + ``(48,)`` current state -> ``(H,48)``
    relative. Per-hand layout: ``[p_rel wrist(3), rot6d(R_rel)(6), p_rel tips(15)]``
    (both rot6d columns are true right-multiplied values; no Euler)."""
    from z_sight.data.transforms.state_action import encode_chunk_slots

    R_pose, p_pose = hand48d_to_pose_slots(np.asarray(actions_48d, dtype=np.float64))
    R_anchor, p_anchor = hand48d_to_pose_slots(np.asarray(ref_48d, dtype=np.float64))
    R_rel, p_rel = encode_chunk_slots(R_pose, p_pose, R_anchor, p_anchor, route, mode)
    return pose_slots_to_hand48d(R_rel, p_rel)


def decode_hand48d_chunk(
    rel_48d: np.ndarray, ref_48d: np.ndarray, route: str, mode: str
) -> np.ndarray:
    """Exact inverse of :func:`encode_hand48d_chunk`."""
    from z_sight.data.transforms.state_action import decode_chunk_slots

    R_rel, p_rel = hand48d_to_pose_slots(np.asarray(rel_48d, dtype=np.float64))
    R_anchor, p_anchor = hand48d_to_pose_slots(np.asarray(ref_48d, dtype=np.float64))
    R_pose, p_pose = decode_chunk_slots(R_rel, p_rel, R_anchor, p_anchor, route, mode)
    return pose_slots_to_hand48d(R_pose, p_pose)


def build_valid_48d(
    left: tuple[np.ndarray, np.ndarray, np.ndarray],
    right: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Per-hand ``(wrist_xyz (T,), wrist_rot (T,), tips (T,5))`` bool validity -> ``(T,48)``.

    Wrist xyz covers dims ``[0:3]``, wrist rot ``[3:9]``, each tip its 3-dim slot."""
    T = left[0].shape[0]
    out = np.zeros((T, HAND48D_DIM), dtype=bool)
    for h, (wrist_xyz, wrist_rot, tips) in ((0, left), (_HAND_DIM, right)):
        out[:, h:h + 3] = np.asarray(wrist_xyz, dtype=bool)[:, None]
        out[:, h + 3:h + 9] = np.asarray(wrist_rot, dtype=bool)[:, None]
        out[:, h + _TIPS_START:h + _TIPS_START + _N_TIPS * 3] = np.repeat(
            np.asarray(tips, dtype=bool), 3, axis=1
        )
    return out


def propagate_delta_validity(valid_seq: np.ndarray, mode: str = "frame") -> np.ndarray:
    """Validity of relative actions from per-frame validity. ``valid_seq`` is
    ``(H+1, 48)``, row 0 = reference frame. A value is valid iff BOTH frames it
    references are; the wrist rot6d slot ``[3:9]`` needs both frames' full ``[3:9]``.
    ``mode="chunk"``: every row references row 0 (the anchor); ``mode="frame"``:
    row ``i`` references row ``i-1``."""
    valid_seq = np.asarray(valid_seq, dtype=bool)
    if valid_seq.ndim != 2 or valid_seq.shape[1] != HAND48D_DIM:
        raise ValueError(f"expected (H+1, 48), got {valid_seq.shape}")
    ref_valid = (
        np.broadcast_to(valid_seq[:1], valid_seq[1:].shape) if mode == "chunk" else valid_seq[:-1]
    )
    out = valid_seq[1:] & ref_valid
    for h in (0, _HAND_DIM):
        rot_ok = valid_seq[1:, h + 3:h + 9].all(axis=1) & ref_valid[:, h + 3:h + 9].all(axis=1)
        out[:, h + 3:h + 9] = rot_ok[:, None]
    return out.copy()


def to_camera_frame_state_action(
    *,
    state_world_48d: np.ndarray,
    action_world_48d: np.ndarray,
    cam_ext_per_anchor: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """World -> per-chunk anchor-camera frame (actions stay ABSOLUTE; any delta
    encoding is the chain codec's job).

    Returns ``(state_48d (K,48), action_48d (K*chunk_size,48))`` in the anchor camera frame."""
    K = cam_ext_per_anchor.shape[0]
    if state_world_48d.shape != (K, HAND48D_DIM):
        raise ValueError(f"state_world_48d {state_world_48d.shape} != ({K}, 48)")
    if action_world_48d.shape != (K * chunk_size, HAND48D_DIM):
        raise ValueError(f"action_world_48d {action_world_48d.shape} != ({K*chunk_size}, 48)")
    state_camera = np.empty_like(state_world_48d)
    action_camera = np.empty_like(action_world_48d)
    for k in range(K):
        T_w2c = np.linalg.inv(cam_ext_per_anchor[k])
        state_camera[k:k + 1] = apply_T_to_48d(state_world_48d[k:k + 1], T_w2c)
        s, e = k * chunk_size, (k + 1) * chunk_size
        action_camera[s:e] = apply_T_to_48d(action_world_48d[s:e], T_w2c)
    return state_camera, action_camera


# --- EgoVerse wrist-frame unification onto EgoDex/ARKit convention (per-dataset) ---
_R_REMAP_MECKA_L = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
_R_REMAP_MECKA_R = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=np.float32)
_R_REMAP_ARIA_L = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float32)
_R_REMAP_ARIA_R = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)
_IDENTITY_3 = np.eye(3, dtype=np.float32)


def _wrist_remap_matrices(embodiment: str) -> tuple[np.ndarray, np.ndarray]:
    # substring match so both the bare variant name ("mecka") and the embodiment tag
    # value ("egoverse_mecka") resolve; bare "egoverse" (no variant) stays identity.
    e = (embodiment or "").lower()
    if "aria" in e:
        return _R_REMAP_ARIA_L, _R_REMAP_ARIA_R
    if "mecka" in e or "scale" in e:
        return _R_REMAP_MECKA_L, _R_REMAP_MECKA_R
    return _IDENTITY_3, _IDENTITY_3


def apply_wrist_remap_to_48d(action_48d: np.ndarray, embodiment: str) -> np.ndarray:
    """Right-multiply each frame's L/R wrist rotation by the embodiment remap (rot6d cols
    only) so the wrist frame matches ARKit. No-op for unknown embodiments (e.g. EgoDex)."""
    if action_48d.ndim == 1:
        return apply_wrist_remap_to_48d(action_48d[None, :], embodiment)[0]
    if action_48d.ndim != 2 or action_48d.shape[1] != HAND48D_DIM:
        raise ValueError(f"expected (T, 48), got {action_48d.shape}")
    R_L, R_R = _wrist_remap_matrices(embodiment)
    if R_L is _IDENTITY_3 and R_R is _IDENTITY_3:
        return action_48d
    out = action_48d.copy()
    for h, R_rem in ((0, R_L), (_HAND_DIM, R_R)):
        c0 = action_48d[:, h + 3:h + 6]
        c1 = action_48d[:, h + 6:h + 9]
        c0n = c0 / (np.linalg.norm(c0, axis=1, keepdims=True) + 1e-8)
        c1o = c1 - (np.einsum('ti,ti->t', c1, c0n)[:, None] * c0n)
        c1n = c1o / (np.linalg.norm(c1o, axis=1, keepdims=True) + 1e-8)
        c2n = np.cross(c0n, c1n)
        R_new = np.stack([c0n, c1n, c2n], axis=2) @ R_rem.astype(action_48d.dtype, copy=False)
        out[:, h + 3:h + 6] = R_new[:, :, 0]
        out[:, h + 6:h + 9] = R_new[:, :, 1]
    return out
