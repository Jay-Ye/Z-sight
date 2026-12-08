"""EgoDex / EgoVerse source adapters for the unified 48-D hand-keypoint action space.

48-D layout (left then right, 24-D each):
    [0:3] wrist xyz   [3:6] rot6d col0   [6:9] rot6d col1   [9:24] 5 fingertip xyz
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from z_sight.data.gr00t.types import VLAStepData
from z_sight.data.embodiments.hand48d import (
    apply_wrist_remap_to_48d,
    build_valid_48d,
    reexpress_48d_to_anchor,
)
from z_sight.data.embodiments.egodex.skeleton_tfs import (
    LEFT_FINGERS, RIGHT_FINGERS, LEFT_ARM, RIGHT_ARM, SPINE, NECK,
)
from z_sight.data.transforms.state_action import quat_wxyz_to_matrix_batch, quat_wxyz_to_rot6d
from z_sight.data.lerobot.sharded_dataset import assemble_video

# --------------------------------------------------------------- dataset indices
# EgoDex 68-joint order — MUST match the v3 converter's observation.pose layout, which is
# ALPHABETICALLY SORTED; the order is also recorded verbatim in the dataset's info.json under
# features["observation.pose"]["names"]["joint"]
_EGODEX_JOINT_ORDER = sorted(LEFT_FINGERS + LEFT_ARM + RIGHT_FINGERS + RIGHT_ARM + SPINE + NECK)
assert len(_EGODEX_JOINT_ORDER) == 68 and _EGODEX_JOINT_ORDER[0] == "hip"
_EGODEX_IDX = {n: i for i, n in enumerate(_EGODEX_JOINT_ORDER)}
_EGODEX_WRIST_LEFT = _EGODEX_IDX["leftHand"]
_EGODEX_WRIST_RIGHT = _EGODEX_IDX["rightHand"]
_EGODEX_TIPS_LEFT = np.array([_EGODEX_IDX[n] for n in (
    "leftThumbTip", "leftIndexFingerTip", "leftMiddleFingerTip",
    "leftRingFingerTip", "leftLittleFingerTip")], dtype=np.int64)
_EGODEX_TIPS_RIGHT = np.array([_EGODEX_IDX[n] for n in (
    "rightThumbTip", "rightIndexFingerTip", "rightMiddleFingerTip",
    "rightRingFingerTip", "rightLittleFingerTip")], dtype=np.int64)

# Fingertip indices into each source's hand-keypoint array. EgoVerse ships a 21-joint hand
# (MediaPipe tips 4/8/12/16/20 vs Aria tips 0..4); HumanoidEveryday's FK writes a tips-only
# (5,3) array. The wrist is NOT read from these arrays
_EGOVERSE_MEDIAPIPE_TIP_IDS = np.array([4, 8, 12, 16, 20], dtype=np.int64)
_EGOVERSE_ARIA_TIP_IDS = np.array([0, 1, 2, 3, 4], dtype=np.int64)
_HUMANOID_EVERYDAY_TIP_IDS = np.array([0, 1, 2, 3, 4], dtype=np.int64)


# --------------------------------------------------------------------------- helpers


def _to_thw(arr) -> np.ndarray:
    """Windowed tabular column -> (T, ...) float32 numpy (drop torch, keep leading T)."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    elif hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr, dtype=np.float32)


def _window_positions(modality_configs) -> tuple[int, list[int]]:
    """(anchor row, action rows) inside the UNION window of a feature declared under
    both "state" (delta 0 = anchor) and "action" (future frames). See feat_window."""
    a_deltas = list(modality_configs["action"].delta_indices)
    s_deltas = list(modality_configs["state"].delta_indices)
    union = sorted({*s_deltas, *a_deltas})
    return union.index(0), [union.index(d) for d in a_deltas]

def _smooth_hand48d(window: np.ndarray, valid, sigma: float) -> np.ndarray:
    """Gaussian-smooth a full ``(T, 48)`` union window along time.

    Per-frame hand estimation carries high-frequency jitter that costs FAST tokens.
    Extra context rows on both sides keep action targets inside the filter window.
    Builders preserve the raw current state before smoothing: input state and the
    relative-action reference must not depend on future poses.

    ``valid`` (same shape, or None) weights the filter so zero-filled/invalid
    entries don't bleed into neighbors; their smoothed values are still garbage and
    remain excluded via the validity masks."""
    if sigma <= 0 or window.shape[0] <= 1:
        return window
    from scipy.ndimage import gaussian_filter1d

    win = np.asarray(window, dtype=np.float32)
    if valid is None or bool(np.all(valid)):
        return gaussian_filter1d(win, sigma, axis=0, mode="nearest")
    m = np.asarray(valid, dtype=np.float32)
    den = gaussian_filter1d(m, sigma, axis=0, mode="nearest")
    num = gaussian_filter1d(win * m, sigma, axis=0, mode="nearest")
    return np.where(m > 0, num / np.maximum(den, 1e-6), win)

def _hand48d_step(item, modality_configs, schema, tag, ep, step, state, action, feat,
                  valid=None, state_valid=None) -> VLAStepData:
    images, pad = assemble_video(item, modality_configs, schema)
    if f"{feat}_is_pad" in item:
        _, a_pos = _window_positions(modality_configs)
        pad["action.hand48d"] = np.asarray(item[f"{feat}_is_pad"], dtype=bool)[a_pos]
    valid_masks = None
    if valid is not None:
        # Zero-fill invalid entries (keeps sentinels/garbage out of the state prompt,
        # normalization, and delta math); the loss excludes them via the mask.
        action = np.where(valid, action, 0.0).astype(np.float32)
        if state_valid is None:
            state_valid = np.ones(action.shape[-1], dtype=bool)
        state = np.where(state_valid, state, 0.0).astype(np.float32)
        valid_masks = {"action.hand48d": valid, "state.hand48d": state_valid}
    return VLAStepData(
        images=images,
        states={"hand48d": state},
        actions={"hand48d": action},
        text=item.get("task"),
        embodiment=tag,
        pad_masks=pad or None,
        valid_masks=valid_masks,
        metadata={"episode_index": ep, "step_index": step},
    )


def _unit_stats_48d() -> dict:
    """Smoke stats: identity-ish per-dim bounds so QuantileNormalize stays finite."""
    d = {"mean": [0.0] * 48, "std": [1.0] * 48, "min": [-1.0] * 48, "max": [1.0] * 48,
         "q01": [-1.0] * 48, "q99": [1.0] * 48}
    # delta_action: the hand48d codec's frame_relative stats bucket.
    return {"state": {"hand48d": dict(d)}, "action": {"hand48d": dict(d)},
            "delta_action": {"hand48d": dict(d)}}


def _load_hand48d_stats(dataset_path) -> dict:
    """Real validity-filtered stats from the standard sidecars ('hand48d' entries in
    meta/stats.json for the absolute distribution + meta/delta_stats.json for the
    codec's delta bucket + meta/relative_stats.json for the codec's chunk-relative
    bucket, all written by scripts/data/generate_relative_stats.py; the dataset dir is
    checked first, then the repo stats store), else unit placeholder stats (smoke
    only — actions normalize wrong for real training). The relative_action bucket is
    optional here (missing/malformed sidecar is silently skipped); domains that need
    it are enforced downstream by ZSightProcessor._assert_relative_stats_present."""
    from z_sight.data.stats_store import find_stats_file

    try:
        abs_path = find_stats_file(dataset_path, "meta/stats.json")
        delta_path = find_stats_file(dataset_path, "meta/delta_stats.json")
        rel_path = find_stats_file(dataset_path, "meta/relative_stats.json")
        abs_stats = json.loads(abs_path.read_text())["hand48d"]
        delta_stats = json.loads(delta_path.read_text())["hand48d"]
        rel_stats = json.loads(rel_path.read_text())["hand48d"]
    except (OSError, KeyError, json.JSONDecodeError, AttributeError):
        logging.getLogger(__name__).warning(
            "%s: no 'hand48d' entries in meta/stats.json + meta/delta_stats.json (dataset "
            "or repo stats store) — using UNIT placeholder 48-D stats; run "
            "scripts/data/generate_relative_stats.py.", dataset_path,
        )
        return _unit_stats_48d()
    return {"state": {"hand48d": abs_stats}, "action": {"hand48d": dict(abs_stats)},
             "delta_action": {"hand48d": delta_stats}, "relative_action": {"hand48d": rel_stats}}


# --------------------------------------------------------------------------- EgoDex


def _egodex_camera_48d(pose_thw: np.ndarray) -> np.ndarray:
    """(T,68,7) xyz+quat(wxyz) per joint -> (T,48) hand vectors."""
    T = pose_thw.shape[0]
    out = np.zeros((T, 48), dtype=np.float32)
    for base, wj, tips in ((0, _EGODEX_WRIST_LEFT, _EGODEX_TIPS_LEFT),
                           (24, _EGODEX_WRIST_RIGHT, _EGODEX_TIPS_RIGHT)):
        R = quat_wxyz_to_matrix_batch(pose_thw[:, wj, 3:7])
        out[:, base + 0:base + 3] = pose_thw[:, wj, :3]
        out[:, base + 3:base + 6] = R[:, :, 0]
        out[:, base + 6:base + 9] = R[:, :, 1]
        out[:, base + 9:base + 24] = pose_thw[:, tips, :3].reshape(T, 15)
    return out


def _egodex_valid_48d(conf: np.ndarray) -> np.ndarray:
    """(T,68) per-joint pose confidence -> (T,48) validity (0 = out-of-view = invalid;
    -1 = unknown is kept; >0 = tracked)."""
    ok = np.asarray(conf) != 0.0
    return build_valid_48d(
        (ok[:, _EGODEX_WRIST_LEFT], ok[:, _EGODEX_WRIST_LEFT], ok[:, _EGODEX_TIPS_LEFT]),
        (ok[:, _EGODEX_WRIST_RIGHT], ok[:, _EGODEX_WRIST_RIGHT], ok[:, _EGODEX_TIPS_RIGHT]),
    )


def _build_egodex(item, modality_configs, schema, tag, ep, step,
                  smooth_sigma: float = 0.0) -> VLAStepData:
    # Columns are read by the modality spec's sub-key names (schema.column), not hardcoded — the
    # kp/skeleton/extrinsics -> raw-column mapping lives only in the topology's ``columns``.
    # The union window carries the anchor frame (delta 0, the state) + the future action
    # frames; observation.pose is PER-FRAME camera coordinates, so the action frames are
    # re-expressed into the anchor camera via the extrinsics, otherwise deltas mix head egomotion in.
    anchor, a_pos = _window_positions(modality_configs)
    pose = _to_thw(item[schema.column("action", "skeleton")]).reshape(-1, 68, 7)
    all48 = _egodex_camera_48d(pose)                            # (H+1,48) per-frame camera
    ext = _to_thw(item[schema.column("action", "extrinsics")]).reshape(-1, 4, 4)
    # Re-express the WHOLE union window (anchor row included; its transform is identity)
    all48 = reexpress_48d_to_anchor(all48, ext, ext[anchor])
    v = None
    if "skeleton_confidence" in schema._meta.get("action", {}):
        conf = _to_thw(item[schema.column("action", "skeleton_confidence")]).reshape(-1, 68)
        v = _egodex_valid_48d(conf)
    state = all48[anchor].copy()
    all48 = _smooth_hand48d(all48, v, smooth_sigma)
    valid, state_valid = (v[a_pos], v[anchor]) if v is not None else (None, None)
    return _hand48d_step(item, modality_configs, schema, tag, ep, step, state,
                         all48[a_pos], schema.column("action", "skeleton"), valid=valid,
                         state_valid=state_valid)


# ------------------------------------------------- keypoint sources (EgoVerse, HumanoidEveryday)


_SENTINEL = -999.0  # values <= this are the IGNORE_VAL (-1000) missing-pose marker
# Hand coordinates beyond this magnitude are tracker blowups (observed wrist depths of
# km-scale in egoverse_scale), not reachable poses (arm span < ~1.2 m).
_MAX_ABS_M = 3.0


def _keypoint_48d(kpl, kpr, wl, wr, tip_ids) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame 48-D + per-dim validity from fingertip keypoints (T,K,3) + wrist pose
    (T,7) xyz+quat(wxyz), all in one source frame (ego camera, or robot base).
    """

    T = kpl.shape[0]
    out = np.zeros((T, 48), dtype=np.float32)

    def _ok(a):  # rows with no sentinel entry and sane magnitudes
        a = np.asarray(a)
        bad = (a <= _SENTINEL) | (np.abs(a) > _MAX_ABS_M)
        return ~bad.any(axis=-1)

    valid_hands = []
    for base, kp, w in ((0, kpl, wl), (24, kpr, wr)):
        w_xyz_ok = _ok(w[:, :3])
        rot_ok = _ok(w[:, 3:7])
        out[:, base:base + 3] = w[:, :3]
        for t in range(T):
            if rot_ok[t]:
                out[t, base + 3:base + 9] = quat_wxyz_to_rot6d(w[t, 3:7])
        tips_ok = _ok(kp[:, tip_ids])  # (T, 5)
        out[:, base + 9:base + 24] = kp[:, tip_ids].reshape(T, -1)
        valid_hands.append((w_xyz_ok, rot_ok, tips_ok))
    return out, build_valid_48d(valid_hands[0], valid_hands[1])


def _variant(tag) -> str:
    """Embodiment tag as a lowercase string — for EgoVerse it names the capture rig
    (``egoverse_aria`` / ``_mecka`` / ``_scale``), which selects the wrist remap."""
    return (getattr(tag, "value", None) or str(tag)).lower()


def _tip_ids(tag):
    """Fingertip indices into the source's keypoint array, from the embodiment tag."""
    v = _variant(tag)
    if "humanoid_everyday" in v:
        return _HUMANOID_EVERYDAY_TIP_IDS
    if "aria" in v:
        return _EGOVERSE_ARIA_TIP_IDS
    return _EGOVERSE_MEDIAPIPE_TIP_IDS


def _build_keypoint(item, modality_configs, schema, tag, ep, step,
                    smooth_sigma: float = 0.0) -> VLAStepData:
    # The fingertip index convention is carried by the embodiment TAG, like the wrist remap.
    tip_ids = _tip_ids(tag)
    # Read by modality-spec sub-key (schema.column).
    anchor, a_pos = _window_positions(modality_configs)
    # Keypoint columns arrive as (T, K, 3) already — K is the source's own joint count
    # (EgoVerse 21, HumanoidEveryday 5), so no reshape.
    kpl = _to_thw(item[schema.column("action", "kp_left")])
    kpr = _to_thw(item[schema.column("action", "kp_right")])
    wl = _to_thw(item[schema.column("action", "wrist_left")]).reshape(-1, 7)
    wr = _to_thw(item[schema.column("action", "wrist_right")]).reshape(-1, 7)
    all48, all_valid = _keypoint_48d(kpl, kpr, wl, wr, tip_ids)  # (H+1,48) x2
    # Standardise the wrist frame onto EgoDex/ARKit convention (right-multiply the wrist rot6d;
    # frame-independent, so valid on any source frame). No-op for unknown variants.
    all48 = apply_wrist_remap_to_48d(all48, _variant(tag))
    # An "extrinsics" column means the values are PER-FRAME camera coordinates: re-express the
    # WHOLE union window (anchor row included; its transform is identity)
    if "extrinsics" in schema._meta.get("action", {}):
        ext = _to_thw(item[schema.column("action", "extrinsics")]).reshape(-1, 4, 4)
        all48 = reexpress_48d_to_anchor(all48, ext, ext[anchor])
    state = all48[anchor].copy()
    all48 = _smooth_hand48d(all48, all_valid, smooth_sigma)
    return _hand48d_step(item, modality_configs, schema, tag, ep, step,
                         state, all48[a_pos],
                         schema.column("action", "kp_left"),
                         valid=all_valid[a_pos], state_valid=all_valid[anchor])


# --------------------------------------------------------------------------- adapters


class EgoDexHand48DAdapter:
    """EgoDex -> 48-D hand action. Reads the 68-joint skeleton (``action.skeleton`` ->
    ``observation.pose``) over the horizon + the ego camera extrinsic (``pose.ego_view``) at
    the anchor, and re-expresses the hand in the camera frame. Columns come from the topology.

    ``smooth_sigma`` > 0 gaussian-smooths the full union window (anchor + action rows)
    along time (see ``_smooth_hand48d``); declared per-embodiment in ``builtin.py``."""

    def __init__(self, smooth_sigma: float = 0.0):
        self.smooth_sigma = float(smooth_sigma)

    def build(self, item, modality_configs, schema, embodiment_tag, episode_index, step_index):
        return _build_egodex(item, modality_configs, schema, embodiment_tag,
                             episode_index, step_index, smooth_sigma=self.smooth_sigma)

    def statistics(self, dataset_path, schema):
        return _load_hand48d_stats(dataset_path)


class KeypointHand48DAdapter:
    """Fingertip-keypoint sources (EgoVerse, HumanoidEveryday) -> 48-D hand action, from
    four raw columns (L/R hand keypoints + L/R wrist poses) declared under ``action`` in
    the topology. The fingertip index convention comes from the embodiment tag
    (:func:`_tip_ids`)."""

    def __init__(self, smooth_sigma: float = 0.0):
        self.smooth_sigma = float(smooth_sigma)

    def build(self, item, modality_configs, schema, embodiment_tag, episode_index, step_index):
        return _build_keypoint(item, modality_configs, schema, embodiment_tag,
                               episode_index, step_index, smooth_sigma=self.smooth_sigma)

    def statistics(self, dataset_path, schema):
        return _load_hand48d_stats(dataset_path)
