"""AgiBotWorld Beta -> the unified bimanual EEF action space.

Shared by both the ``agibot_beta_gripper`` (20-D) and ``agibot_beta_dexhand`` (30-D)
variants -- they differ only in the per-arm effector width/name (a 1-D gripper vs a
6-D dexhand, ``AgiBotEEFAdapter.effector_name``) and dataset column widths, per
``embodiments/builtin.py``. Raw AgiBot v3 columns pack BOTH arms into one
concatenated ``observation.state`` / ``action`` vector; the leading dims of each are,
per ``meta/info.json``'s per-dim ``names`` (identical prefix ordering in both
columns; gripper variant shown, dexhand widens ``[0:12]`` to a 6-DoF hand per side
and shifts the rest accordingly -- see ``embodiments/builtin.py``):

    [0]      effector/position/0        gripper, LEFT arm (ee0)
    [1]      effector/position/1        gripper, RIGHT arm (ee1)
    [2:6]    end/orientation/ee0_q{x,y,z,w}   quaternion, LEFT  (XYZW order)
    [6:10]   end/orientation/ee1_q{x,y,z,w}   quaternion, RIGHT (XYZW order)
    [10:13]  end/position/ee0_{x,y,z}   xyz, LEFT
    [13:16]  end/position/ee1_{x,y,z}   xyz, RIGHT

``ee0`` == LEFT / ``ee1`` == RIGHT and the quaternion is XYZW were both verified
empirically (not assumed): ``end/position/ee0`` tracks the ``hand_left`` wrist-camera
extrinsics translation (mean distance 0.09 m vs 0.52 m for ``ee1``; per-frame motion
correlation 0.99 vs -0.02) and ``ee1`` tracks ``hand_right`` symmetrically; XYZW is
given directly by the column names (``..._qx,_qy,_qz,_qw``). The remaining
raw dims (joint/head/waist/robot) are intentionally not exposed here.

This adapter builds the model-facing 9-D ``[xyz(3), rot6d(6)]`` (cols convention: the
first two *columns* of the rotation matrix, see ``transforms/state_action.py``) EEF
pose per arm from ``[xyz, quat_xyzw]``, for both ``state`` (anchor frame) and
``action`` (over the horizon); the effector block (gripper opening or dexhand
joints) is a passthrough.
"""
from __future__ import annotations

import numpy as np

from z_sight.data.gr00t.types import VLAStepData
from z_sight.data.lerobot.sharded_dataset import assemble_video
from z_sight.data.lerobot.stats import load_dataset_statistics
from z_sight.data.transforms.state_action import quat_wxyz_to_matrix_batch

# Real dataset has a rare whole-episode ACTION-only corruption: both arms' quaternion AND
# xyz go to an all-zero sentinel for the entire episode (state and gripper are unaffected).
_QUAT_ZERO_NORM_EPS = 1e-6
_IDENTITY_QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _to_thw(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    elif hasattr(arr, "numpy"):
        arr = arr.numpy()
    arr = np.asarray(arr, dtype=np.float32)
    return arr[None, :] if arr.ndim == 1 else arr


def _sub(item, schema, modality: str, key: str) -> np.ndarray:
    """Windowed (T, D) raw sub-slice for a schema-declared column key."""
    r = schema.subkey_range(modality, key)
    return _to_thw(item[r.original_key])[:, r.start : r.end]


def _pose9d(xyz: np.ndarray, quat_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T,3) xyz + (T,4) XYZW quaternion -> ((T,9) xyz + rot6d (cols convention), (T,) valid).

    Vectorized (no per-frame python loop / scipy call). Zero-norm quaternion rows (see the
    module-level note) substitute the identity rotation for the conversion so the batched
    matrix math never sees a degenerate row, then the whole 9-D block (xyz + rot6d) is
    zeroed for those rows and ``valid`` is False there -- the caller folds this into
    ``VLAStepData.valid_masks``.
    """
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64)
    norm = np.linalg.norm(quat_xyzw, axis=-1)
    valid = norm >= _QUAT_ZERO_NORM_EPS
    safe_quat = np.where(valid[:, None], quat_xyzw, _IDENTITY_QUAT_XYZW)
    # quat_wxyz_to_matrix_batch is the manual (scipy-free) zero-safe batched conversion;
    # reorder xyzw -> wxyz to reuse it instead of duplicating the rotation-matrix formula.
    R = quat_wxyz_to_matrix_batch(safe_quat[:, [3, 0, 1, 2]])
    out = np.zeros((xyz.shape[0], 9), dtype=np.float32)
    out[valid, :3] = np.asarray(xyz, dtype=np.float32)[valid]
    out[:, 3:6] = R[:, :, 0]
    out[:, 6:9] = R[:, :, 1]
    out[~valid, 3:9] = 0.0
    return out, valid


class AgiBotEEFAdapter:
    """AgiBot Beta -> ``[left_eef_pose(9) left_<effector>(N) right_eef_pose(9) right_<effector>(N)]``.

    Reads the per-arm raw xyz/quat/effector sub-keys declared on the topology's
    ``columns`` (state: anchor frame only; action: over the horizon) and converts
    each arm's ``[xyz, quat_xyzw]`` into a 9-D ``xyz + rot6d`` pose. ``effector_name``
    (default ``"gripper"``) names the non-pose per-arm block (a 1-D scalar for the
    gripper variant, a 6-D joint vector for the dexhand variant); it drives both the
    model-facing key (``f"{side}_{effector_name}"``) and the schema column sub-key
    used to read it, so the default reproduces the original ``"{side}_gripper"``
    naming unchanged.

    ``state_keys``/``action_keys`` (the topology's model-facing key lists, passed
    in at construction by ``embodiments/builtin.py``) are forwarded to the generic
    ``load_dataset_statistics`` loader: the derived pose keys have no native raw
    column, so their stats come from the ``"state.<key>"``/``"action.<key>"``
    entries ``scripts/data/generate_relative_stats.py`` scans into ``meta/stats.json``;
    the effector keys ARE native schema slices and use that path unchanged. One
    accepted consequence: rot6d dims are now normalized by empirical q01/q99
    (from that scan) rather than the analytic ``[-1, 1]`` orthonormal-matrix bound.
    """

    def __init__(self, state_keys, action_keys, effector_name: str = "gripper"):
        self.state_keys = list(state_keys)
        self.action_keys = list(action_keys)
        self.effector_name = effector_name

    def build(self, item, modality_configs, schema, embodiment_tag, episode_index, step_index):
        images, pad = assemble_video(item, modality_configs, schema)
        eff = self.effector_name

        def _side(modality: str, side: str):
            xyz = _sub(item, schema, modality, f"{side}_eef_xyz")
            quat = _sub(item, schema, modality, f"{side}_eef_quat")
            grip = _sub(item, schema, modality, f"{side}_{eff}")
            pose, valid = _pose9d(xyz, quat)
            return pose, valid, grip

        state_l_pose, state_l_valid, state_l_grip = _side("state", "left")
        state_r_pose, state_r_valid, state_r_grip = _side("state", "right")
        act_l_pose, act_l_valid, act_l_grip = _side("action", "left")
        act_r_pose, act_r_valid, act_r_grip = _side("action", "right")

        states = {
            "left_eef_pose": state_l_pose[0],
            f"left_{eff}": state_l_grip[0],
            "right_eef_pose": state_r_pose[0],
            f"right_{eff}": state_r_grip[0],
        }
        actions = {
            "left_eef_pose": act_l_pose,
            f"left_{eff}": act_l_grip,
            "right_eef_pose": act_r_pose,
            f"right_{eff}": act_r_grip,
        }
        # The 9-D pose (xyz + rot6d) is masked as ONE block per frame -- verified on the real
        # dataset that a corrupt quaternion always coincides with an all-zero xyz there; the
        # effector block is a separate raw column and is unaffected, so it stays unmasked.
        valid_masks = {
            "state.left_eef_pose": np.full(9, bool(state_l_valid[0])),
            "state.right_eef_pose": np.full(9, bool(state_r_valid[0])),
            "action.left_eef_pose": np.tile(act_l_valid[:, None], (1, 9)),
            "action.right_eef_pose": np.tile(act_r_valid[:, None], (1, 9)),
        }

        for modality, target in (("state", states), ("action", actions)):
            r = schema.subkey_range(modality, f"left_{eff}")
            is_pad_key = f"{r.original_key}_is_pad"
            if is_pad_key in item:
                is_pad = np.asarray(item[is_pad_key], dtype=bool)
                for k in target:
                    pad[f"{modality}.{k}"] = is_pad

        return VLAStepData(
            images=images,
            states=states,
            actions=actions,
            text=item.get("task"),
            embodiment=embodiment_tag,
            pad_masks=pad or None,
            valid_masks=valid_masks,
            metadata={"episode_index": episode_index, "step_index": step_index},
        )

    def statistics(self, dataset_path, schema) -> dict:
        return load_dataset_statistics(dataset_path, schema, self.state_keys, self.action_keys)
