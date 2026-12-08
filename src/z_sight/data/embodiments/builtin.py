"""Built-in embodiment topologies — the single per-dataset definition.

Each ``@register_embodiment`` is the ONE place a dataset is described: its modality keys,
its v3 name-derived raw-column spec (``columns=``, formerly ``modality_specs.py``), and its
optional dataset-specific ``adapter=`` (default: the loader's identity slice). The embodiment
tag is derived from the name via ``EmbodimentTag.resolve``; there is no separate ``modality_config``.

The order of views should align with ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb').
"""

from __future__ import annotations

from functools import partial

from z_sight.data.embodiment_topology import (
    ActionTransformSpec,
    EmbodimentTopology,
    register_embodiment,
)
from z_sight.data.embodiments.agibot_builder import AgiBotEEFAdapter
from z_sight.data.embodiments.hand48d import tip_dims
from z_sight.data.embodiments.hand48d_builder import (
    EgoDexHand48DAdapter,
    KeypointHand48DAdapter,
)
from z_sight.data.lerobot.modality import FULL, RANGE
from z_sight.data.view_roles import ViewRole


# SIMPLE G1 wholebody (USC PSI Lab; LeRobot v3 converted from the psi0 packs). One 32-D
# ``states`` / 36-D ``action`` column in the psi0-flat layout (scripts/postprocess_psi0*.py):
# [left_hand 7 | right_hand 7 | left_arm 7 | right_arm 7 | waist rpy 3 | base height 1]
# (+ torso vx, vy, vyaw, target yaw for actions). Language = the native task_index.
_SIMPLE_G1_SLICES = {
    "left_hand": (0, 7), "right_hand": (7, 14), "left_arm": (14, 21), "right_arm": (21, 28),
    "rpy": (28, 31), "height": (31, 32),
    "torso_vx": (32, 33), "torso_vy": (33, 34), "torso_vyaw": (34, 35), "target_yaw": (35, 36),
}
_SIMPLE_G1_STATE_KEYS = ["left_hand", "right_hand", "left_arm", "right_arm", "rpy", "height"]
_SIMPLE_G1_ACTION_KEYS = _SIMPLE_G1_STATE_KEYS + ["torso_vx", "torso_vy", "torso_vyaw", "target_yaw"]


@register_embodiment("simple_g1")
def _simple_g1():
    return EmbodimentTopology(
        ["rs_view"],
        list(_SIMPLE_G1_STATE_KEYS),
        list(_SIMPLE_G1_ACTION_KEYS),
        video_roles=[ViewRole.EGO],
        columns={
            "state": {k: ("states", RANGE(*_SIMPLE_G1_SLICES[k])) for k in _SIMPLE_G1_STATE_KEYS},
            "action": {k: ("action", RANGE(*_SIMPLE_G1_SLICES[k])) for k in _SIMPLE_G1_ACTION_KEYS},
            "video": {"rs_view": "observation.images.egocentric"},
        },
    )


# Real Unitree G1 (LeRobot-v3). One 43-D `states` / 78-D `action` column (FULL), ego camera
@register_embodiment("real_g1")
def _real_g1():
    return EmbodimentTopology(
        ["ego_view"], ["state"], ["action"], video_roles=[ViewRole.EGO],
        columns={
            "state": {"state": ("states", FULL())},
            "action": {"action": ("action", FULL())},
            "video": {"ego_view": "observation.images.egocentric"},
        },
    )

# Unified 48-D hand-keypoint action space. The model-facing state/action is a single
# "hand48d" key (the 48-D vector the adapter produces); the RAW columns it's built from are
# declared in ``columns``. 
@register_embodiment("egodex")
def _egodex():
    return EmbodimentTopology(
        ["ego_view"], ["hand48d"], ["hand48d"],
        video_roles=[ViewRole.EGO],
        columns={
            "action": {
                "skeleton": ("observation.pose", FULL()),
                # per-joint tracking confidence (0 = out-of-view) -> per-dim loss mask
                "skeleton_confidence": ("observation.pose_confidence", FULL()),
                "extrinsics": ("observation.extrinsics.ego", FULL()),
            },
            "state": {
                "skeleton": ("observation.pose", FULL()),
                "skeleton_confidence": ("observation.pose_confidence", FULL()),
                "extrinsics": ("observation.extrinsics.ego", FULL()),
            },
            "video": {"ego_view": "observation.images.ego"},
        },
        # sigma in chunk steps; hand-estimation jitter costs ~25% avg / ~40% p99 FAST
        # tokens at sub-mm distortion. smooth_sigma > 0 also loads 3*sigma context
        # rows around the window (modality.smooth_context_frames) so every smoothed
        # row is filter-interior
        adapter=EgoDexHand48DAdapter(smooth_sigma=2.0),
        actions_are_observations=True,  # skeleton replay: a[t] == s[t] -> future-step window
        action_transform=ActionTransformSpec(
            "hand48d", refs={"hand48d": ("hand48d",)}, domain="chunk_relative", route="world_frame"
        ),
    )

def _egoverse():
    return EmbodimentTopology(
        ["ego_view"], ["hand48d"], ["hand48d"], 
        video_roles=[ViewRole.EGO],
        columns={
            "action": {
                "kp_left": ("observation.hand_keypoints.left", FULL()),
                "kp_right": ("observation.hand_keypoints.right", FULL()),
                "wrist_left": ("observation.wrist_pose.left", FULL()),
                "wrist_right": ("observation.wrist_pose.right", FULL()),
                "extrinsics": ("observation.extrinsics.ego", FULL()),
            },
            "state": {
                "kp_left": ("observation.hand_keypoints.left", FULL()),
                "kp_right": ("observation.hand_keypoints.right", FULL()),
                "wrist_left": ("observation.wrist_pose.left", FULL()),
                "wrist_right": ("observation.wrist_pose.right", FULL()),
                "extrinsics": ("observation.extrinsics.ego", FULL()),
            },
            "video": {"ego_view": "observation.images.ego"},
        },
        adapter=KeypointHand48DAdapter(smooth_sigma=2.0),
        actions_are_observations=True,
        # target_fps=10.0,
        action_transform=ActionTransformSpec(
            "hand48d", refs={"hand48d": ("hand48d",)}, domain="chunk_relative", route="world_frame"
        ),
    )


for _variant in ("aria", "mecka", "scale"):
    register_embodiment(f"egoverse_{_variant}")(_egoverse)


# HumanoidEveryday (Unitree G1 / H1 teleop humanoids) on the same unified 48-D hand action
# space. The released data carries only joint angles + the arm IK solution — no fingertips —
# so the keypoint columns come from unidata's pinocchio-FK post step
# (`tools/HumanoidEveryday/add_fingertips.py`), which writes `observation.hand_keypoints.*`
# as a TIPS-ONLY (5,3) array ordered [thumb, index, middle, ring, little] plus
# `observation.wrist_pose.*` (xyz + quat wxyz).
#
# FRAME: robot BASE (pelvis)
#
# smooth_sigma=0: unlike egodex/egoverse these tips are FK'd from commanded joint angles,
# not per-frame vision estimates, so there is no estimation jitter to smooth away.
def _humanoid_everyday(absent_action_dims: dict):
    kp_columns = {
        "kp_left": ("observation.hand_keypoints.left", FULL()),
        "kp_right": ("observation.hand_keypoints.right", FULL()),
        "wrist_left": ("observation.wrist_pose.left", FULL()),
        "wrist_right": ("observation.wrist_pose.right", FULL()),
    }
    return EmbodimentTopology(
        ["ego_view"], ["hand48d"], ["hand48d"],
        video_roles=[ViewRole.EGO],
        columns={
            "action": dict(kp_columns),
            "state": dict(kp_columns),
            "video": {"ego_view": "observation.images.head"},
        },
        adapter=KeypointHand48DAdapter(smooth_sigma=0.0),
        actions_are_observations=True,
        action_transform=ActionTransformSpec(
            "hand48d", refs={"hand48d": ("hand48d",)}, domain="chunk_relative", route="world_frame"
        ),
        absent_action_dims=absent_action_dims,
    )


# The G1 URDF exposes only thumb/index/middle tip frames, so the FK emits the IGNORE
# sentinel for ring & little on EVERY frame — a structural gap, not a tracking dropout.
# H1 (+inspire hands) has all five.
for _robot, _absent in (
    ("g1", {"hand48d": tip_dims("ring", "little")}),
    ("h1", {}),
):
    register_embodiment(f"humanoid_everyday_{_robot}")(partial(_humanoid_everyday, _absent))


# AgiBotWorld Beta (gripper end-effector). 20-D bimanual EEF action
# space: [L eef_pose(9=xyz+rot6d) L gripper(1) R eef_pose(9) R gripper(1)] for both
# state and action
@register_embodiment("agibot_beta_gripper")
def _agibot():
    state_keys = ["left_eef_pose", "left_gripper", "right_eef_pose", "right_gripper"]
    action_keys = list(state_keys)
    return EmbodimentTopology(
        ["ego_view", "left_wrist", "right_wrist"],
        state_keys,
        action_keys,
        video_roles=[ViewRole.EGO, ViewRole.LEFT_WRIST, ViewRole.RIGHT_WRIST],
        adapter=AgiBotEEFAdapter(state_keys=state_keys, action_keys=action_keys),
        action_transform=ActionTransformSpec(
            "relative_eef",
            refs={
                "left_eef_pose": ("left_eef_pose", "rot6d"),
                "right_eef_pose": ("right_eef_pose", "rot6d"),
            },
            domain="chunk_relative",
        ),
        columns={
            "state": {
                "left_eef_xyz": ("observation.state", RANGE(10, 13)),
                "left_eef_quat": ("observation.state", RANGE(2, 6)),
                "right_eef_xyz": ("observation.state", RANGE(13, 16)),
                "right_eef_quat": ("observation.state", RANGE(6, 10)),
                "left_gripper": ("observation.state", RANGE(0, 1)),
                "right_gripper": ("observation.state", RANGE(1, 2)),
            },
            "action": {
                "left_eef_xyz": ("action", RANGE(10, 13)),
                "left_eef_quat": ("action", RANGE(2, 6)),
                "right_eef_xyz": ("action", RANGE(13, 16)),
                "right_eef_quat": ("action", RANGE(6, 10)),
                "left_gripper": ("action", RANGE(0, 1)),
                "right_gripper": ("action", RANGE(1, 2)),
            },
            "video": {
                "ego_view": "observation.images.head",
                "left_wrist": "observation.images.hand_left",
                "right_wrist": "observation.images.hand_right",
            },
        },
    )


# AgiBotWorld Beta (dexterous-hand end-effector). 30-D bimanual EEF action space:
# [L eef_pose(9=xyz+rot6d) L hand(6) R eef_pose(9) R hand(6)] for both state and
# action. Only ONE camera (head -> ego); no wrist cameras in this variant.
#
# Raw layout (SHARED between observation.state (65-D) and action (46-D), verified
# against the real dataset hf://datasets/jay-ye99/AgiBotWorld-Beta-dexhand-LeRobot-V3.0):
#   effector/position   [0:12]   6-DoF hand x2
#   end/orientation     ee0 quat XYZW [12:16], ee1 [16:20]
#   end/position        ee0 xyz [20:23], ee1 [23:26]
#
# L/R channel order (effector[0:6] = LEFT, [6:12] = RIGHT; ee0 = LEFT, ee1 = RIGHT):
# the converter (unidata/converters/agibotworld.py) is a verbatim passthrough of the
# upstream /action/effector/position field, no reorder, and the SAME upstream field
# family at width 2 (the gripper variant's effector/position) was verified 0=LEFT by a
# frozen-arm test (p=1.5e-5); ee0=LEFT carries over unchanged (same layout as the
# gripper variant, wrist-cam-verified there -- see ``agibot_builder.py``'s docstring).
@register_embodiment("agibot_beta_dexhand")
def _agibot_dexhand():
    state_keys = ["left_eef_pose", "left_hand", "right_eef_pose", "right_hand"]
    action_keys = list(state_keys)
    return EmbodimentTopology(
        ["ego_view"],
        state_keys,
        action_keys,
        video_roles=[ViewRole.EGO],
        adapter=AgiBotEEFAdapter(
            state_keys=state_keys, action_keys=action_keys, effector_name="hand"
        ),
        action_transform=ActionTransformSpec(
            "relative_eef",
            refs={
                "left_eef_pose": ("left_eef_pose", "rot6d"),
                "right_eef_pose": ("right_eef_pose", "rot6d"),
            },
            domain="chunk_relative",
        ),
        columns={
            "state": {
                "left_eef_xyz": ("observation.state", RANGE(20, 23)),
                "left_eef_quat": ("observation.state", RANGE(12, 16)),
                "right_eef_xyz": ("observation.state", RANGE(23, 26)),
                "right_eef_quat": ("observation.state", RANGE(16, 20)),
                "left_hand": ("observation.state", RANGE(0, 6)),
                "right_hand": ("observation.state", RANGE(6, 12)),
            },
            "action": {
                "left_eef_xyz": ("action", RANGE(20, 23)),
                "left_eef_quat": ("action", RANGE(12, 16)),
                "right_eef_xyz": ("action", RANGE(23, 26)),
                "right_eef_quat": ("action", RANGE(16, 20)),
                "left_hand": ("action", RANGE(0, 6)),
                "right_hand": ("action", RANGE(6, 12)),
            },
            "video": {
                "ego_view": "observation.images.head",
            },
        },
    )
