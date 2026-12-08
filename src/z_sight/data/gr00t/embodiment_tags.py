# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from enum import Enum


"""
Embodiment tags are used to identify the robot embodiment in the data.

Naming convention:
<dataset>_<robot_name>

If using multiple datasets, e.g. sim GR1 and real GR1, we can drop the dataset name and use only the robot name.
"""


class EmbodimentTag(Enum):
    """Embodiment tags.

    The first block is inherited from Isaac-GR00T; the tags below ``NEW_EMBODIMENT`` are the
    datasets and benchmarks Z-sight trains and evaluates on.

    Use ``EmbodimentTag.resolve(s)`` to look up a tag by name or value,
    case-insensitively.
    """

    ##### Pretrain embodiment tags (in base model processor_config.json) #####

    OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT = "oxe_droid_relative_eef_relative_joint"
    """
    The Open-X-Embodiment DROID robot with relative EEF and relative joint position actions.
    """

    REAL_G1 = "real_g1_relative_eef_relative_joints"
    """
    Real-world Unitree G1 with relative EEF and relative joint actions.
    """

    ##### Pre-registered posttrain embodiment tags #####

    UNITREE_G1 = "unitree_g1_full_body_with_waist_height_nav_cmd"
    """
    The Unitree G1 robot (sim, full-body with waist height and nav commands).
    """

    UNITREE_G1_SONIC = "unitree_g1_sonic"
    """
    The Unitree G1 robot with SONIC whole-body controller. VLA action space is SONIC latents.
    """

    SIMPLER_ENV_GOOGLE = "simpler_env_google"
    """
    The SimplerEnv Google robot.
    """

    SIMPLER_ENV_WIDOWX = "simpler_env_widowx"
    """
    The SimplerEnv WidowX robot.
    """

    LIBERO_PANDA = "libero_sim"
    """
    The LIBERO Panda robot (used for LIBERO-Goal, LIBERO-Object, LIBERO-Spatial, LIBERO-10).
    """

    # New embodiment during post-training
    NEW_EMBODIMENT = "new_embodiment"
    """
    Any new embodiment.
    """

    EGODEX = "egodex"
    """Apple EgoDex egocentric human hand-keypoint data (48-D)."""

    EGOVERSE = "egoverse"
    """EgoVerse egocentric human hand-keypoint data (48-D)."""

    # Per-capture-rig EgoVerse variants — they share the "egoverse" topology / modality spec /
    # source adapter, but differ in hand-keypoint index convention + wrist-frame remap, so each
    # is its own tag (the adapter keys off the tag value).
    EGOVERSE_ARIA = "egoverse_aria"
    """EgoVerse, Project Aria rig (Aria keypoint order; ARIA wrist remap)."""

    EGOVERSE_MECKA = "egoverse_mecka"
    """EgoVerse, Mecka rig (MediaPipe keypoint order; MECKA wrist remap)."""

    EGOVERSE_SCALE = "egoverse_scale"
    """EgoVerse, Scale rig (MediaPipe keypoint order; MECKA wrist remap)."""

    # HumanoidEveryday teleop humanoids on the 48-D hand action space; the two robots
    # differ in fingertip coverage (see builtin.py), so each is its own tag.
    HUMANOID_EVERYDAY_G1 = "humanoid_everyday_g1"
    """HumanoidEveryday, Unitree G1 (FK fingertips; no ring/little in the URDF)."""

    HUMANOID_EVERYDAY_H1 = "humanoid_everyday_h1"
    """HumanoidEveryday, Unitree H1 + Inspire hands (all five FK fingertips)."""

    AGIBOT_BETA_GRIPPER = "agibot_beta_gripper"
    """AgiBotWorldBeta bimanual gripper robot data."""

    AGIBOT_BETA_DEXHAND = "agibot_beta_dexhand"
    """AgiBotWorldBeta bimanual dexterous-hand robot data."""

    SIMPLE_G1 = "simple_g1"
    """Unitree G1 performs tasks in the SIMPLE simulator."""

    # FastWAM simulation snapshots. Separate LIBERO suite tags preserve the
    # suite-specific normalization contract at training and serving.
    LIBERO_SPATIAL_FASTWAM = "libero_spatial_fastwam"
    LIBERO_OBJECT_FASTWAM = "libero_object_fastwam"
    LIBERO_GOAL_FASTWAM = "libero_goal_fastwam"
    LIBERO_10_FASTWAM = "libero_10_fastwam"
    ROBOTWIN_FASTWAM = "robotwin_fastwam"

    @classmethod
    def resolve(cls, tag: "str | EmbodimentTag") -> "EmbodimentTag":
        """Resolve a string to an EmbodimentTag, case-insensitively.

        Matches by enum **name** first (e.g. ``"real_g1"`` -> ``REAL_G1``), then by
        enum **value** (e.g. ``"real_g1_relative_eef_relative_joints"`` -> ``REAL_G1``).

        Raises:
            ValueError: If *tag* does not match any known embodiment.
        """
        if isinstance(tag, cls):
            return tag
        key = tag.strip()
        key_lower = key.lower()
        # Match by enum name (case-insensitive)
        for member in cls:
            if member.name.lower() == key_lower:
                return member
        # Match by enum value (case-insensitive)
        for member in cls:
            if member.value.lower() == key_lower:
                return member

        known = "\n".join(f"    {m.name:40s} -> {m.value}" for m in cls)
        raise ValueError(f"Unknown embodiment tag: {tag!r}\n\n  Known tags:\n{known}")

    @classmethod
    def reverse_lookup(cls, value: str) -> "str":
        """Map a tag value string back to its enum name, or return the value as-is."""
        for member in cls:
            if member.value == value:
                return member.name
        return value


