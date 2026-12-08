"""FastWAM benchmark layouts; simulator actions already use the dataset frame.

LIBERO columns verified against yuanty/LIBERO-fastwam revision
ee018b997c430bb12b5bf3c892d744798c5a2f91. Its action is already EE delta
plus gripper-open in [0, 1]; do not subtract state a second time.
RoboTwin uses the three-camera, absolute 14-D joint layout of the Fast-WAM release.
Keep suite identities separate so each LIBERO suite retains its own statistics.
"""
from z_sight.data.embodiment_topology import EmbodimentTopology, register_embodiment
from z_sight.data.lerobot.modality import FULL
from z_sight.data.view_roles import ViewRole


def _libero():
    return EmbodimentTopology(
        ["image", "wrist_image"], ["state"], ["action"],
        video_roles=[ViewRole.EXTERNAL_0, ViewRole.RIGHT_WRIST],
        columns={
            "state": {"state": ("observation.state", FULL())},
            "action": {"action": ("action", FULL())},
            "video": {
                "image": "observation.images.image",
                "wrist_image": "observation.images.wrist_image",
            },
        },
    )


for _suite in ("spatial", "object", "goal", "10"):
    register_embodiment(f"libero_{_suite}_fastwam")(_libero)


@register_embodiment("robotwin_fastwam")
def _robotwin():
    return EmbodimentTopology(
        ["cam_high", "cam_left_wrist", "cam_right_wrist"], ["state"], ["action"],
        video_roles=[ViewRole.EGO, ViewRole.LEFT_WRIST, ViewRole.RIGHT_WRIST],
        columns={
            "state": {"state": ("observation.state", FULL())},
            "action": {"action": ("action", FULL())},
            "video": {k: f"observation.images.{k}" for k in
                      ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        },
    )
