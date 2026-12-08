"""Modality requirements: video (current + optional history/future) +
action over the model's action horizon.
"""

from __future__ import annotations

from z_sight.data.embodiment_topology import EmbodimentTopology
from z_sight.data.gr00t.types import ModalityConfig


def video_delta_indices(model_cfg) -> list[int]:
    """Frame offsets to load per camera, as a function of the model config.

    History (incl. current)
    and future targets share one temporal stride ``S = vision_expert_stride`` (so
    MEM's integer-index temporal PE maps 1:1 to real time). With
    ``H = img_history_size`` past frames and ``F = action_horizon // S`` future
    frames::

        offsets = [S*k for k in range(-(H-1), F+1)]
                = [-(H-1)*S, ..., -S, 0, S, 2S, ..., F*S]

    The current frame is always offset 0. Cases:
      - no vision expert, H == 1 -> ``[0]`` (current only; default, unchanged).
      - no vision expert, H > 1  -> history only ``[-(H-1)*S, ..., 0]``.
      - vision expert (S > 0)    -> history + future (F = action_horizon / S).
    """
    H = max(1, int(getattr(model_cfg, "img_history_size", 1)))
    use_ve = bool(getattr(model_cfg, "use_vision_expert", False))
    S = int(getattr(model_cfg, "vision_expert_stride", 1)) or 1
    F = int(model_cfg.action_horizon) // S if use_ve else 0
    if H == 1 and F == 0:
        return [0]
    return [S * k for k in range(-(H - 1), F + 1)]


def smooth_context_frames(topology) -> int:
    """Extra tabular context rows loaded on BOTH sides of the state/action window
    when the embodiment's adapter temporally smooths (``smooth_sigma > 0``).
    """
    sigma = float(getattr(getattr(topology, "adapter", None), "smooth_sigma", 0) or 0)
    if sigma <= 0:
        return 0
    return max(6, int(-(-3 * sigma // 1)))  # >= ceil(3*sigma), never below 6


def build_modality_config(
    topology: EmbodimentTopology, model_cfg, source: str = "lerobot"
) -> dict[str, ModalityConfig]:
    """Compose a ``{modality: ModalityConfig}`` from an embodiment topology + the
    model config.

    Video offsets come from :func:`video_delta_indices` (current + optional
    history/future). The action modality samples ``range(action_horizon)``.
    ``source`` is accepted for a uniform builder signature and is otherwise unused."""
    horizon = model_cfg.action_horizon
    if topology.actions_are_observations:
        # Observation-replay actions (a[t] == s[t]): sample FUTURE steps so the
        # first step isn't degenerate
        action_deltas = [i + 1 for i in range(horizon)]
    else:
        action_deltas = list(range(horizon))
    K = smooth_context_frames(topology)
    state_deltas = [0] if K == 0 else (
        list(range(-K, 1)) + list(range(max(action_deltas) + 1, max(action_deltas) + K + 1))
    )
    cfg = {
        "video": ModalityConfig(
            delta_indices=video_delta_indices(model_cfg),
            modality_keys=list(topology.video_keys),
        ),
        "state": ModalityConfig(delta_indices=state_deltas, modality_keys=list(topology.state_keys)),
        "action": ModalityConfig(
            delta_indices=action_deltas, modality_keys=list(topology.action_keys)
        ),
        "language": ModalityConfig(delta_indices=[0], modality_keys=[topology.language_key]),
    }
    # Camera pose (extrinsics) at the anchor frame
    if topology.pose_keys:
        cfg["pose"] = ModalityConfig(delta_indices=[0], modality_keys=list(topology.pose_keys))
    return cfg
