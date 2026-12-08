"""Embodiment topology — the *data-intrinsic* modality key layout per embodiment.

The data-layer half: which camera/state/action/language keys an embodiment exposes.
The *model-intrinsic* half (temporal sampling: action horizon, #video frames, VAE
stride) lives in each model package's
``modality.build_modality_config(topology, model_cfg, source)``. The two compose at
processor-build time, so adding a model never edits this file and adding an embodiment
never edits a model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from z_sight.data.view_roles import ViewRole, default_roles_for

if TYPE_CHECKING:
    from z_sight.data.embodiments.source_adapter import SourceAdapter

# # Per-joint-group key sets reused by the simple_g1 topology (32-D state / 36-D action).
# SIMPLE_G1_STATE_KEYS = ["left_hand", "right_hand", "left_arm", "right_arm", "rpy", "height"]
# SIMPLE_G1_ACTION_KEYS = ["left_hand", "right_hand", "left_arm", "right_arm", "rpy", "height",
#                          "torso_vx", "torso_vy", "torso_vyaw", "target_yaw"]

_LANGUAGE_KEY = "annotation.language"


@dataclass(frozen=True)
class ActionTransformSpec:
    """Declarative action-space conversion for an embodiment.

    ``transform`` names a registered codec (see ``transforms/action_transform.py``),
    ``refs`` maps each converted action key to ``(state_ref_key, *meta)`` (e.g. the
    EEF codec's rotation encoding), ``domain`` picks among the codec's supported
    domains. The codec runs in the model chain before normalization; its inverse
    runs at decode using the live state ref.
    """

    transform: str
    refs: Mapping[str, tuple]
    domain: str = "chunk_relative"
    route: str | None = None


@dataclass(frozen=True)
class EmbodimentTopology:
    """Modality key layout for one embodiment.

    ``video_roles`` gives each camera in ``video_keys`` its semantic
    :class:`~z_sight.data.view_roles.ViewRole`. When left ``None`` it falls back to
    the positional order (ego, left_wrist, right_wrist).
    """

    video_keys: list[str]
    state_keys: list[str]
    action_keys: list[str]
    language_key: str = _LANGUAGE_KEY
    pose_keys: list[str] = field(default_factory=list)
    video_roles: list[ViewRole] | None = field(default=None)
    # None = absolute actions; a spec relativizes the listed action keys.
    action_transform: ActionTransformSpec | None = field(default=None)
    # FPS to LOAD this dataset at (None = native rate). The loader computes
    # window_stride = round(native_fps / target_fps) — native fps comes from the
    # dataset metadata (info.json), or native_fps for metadata-less backends —
    # and EVERY modality window (video/state/action) is scaled by it.
    target_fps: float | None = None
    native_fps: float | None = None
    # True when the "action" column is an OBSERVATION replay (a[t] == s[t], e.g.
    # human-video skeletons) rather than a command/target: the action window then
    # samples FUTURE steps [t+1, ...] so the first step isn't degenerate.
    actions_are_observations: bool = False
    columns: dict | None = field(default=None)
    # Dataset-specific raw-window -> VLAStepData conversion.
    # Set only when a dataset needs custom conversion (e.g. the 48-D hand builders).
    adapter: "SourceAdapter | None" = field(default=None)
    # ``{action_key: (dim, ...)}`` — dims this embodiment's hardware STRUCTURALLY never
    # reports (e.g. a URDF with no ring/little fingertip frames)
    absent_action_dims: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        roles = self.video_roles
        if roles is None:
            # Frozen dataclass: assign the fallback via object.__setattr__.
            roles = default_roles_for(len(self.video_keys))
            object.__setattr__(self, "video_roles", roles)
        if len(roles) != len(self.video_keys):
            raise ValueError(
                f"video_roles ({len(roles)}) must match video_keys "
                f"({len(self.video_keys)}): {self.video_keys} vs {roles}"
            )
        if len(set(roles)) != len(roles):
            raise ValueError(
                f"video_roles must be unique per embodiment (one camera per role), got {roles}"
            )
        # Normalize to ViewRole (accept raw ints in declarations).
        object.__setattr__(self, "video_roles", [ViewRole(r) for r in roles])
        if self.pose_keys and not set(self.pose_keys).issubset(self.video_keys):
            raise ValueError(
                f"pose_keys {self.pose_keys} must be a subset of video_keys {self.video_keys}"
            )
        bad_absent = [k for k in self.absent_action_dims if k not in self.action_keys]
        if bad_absent:
            raise ValueError(
                f"absent_action_dims keys {bad_absent} are not action keys {self.action_keys}"
            )
        object.__setattr__(
            self,
            "absent_action_dims",
            {k: tuple(v) for k, v in self.absent_action_dims.items() if v},
        )
        if self.action_transform is not None:
            spec = self.action_transform
            bad_a = [k for k in spec.refs if k not in self.action_keys]
            bad_s = [r[0] for r in spec.refs.values() if r[0] not in self.state_keys]
            if bad_a or bad_s:
                raise ValueError(
                    f"action_transform refs not in topology keys: "
                    f"actions {bad_a}, state refs {bad_s}"
                )
            from z_sight.data.transforms.action_transform import validate_spec

            validate_spec(spec)


# --- registry --------------------------------------------------------------- #
_REGISTRY: dict[str, "EmbodimentTopology"] = {}
_DISCOVERED: bool = False


def register_embodiment(name: str):
    """Decorator registering an embodiment topology under *name*.

    The zero-arg ``factory`` is called immediately (at decoration time) and the
    resulting :class:`EmbodimentTopology` instance is stored. Raises ValueError on
    a duplicate name.
    """

    def deco(factory):
        if name in _REGISTRY:
            raise ValueError(f"Embodiment {name!r} already registered.")
        _REGISTRY[name] = factory()
        return factory

    return deco


def _ensure_discovered() -> None:
    """Import every module under ``z_sight.data.embodiments`` so its
    ``@register_embodiment`` decorators run.

    Add a new embodiment by either appending to ``embodiments/builtin.py`` or
    dropping a new ``*.py`` in that package — both are auto-imported here, no edit
    to this file needed.
    """
    global _DISCOVERED
    if _DISCOVERED:
        return
    _DISCOVERED = True
    import importlib
    import pkgutil

    import z_sight.data.embodiments as _pkg

    for mod in pkgutil.iter_modules(_pkg.__path__):
        importlib.import_module(f"z_sight.data.embodiments.{mod.name}")


def get_topology(name: str) -> "EmbodimentTopology":
    _ensure_discovered()
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown embodiment {name!r}; available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def available_embodiments() -> list[str]:
    _ensure_discovered()
    return sorted(_REGISTRY)


class _TopologyMapping(Mapping):
    """Back-compat Mapping so existing ``EMBODIMENT_TOPOLOGY[name]`` keeps working.

    Subclasses ``collections.abc.Mapping`` so ``__contains__``/``keys``/``values``/
    ``items``/``get`` come for free from ``__getitem__``/``__iter__``/``__len__``.
    """

    def __getitem__(self, name: str) -> "EmbodimentTopology":
        return get_topology(name)

    def __iter__(self):
        _ensure_discovered()
        return iter(_REGISTRY)

    def __len__(self) -> int:
        _ensure_discovered()
        return len(_REGISTRY)

# load all embodiments registered in src/z_sight/data/embodiments/builtin.py
EMBODIMENT_TOPOLOGY = _TopologyMapping()
