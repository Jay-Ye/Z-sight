"""Declarative data-transform base classes.

A *transform* maps a flat sample dict -> flat sample dict, touching only the keys
it is configured for. Models declare an ordered list of transforms (the "factory")
that turns a raw ``VLAStepData`` into the model's batch sample

Flat-dict key convention (see :mod:`z_sight.data.transforms.adapter`)::

    video.<role_key>   -> np.ndarray (T, H, W, C) uint8     (one camera's window)
    state.<key>        -> np.ndarray (T_s, dim) | (dim,)
    action.<key>       -> np.ndarray (H, dim)
    embodiment         -> str        (EmbodimentTag.value; reserved, never a modality)
    text               -> str        (task prompt; reserved)
    _video_pad         -> {role_key: (T,) bool}  raw is_pad (True=clamped/padded), optional
    _action_pad        -> (H,) bool              raw is_pad (True=clamped/padded), optional

Reserved keys (no ``<modality>.`` dot prefix) pass through every transform
untouched. Normalization is *embodiment-aware at apply time* (it reads
``data["embodiment"]`` and looks up per-embodiment statistics) because one run can
mix embodiments.
"""

from __future__ import annotations

from typing import Any


class ModalityTransform:
    """Base transform. Subclasses implement :meth:`apply`.

    ``apply_to`` is an explicit allow-list of keys; subclasses that select keys by
    modality prefix (e.g. normalization) ignore it and override key selection.
    ``training`` toggles augmentation-style behavior; :meth:`train`/:meth:`eval`
    flip it (propagated by :class:`ComposedModalityTransform`).
    """

    def __init__(self, apply_to: list[str] | None = None, training: bool = True) -> None:
        self.apply_to: list[str] = list(apply_to) if apply_to is not None else []
        self.training: bool = training

    # -- statistics injection (no-op unless a subclass consumes stats) -- #
    def set_statistics(self, statistics: dict[str, Any]) -> None:
        """Inject merged per-embodiment statistics. Default: ignore."""
        return None

    # -- core interface -- #
    def __call__(self, data: Any) -> Any:
        return self.apply(data)

    def apply(self, data: Any) -> Any:
        raise NotImplementedError

    # -- mode -- #
    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class InvertibleModalityTransform(ModalityTransform):
    """A transform that can be reversed — used to decode model output back into the
    raw (un-normalized, per-key) action space via :meth:`ComposedModalityTransform.unapply`."""

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class ComposedModalityTransform(ModalityTransform):
    """Chain a list of transforms; apply in order, unapply in reverse.

    - :meth:`set_statistics` / :meth:`train` / :meth:`eval` propagate to children.
    - :meth:`unapply` reverses only :class:`InvertibleModalityTransform` children
      (others — flatten, video aug, tokenization — are skipped), so decoding an
      action only un-does normalization + concat.
    """

    def __init__(self, transforms: list[ModalityTransform]) -> None:
        super().__init__()
        self.transforms = list(transforms)

    def set_statistics(self, statistics: dict[str, Any]) -> None:
        for t in self.transforms:
            t.set_statistics(statistics)

    def apply(self, data: Any) -> Any:
        for i, t in enumerate(self.transforms):
            try:
                data = t(data)
            except Exception as e:  # noqa: BLE001 — annotate which stage failed
                raise type(e)(f"[transform {i} {type(t).__name__}] {e}") from e
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        for i, t in enumerate(reversed(self.transforms)):
            if isinstance(t, InvertibleModalityTransform):
                try:
                    data = t.unapply(data)
                except Exception as e:  # noqa: BLE001
                    step = len(self.transforms) - 1 - i
                    raise type(e)(f"[unapply {step} {type(t).__name__}] {e}") from e
        return data

    def train(self) -> None:
        self.training = True
        for t in self.transforms:
            t.train()

    def eval(self) -> None:
        self.training = False
        for t in self.transforms:
            t.eval()
