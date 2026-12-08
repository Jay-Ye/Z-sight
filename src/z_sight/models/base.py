"""Shared wrapper contract for models.

The shared trainer (``z_sight.trainers.base.Trainer``) drives every model
through this contract. :class:`BaseVLAWrapper` is the REQUIRED interface; the
Protocol is an OPTIONAL capability the trainer feature-detects via ``isinstance``
(replacing the old ``hasattr``/``getattr`` probes).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator, Protocol, runtime_checkable

import torch


class BaseVLAWrapper(ABC):
    """Adapter every model wrapper implements for the shared trainer.

    Constructed by the registry/trainer as ``wrapper_cls(model, processor, train_cfg)``.
    """

    # EMA teacher; stays None unless a SupportsVisionEMA wrapper creates one.
    # The trainer reads this attribute directly to decide whether to step/save it.
    vision_ema: Any = None

    def __init__(self, model: Any, processor: Any, train_cfg: Any) -> None:
        self.model = model
        self.processor = processor
        self.train_cfg = train_cfg
        # What ``compute_loss`` calls for the training forward
        self.forward_model = model

    @property
    def device(self) -> torch.device:
        """Device of the first model parameter."""
        return next(self.model.parameters()).device

    @abstractmethod
    def apply_freeze(self) -> None:
        """Set ``requires_grad=False`` on parameters that should be frozen."""

    @abstractmethod
    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable/disable activation checkpointing on the model."""

    @abstractmethod
    def trainable_named_parameters(self) -> Iterator[tuple[str, torch.nn.Parameter]]:
        """Yield ``(name, param)`` for parameters the optimizer should update."""

    @abstractmethod
    def compute_loss(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Forward + loss. Must return a dict containing the scalar key ``"loss"``."""

    @abstractmethod
    def predict(self, batch: dict[str, Any]) -> torch.Tensor:
        """Inference on a collated batch -> action tensor ``(B, horizon, dim)``.

        Subclasses may add keyword args (e.g. ``num_steps``); callers
        introspect the signature (see ``z_sight.policy.policy.Policy``).
        """


@runtime_checkable
class SupportsVisionEMA(Protocol):
    """Optional capability: a vision-encoder EMA teacher (vision-expert)."""

    def setup_vision_ema(self) -> None: ...
    def vision_ema_update(self) -> None: ...
