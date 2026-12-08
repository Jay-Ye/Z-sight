"""Model registry — maps a model family name to its wrapper and trainer classes.

A family registers itself from ``z_sight/models/<pkg>/register.py`` via
``@register_baseline("<name>")``; the release ships one family, ``"z_sight"``.

Usage::

    from z_sight.config.registry import get_baseline
    spec = get_baseline("z_sight")
    model = spec.build_model(cfg.model)
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class BaselineSpec:
    """Resolved spec for a single baseline."""

    name: str
    wrapper_cls: Any          # e.g. ZSightWrapper
    trainer_cls: Any          # e.g. Trainer
    build_model: Callable     # factory: (model_cfg) -> nn.Module
    build_processor: Callable # factory: (model_cfg, data_cfg) -> processor
    launch_config_cls: Any = None  # typed LaunchConfig subclass (for deploy/from_checkpoint)
    # Optional model-specific kernel/compile selection before inference construction.
    prepare_inference_config: Callable | None = None


# name -> zero-arg factory returning a BaselineSpec (heavy imports happen inside).
_REGISTRY: dict[str, Callable[[], BaselineSpec]] = {}
_DISCOVERED: bool = False


def register_baseline(
    name: str,
) -> Callable[[Callable[[], BaselineSpec]], Callable[[], BaselineSpec]]:
    """Decorator registering a zero-arg factory that builds the spec for *name*."""

    def deco(factory: Callable[[], BaselineSpec]) -> Callable[[], BaselineSpec]:
        if name in _REGISTRY:
            raise ValueError(f"Baseline {name!r} already registered.")
        _REGISTRY[name] = factory
        return factory

    return deco


def _ensure_discovered() -> None:
    """Import every ``z_sight.models.<pkg>.register`` so its decorator runs.
    """
    global _DISCOVERED
    if _DISCOVERED:
        return
    import z_sight.models as _models_pkg
    _DISCOVERED = True

    for mod in pkgutil.iter_modules(_models_pkg.__path__):
        if not mod.ispkg:
            continue
        reg_name = f"z_sight.models.{mod.name}.register"
        try:
            importlib.import_module(reg_name)
        except ModuleNotFoundError as e:
            if e.name != reg_name:  # genuine import error inside register.py
                raise


def available_baselines() -> list[str]:
    """Sorted list of registered baseline names (triggers discovery)."""
    _ensure_discovered()
    return sorted(_REGISTRY)


def get_baseline(name: str) -> BaselineSpec:
    """Return the :class:`BaselineSpec` for *name* (raises ValueError if unknown)."""
    _ensure_discovered() # import all z_sight.models.<pkg>.register
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown baseline {name!r}. Available baselines: {sorted(_REGISTRY)}."
        )
    return _REGISTRY[name]()
