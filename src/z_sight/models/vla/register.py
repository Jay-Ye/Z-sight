"""Self-registration of the Z-sight model family (imported by registry discovery)."""

from __future__ import annotations

from z_sight.config.registry import BaselineSpec, register_baseline


@register_baseline("z_sight")
def _z_sight_spec() -> BaselineSpec:
    from z_sight.models.vla.config import ZSightLaunchConfig, prepare_inference_config
    from z_sight.models.vla.wrapper import (
        ZSightWrapper,
        build_qwen_model,
        build_qwen_processor,
    )
    from z_sight.trainers.base import Trainer

    return BaselineSpec(
        name="z_sight",
        wrapper_cls=ZSightWrapper,
        trainer_cls=Trainer,
        build_model=build_qwen_model,
        build_processor=build_qwen_processor,
        launch_config_cls=ZSightLaunchConfig,
        prepare_inference_config=prepare_inference_config,
    )
