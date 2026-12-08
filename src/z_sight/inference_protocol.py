"""Dependency-free seeded-serving modes validated for simulation evaluation."""

SIM_COMPILE_MODE = "reduce-overhead"
SIM_DENOISING_STEPS = 10
QWEN35_FLOW_SAMPLING = "z_sight_qwen35_flow"
SEEDED_INFERENCE_MODES = frozenset({"off", SIM_COMPILE_MODE})
SIM_EMBODIMENTS = frozenset({
    "libero_spatial_fastwam", "libero_object_fastwam", "libero_goal_fastwam",
    "libero_10_fastwam", "robotwin_fastwam",
})


def validate_sim_checkpoint_keys(summary: dict | None) -> None:
    """Require every inference tensor, allowing only unused saved EMA teachers."""
    if not isinstance(summary, dict) or set(summary) != {"missing", "unexpected"}:
        raise ValueError("SIM checkpoint is missing its actual weight-load key summary")
    if any(not isinstance(summary[key], list) or
           any(not isinstance(name, str) for name in summary[key])
           for key in ("missing", "unexpected")):
        raise ValueError("Invalid SIM checkpoint weight-load key summary")
    unexpected = [name for name in summary["unexpected"] if not name.startswith("vision_ema.")]
    if summary["missing"] or unexpected:
        raise ValueError(
            "SIM checkpoint did not load all inference tensors: "
            f"missing={summary['missing']}, unexpected_non_teacher={unexpected}"
        )


def supports_seeded_inference(compile_mode: str, sampling_family: str | None = None) -> bool:
    # Eager requests use the ordinary isolated RNG path. The compiled path was
    # validated on Qwen3.5 Flow/FAST+Flow's external diffusion-noise sampler;
    # do not silently extend that claim to other families or compilation modes.
    return compile_mode == "off" or (
        compile_mode == SIM_COMPILE_MODE and sampling_family == QWEN35_FLOW_SAMPLING
    )
