"""Config for the Z-sight model (Qwen MoT VLA).

Three layers:
  - ``ZSightConfig``       — frozen dataclass consumed by the model constructors
  - ``ZSightModelConfig``  — Pydantic config used inside experiment files (``.to_zsight_config()``)
  - ``ZSightLaunchConfig`` — ``LaunchConfig`` subclass so ``tyro.cli`` exposes ``--model.*``

The Qwen head geometry (num_heads / num_kv_heads / head_dim / num_layers /
rope mrope_section) is NOT stored here — it is read from the loaded HF Qwen config at
build time and the action / vision experts are sized to match it (so the joint attention
can concatenate Q/K/V across experts).

Design notes:
  - action expert uses **adaRMS** to inject the flow-matching timestep (the "aligned"
    mechanism shared with the vision expert).
  - ``state_input``
      * ``"discrete"`` (default): 256-bin digitization into the prompt text.
      * ``"continuous"``: the state is linearly projected to the BACKBONE
        width and scattered into a single placeholder token at the end of the user turn
    The suffix stream carries actions only in every combination.
  - image resolution is **fixed** (``image_size``, divisible by 28 = patch_size(14) *
    spatial_merge(2)) so every frame yields a constant Qwen-ViT token count.
  - MEM video encoder is supported (``use_mem_video_encoder``); see
    ``z_sight/mem_video_encoder.py`` for how the factorized space-time attention is
    injected into the Qwen ViT.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, Optional

from z_sight.config.config import LaunchConfig, ModelConfig

IMAGE_RESOLUTION = (224, 224)

# Placeholder the continuous state token is scattered into (same mechanism as the
# image placeholders).
STATE_PLACEHOLDER_TOKEN = "<|fim_pad|>"


def prepare_inference_config(
    model_cfg: ZSightModelConfig, *, device: str, compile_mode: str,
) -> ZSightModelConfig:
    """Keep saved compile settings and the existing torch DeltaNet serving default.

    Also resolves ``serve_prefix_graph`` / ``serve_step_graph`` (CUDA only; off under
    ``compile_mode="off"``; ``"graph"`` = eager kernels + fla experts under CUDA graphs).
    In ``auto`` mode on CUDA, a checkpoint saved without a compile mode is served
    under CUDA graphs (``reduce-overhead``): the torch DeltaNet denoise step is
    kernel-launch bound, so eager takes 4.0 s per 10-step infer on a G1 flow_fast
    checkpoint vs 252 ms under CUDA graphs. A saved compile mode still wins.
    """
    cuda = str(device).split(":", 1)[0] == "cuda"
    deltanet = model_cfg.expert_deltanet
    if compile_mode == "graph":
        # No torch.compile anywhere: the eager step (with the training-side fla kernels
        # unless the config pins "torch") and the prefix pass are each replayed from a
        # manually captured CUDA graph. Same kernels as eager -> eager numerics.
        if deltanet == "auto":
            deltanet = "fla"
        mode = None
    else:
        if deltanet == "auto":
            deltanet = "torch"
        if compile_mode == "auto":
            mode = model_cfg.pytorch_compile_mode if cuda else None
            if cuda and mode is None and deltanet == "torch":
                mode = "reduce-overhead"
        else:
            mode = None if compile_mode == "off" else compile_mode
    # ``off`` is the fully eager reference path (also what a bit-exactness check
    # compares against), so it disables both CUDA graphs as well.
    prefix_graph = model_cfg.serve_prefix_graph is not False and cuda and compile_mode != "off"
    step_graph = (
        model_cfg.serve_step_graph is not False and cuda and compile_mode != "off" and mode is None
    )
    return model_cfg.model_copy(update={
        "expert_deltanet": deltanet, "pytorch_compile_mode": mode,
        "serve_prefix_graph": prefix_graph, "serve_step_graph": step_graph,
    })


@dataclasses.dataclass(frozen=True)
class ZSightConfig:
    """Frozen model config consumed by ``ZSightModel`` / ``QwenWithExpertModel``."""

    # --- backbone ---
    qwen_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    # Local snapshot dir for from_pretrained (falls back to qwen_model_id / HF hub).
    pretrained_path: Optional[str] = None
    load_pretrained: bool = True

    # --- action / state ---
    # "flow"      -> flow-matching action expert (the existing path)
    # "fast"      -> actions as FAST tokens through the Qwen LM head; NO action expert
    #                (cheapest pure-FAST pretrain).
    # "flow_fast" -> BOTH in one forward : FAST CE
    #                trains the VLM, flow MSE trains the action expert, KI insulates;
    #                inference samples flow with the FAST span masked out.
    model_type: Literal["flow", "fast", "flow_fast"] = "flow"
    # state_input
    #   "discrete" (default): 256-bin state text in the prompt.
    #   "continuous": linear projection to the backbone width, scattered
    #     into one placeholder token at the end of the user turn.
    state_input: Literal["discrete", "continuous"] = "discrete"
    # Train-only, per-example dropout of the whole projected continuous state.
    # Keep the placeholder token; retained features are not rescaled.
    state_dropout_prob: float = 0.0
    # Dropped states become a LEARNED null token instead of zeros (psi0's
    # ``--model.state-null-token``). Zeros-initialised, so step 0 equals today's zeroing.
    # Train-only; requires state_input="continuous" and state_dropout_prob > 0.
    state_null_token: bool = False
    # State/action normalization written into the checkpoint config, so serving decodes alike:
    #   "quantile" (default): q01/q99 -> [-1, 1], no clipping.
    #   "bounds": stats min/max -> [-1, 1], clipped on encode AND decode (psi0 action_norm_type=bounds).
    state_action_norm: Literal["quantile", "bounds"] = "quantile"
    action_dim: int = 14
    # State input dim (may differ from action_dim; must equal the summed width of the
    # embodiment's state_keys). None -> falls back to action_dim. Only consumed by the
    # continuous prefix state token (state_input="continuous").
    state_dim: Optional[int] = None
    action_horizon: int = 16
    # Task-text token budget (the chat scaffold + image placeholder tokens are added
    # on top, at fixed per-embodiment positions).
    max_token_len: int = 128
    # Residual width of the action expert (its attention still projects to
    # backbone num_heads * head_dim, so it shares the joint attention geometry).
    action_expert_width: int = 1024
    # Rank of the low-rank adaRMS modulation map (cond -> r -> 3*dim). The modulation
    # only ever encodes one scalar (t / sigma), so a small rank loses nothing while
    adarms_cond_rank: int = 64
    # Qwen3.5 only: which Gated-DeltaNet implementation the EXPERT streams use.
    # Measured on 1 camera / batch 8 (per denoise step, and per training step):
    #   fla   : 120.9 ms infer  |  1174 ms train   <- best for TRAINING
    #   torch : 24.5 ms infer (compiled, 4.9x)  |  2901 ms train <- best for SERVING
    # The fla Triton kernels are opaque to Dynamo (custom ops + a compiler-disabled
    # fused norm), so a compiled denoise step breaks into dozens of graphs and never
    # gets CUDA-graphed; the pure-torch path is capturable but slow in eager, which is
    # what training runs. Hence: "auto" = fla, and Policy (serving, always compiled and
    # inference-only) flips to torch — see Policy.from_checkpoint.
    #   "auto" (default) -> "fla"
    #   "torch" -> pure-torch path; the compiled denoise step becomes capturable
    #   "fla"   -> Triton kernels (fast per-FLOP, but opaque to torch.compile)
    # The prefix/backbone always keeps the Triton kernels.
    expert_deltanet: Literal["auto", "fla", "torch"] = "auto"
    # model_type="fast" only: token budget reserved for the FAST action span (appended
    # after the assistant header; the fixed prompt total grows by this much).
    max_action_tokens: int = 256
    # model_type="fast" only: normalized actions are clipped to +-this before FAST
    # encoding. 1.0 is the FAST convention, but q01/q99 normalization leaves the
    # fastest ~2-3% of frames outside [-1, 1] by construction and clipping them
    # roughly doubles the supervision's reconstruction error on human hand48d data
    # (experiments/action_dist_analysis, milestone 2c); 1.5 recovers most of it at
    # ~zero token cost.
    fast_clip_bound: float = 1.0

    # --- images ---
    image_size: int = 224  # square side / native_height height; divisible by patch*merge (28 or 32)
    # "square": letterbox into image_size^2
    # "native_height": aspect-preserving resize to height=image_size, width snapped to the patch*merge multiple; 
    image_aspect: Literal["square", "native_height"] = "square"

    # --- train-only image augmentation (data chain) ---
    # Small viewpoint + lighting perturbations. All off by
    # default so existing configs/checkpoints are unchanged; the values are saved in
    # metadata.pt, so Policy.from_checkpoint rebuilds the matching eval chain.
    # Random aspect-preserving crop at linear scale U(image_aug_crop_scale, 1.0) with a
    # random position, non-wrist cameras only; eval CENTER-crops at the mean scale.
    # None disables. NOTE: geometric augmentation moves the camera without moving
    # camera-frame action targets (hand48d embodiments) -- keep it off for those mixes.
    image_aug_crop_scale: Optional[float] = None
    # Random in-plane rotation in +-degrees, non-wrist cameras only, train only. 0 disables.
    image_aug_rotation_deg: float = 0.0
    # Brightness 0.3 / contrast 0.4 / saturation 0.5 / hue 0.05 jitter, all cameras,
    # one draw shared across the history + future frame window, train only.
    image_aug_color_jitter: bool = False

    # --- vision expert (future-latent prediction) ---
    use_vision_expert: bool = False
    # None -> backbone out_hidden_size (the Qwen-ViT GT space).
    vision_expert_width: Optional[int] = None
    vision_expert_stride: int = 8  # predict every N action steps; must divide action_horizon
    vision_expert_loss_weight: float = 0.1
    # Current-frame conditioning of the view stream: reuse the prefix's (detached)
    vision_expert_frame_cond: bool = False
    # View-target normalization. "token" applies a per-token,
    # parameter-free LayerNorm (data2vec / I-JEPA-style) to BOTH the flow target and the
    # frame-cond latents: loss_view becomes scale-stationary under EMA-teacher drift and
    # the noise schedule sees unit-variance targets.
    vision_expert_target_norm: Literal["none", "token"] = "none"
    # flow_fast only: weight on the flow MSE next to the (unit-weight) FAST CE.
    flow_loss_weight: float = 1.0
    img_history_size: int = 1
    # Cold-start augmentation (needs img_history_size > 1): with this per-sample
    # probability, the k oldest history frames (k ~ U{1..history}) are replaced by
    # copies of the frame at index k, identically across ALL cameras; the current frame
    # and the vision-expert future GT are never touched. Deployment histories start as
    # repeats of the first observation and are not expert trajectories, so expert-only
    # training histories overfit. 0.0 disables. Train chain only.
    img_history_dup_prob: float = 0.0
    vision_tower_ema_decay: Optional[float] = None
    view_attn_drop: float = 0.1
    # Noise level of the view stream during training (flow / flow_fast):
    #   "independent": sigma_v ~ 1 - sigmoid(0.8 z - 0.8), drawn separately from the action
    #     time t. The joint sampler shares one tau for both streams, so training covers the
    #     whole (t, sigma_v) square while inference only walks its diagonal; the action
    #     stream also learns from pairs (noisy action, nearly clean future) it never sees.
    #   "coupled": sigma_v = t, the action's own noise level (the action timestep of a
    #     chunk is also its view timestep). Training then matches the
    #     sampler's shared tau exactly; the action loss's t distribution is unchanged.
    #   "coupled_floor" (alias "floor"): sigma_v = max(t, u) with u the independent draw. The
    #     action stream never sees a view cleaner than its own noise level (under "coupled" it
    #     reads a near-clean future at small t and learns to lean on it; at inference the view
    #     is self-generated), while the view loss still covers noise levels above the diagonal.
    view_noise_coupling: Literal["independent", "coupled", "coupled_floor", "floor"] = "independent"
    # Knowledge insulation: the expert streams
    # (view, and the action expert when present) attend the prefix K/V with gradients
    # detached — expert gradients never invade the VLM. The VLM is updated only by its
    # own prefix-stream objectives (e.g. FAST CE); in flow finetunes it therefore
    # receives no gradient at all, BY DESIGN. Set False explicitly if a config wants
    # expert losses to finetune the VLM.
    knowledge_insulation: bool = True
    # With knowledge_insulation=False: insulate ONLY the view stream. Its rows read the
    # prefix K/V detached, so the view loss cannot reach the VLM (with the vision tower
    # trainable, the tower would otherwise both encode the prefix and produce the view GT
    # and can collapse toward easily-predicted features); the action loss still finetunes
    # the VLM. No-op under full KI (already insulated) and at inference (no grad).
    view_knowledge_insulation: bool = False

    # --- MEM dense short-term video encoder ---
    # Factorized space-time attention injected into the Qwen ViT every
    # ``mem_video_temporal_stride`` blocks (see z_sight/mem_video_encoder.py).
    use_mem_video_encoder: bool = False
    # Which encoded frame enters the prefix / is used as vision-expert GT.
    # None -> every frame (prefix grows T x); -1 -> only the current (prefix) or
    # furthest-future (GT) frame, still computed with full temporal context.
    mem_video_target_frame_index: Optional[int] = None
    mem_video_temporal_stride: int = 4
    mem_video_rope_theta: float = 10000.0

    # --- runtime ---
    dtype: str = "bfloat16"
    pytorch_compile_mode: Optional[str] = None
    # Serving only: replay the eager prefix pass (ViT/MEM tower + prefill) from a
    # manually captured CUDA graph. Bit-identical to eager — the same kernels are
    # recorded and replayed — it just drops the per-kernel launch cost. None = auto:
    # ``prepare_inference_config`` (Policy) resolves it to True on CUDA and False under
    # ``compile_mode="off"``; a model built for training sees None and never captures.
    serve_prefix_graph: Optional[bool] = None
    # Serving only: when the denoise step is NOT torch.compiled (``pytorch_compile_mode``
    # None, e.g. ``compile_mode="graph"``), replay the eager step from a manually
    # captured CUDA graph (bit-identical to eager). None = auto, resolved like above.
    serve_step_graph: Optional[bool] = None

    # --- freeze flags ---
    freeze_vision_tower: bool = True
    freeze_language_model: bool = True
    freeze_action_expert: bool = False
    freeze_vision_expert: bool = False
    # Extra parameter-name substrings frozen on top of the flags (``wrapper.is_frozen``;
    # ``apply_freeze`` rejects a pattern that matches nothing). Use case: a
    # knowledge_insulation=False finetune whose only prefix-side learner should be
    # state_proj -- the prefix also owns ``view_role_emb`` (added to the prefix image
    # tokens), so list it here. The MEM encoder has no parameters of its own.
    freeze_patterns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.state_dropout_prob <= 1.0:
            raise ValueError(f"state_dropout_prob must be in [0, 1], got {self.state_dropout_prob}")
        if self.state_dropout_prob > 0.0 and self.state_input != "continuous":
            raise ValueError("state_dropout_prob requires state_input='continuous'")
        if self.state_null_token and not (
            self.state_input == "continuous" and self.state_dropout_prob > 0.0
        ):
            raise ValueError(
                "state_null_token requires state_input='continuous' and state_dropout_prob > 0"
            )
        if self.state_action_norm not in ("quantile", "bounds"):
            raise ValueError(
                f"state_action_norm must be 'quantile' or 'bounds', got {self.state_action_norm!r}"
            )
        if self.state_action_norm == "bounds" and self.model_type != "flow":
            raise ValueError(
                "state_action_norm='bounds' is wired for model_type='flow' only: the FAST "
                "tokenizer is fitted on quantile-normalized actions (scripts/fit_fast_tokenizer.py)"
            )
        if self.pytorch_compile_mode is not None and self.pytorch_compile_mode not in (
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ):
            raise ValueError(f"invalid pytorch_compile_mode {self.pytorch_compile_mode!r}")
        # image_size divisibility by the family's (patch * spatial_merge) is validated
        # at build time against the actual vision config (28 for Qwen2.5-VL, 32 for
        # Qwen3-VL / Qwen3.5) — see ZSightModel.__init__ / build_qwen_processor.
        if self.use_vision_expert and self.action_horizon % self.vision_expert_stride != 0:
            raise ValueError(
                f"action_horizon ({self.action_horizon}) must be divisible by "
                f"vision_expert_stride ({self.vision_expert_stride})"
            )
        if self.vision_expert_frame_cond and not self.use_vision_expert:
            raise ValueError("vision_expert_frame_cond requires use_vision_expert=True")
        if self.vision_expert_target_norm != "none" and not self.use_vision_expert:
            raise ValueError("vision_expert_target_norm requires use_vision_expert=True")
        if self.view_knowledge_insulation and not self.use_vision_expert:
            raise ValueError("view_knowledge_insulation requires use_vision_expert=True")
        if self.view_noise_coupling in ("coupled", "coupled_floor", "floor") and (
            not self.use_vision_expert or self.model_type == "fast"
        ):
            raise ValueError(
                f"view_noise_coupling={self.view_noise_coupling!r} ties the view noise to the action "
                "flow time: it needs use_vision_expert=True and an action expert (model_type flow / flow_fast)"
            )
        if not 0.0 <= self.img_history_dup_prob <= 1.0:
            raise ValueError(
                f"img_history_dup_prob must be in [0, 1], got {self.img_history_dup_prob}"
            )
        if self.img_history_dup_prob > 0.0 and self.img_history_size < 2:
            raise ValueError("img_history_dup_prob requires img_history_size >= 2")
        if self.image_aug_crop_scale is not None and not 0.0 < self.image_aug_crop_scale <= 1.0:
            raise ValueError(
                f"image_aug_crop_scale must be in (0, 1] or None, got {self.image_aug_crop_scale}"
            )
        if self.image_aug_rotation_deg < 0.0:
            raise ValueError(
                f"image_aug_rotation_deg must be >= 0, got {self.image_aug_rotation_deg}"
            )
        if self.use_mem_video_encoder and self.mem_video_temporal_stride <= 0:
            raise ValueError(
                f"mem_video_temporal_stride must be positive, got {self.mem_video_temporal_stride}"
            )
        if self.use_mem_video_encoder and self.img_history_size < 2 and not self.use_vision_expert:
            # T == 1 makes every temporal step a no-op (num_frames > 1 gates it), so the
            # MEM encoder would silently reduce to the plain per-frame tower.
            raise ValueError(
                "use_mem_video_encoder needs a temporal window: set img_history_size >= 2 "
                "(prefix history) and/or use_vision_expert=True (future frames)."
            )


class ZSightModelConfig(ModelConfig):
    """Pydantic config for the Z-sight model. Maps onto ``ZSightConfig``."""

    qwen_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    pretrained_path: Optional[str] = None
    load_pretrained: bool = True

    # "flow" -> flow-matching action expert; "fast" -> FAST tokens through the LM head.
    model_type: Literal["flow", "fast", "flow_fast"] = "flow"
    # Fitted FAST tokenizer; None -> the released universal FAST+ tokenizer.
    fast_tokenizer_path: Optional[str] = None
    # Preserve a FAST-pretrained tied embedding table when ablating its CE loss.
    # This only reserves the same token IDs/rows; pure flow still has no FAST loss.
    reserve_fast_tokens: bool = False
    flow_loss_weight: float = 1.0
    state_input: Literal["discrete", "continuous"] = "discrete"
    state_dropout_prob: float = 0.0
    state_null_token: bool = False
    state_action_norm: Literal["quantile", "bounds"] = "quantile"
    action_dim: int = 14
    state_dim: Optional[int] = None
    action_horizon: int = 16
    max_token_len: int = 128 # covers task text and state
    action_expert_width: int = 1024
    adarms_cond_rank: int = 64
    expert_deltanet: Literal["auto", "fla", "torch"] = "auto"
    max_action_tokens: int = 256 # covers only the FAST action span
    fast_clip_bound: float = 1.0 # clip normalized actions to +-this before FAST encoding

    image_size: int = IMAGE_RESOLUTION[0]
    image_aspect: Literal["square", "native_height"] = "square"
    # Train-only viewpoint/lighting augmentation; see ZSightConfig. Off by default.
    image_aug_crop_scale: Optional[float] = None
    image_aug_rotation_deg: float = 0.0
    image_aug_color_jitter: bool = False

    use_vision_expert: bool = False
    vision_expert_width: Optional[int] = None # fall back to the backbone out_hidden_size
    vision_expert_stride: int = 8
    vision_expert_loss_weight: float = 0.1
    vision_expert_frame_cond: bool = False
    vision_expert_target_norm: Literal["none", "token"] = "none"
    img_history_size: int = 1
    img_history_dup_prob: float = 0.0
    vision_tower_ema_decay: Optional[float] = None
    view_attn_drop: float = 0.1
    view_noise_coupling: Literal["independent", "coupled", "coupled_floor", "floor"] = "independent"  # see ZSightConfig
    knowledge_insulation: bool = True
    view_knowledge_insulation: bool = False  # see ZSightConfig

    use_mem_video_encoder: bool = False
    mem_video_target_frame_index: Optional[int] = None
    mem_video_temporal_stride: int = 4
    mem_video_rope_theta: float = 10000.0

    dtype: str = "bfloat16"
    pytorch_compile_mode: Optional[str] = None
    serve_prefix_graph: Optional[bool] = None  # serving only, None = auto; see ZSightConfig
    serve_step_graph: Optional[bool] = None    # serving only, None = auto; see ZSightConfig

    freeze_vision_tower: bool = True
    freeze_language_model: bool = True
    freeze_action_expert: bool = False
    freeze_vision_expert: bool = False
    freeze_patterns: tuple[str, ...] = ()  # extra frozen name substrings; see ZSightConfig

    def to_zsight_config(self) -> ZSightConfig:
        return ZSightConfig(
            qwen_model_id=self.qwen_model_id,
            pretrained_path=self.pretrained_path,
            load_pretrained=self.load_pretrained,
            model_type=self.model_type,
            flow_loss_weight=self.flow_loss_weight,
            state_input=self.state_input,
            state_dropout_prob=self.state_dropout_prob,
            state_null_token=self.state_null_token,
            state_action_norm=self.state_action_norm,
            action_dim=self.action_dim,
            state_dim=self.state_dim,
            action_horizon=self.action_horizon,
            max_token_len=self.max_token_len,
            action_expert_width=self.action_expert_width,
            adarms_cond_rank=self.adarms_cond_rank,
            expert_deltanet=self.expert_deltanet,
            max_action_tokens=self.max_action_tokens,
            fast_clip_bound=self.fast_clip_bound,
            image_size=self.image_size,
            image_aspect=self.image_aspect,
            image_aug_crop_scale=self.image_aug_crop_scale,
            image_aug_rotation_deg=self.image_aug_rotation_deg,
            image_aug_color_jitter=self.image_aug_color_jitter,
            use_vision_expert=self.use_vision_expert,
            vision_expert_width=self.vision_expert_width,
            vision_expert_stride=self.vision_expert_stride,
            vision_expert_loss_weight=self.vision_expert_loss_weight,
            vision_expert_frame_cond=self.vision_expert_frame_cond,
            vision_expert_target_norm=self.vision_expert_target_norm,
            img_history_size=self.img_history_size,
            img_history_dup_prob=self.img_history_dup_prob,
            vision_tower_ema_decay=self.vision_tower_ema_decay,
            view_attn_drop=self.view_attn_drop,
            view_noise_coupling=self.view_noise_coupling,
            knowledge_insulation=self.knowledge_insulation,
            view_knowledge_insulation=self.view_knowledge_insulation,
            use_mem_video_encoder=self.use_mem_video_encoder,
            mem_video_target_frame_index=self.mem_video_target_frame_index,
            mem_video_temporal_stride=self.mem_video_temporal_stride,
            mem_video_rope_theta=self.mem_video_rope_theta,
            dtype=self.dtype,
            pytorch_compile_mode=self.pytorch_compile_mode,
            serve_prefix_graph=self.serve_prefix_graph,
            serve_step_graph=self.serve_step_graph,
            freeze_vision_tower=self.freeze_vision_tower,
            freeze_language_model=self.freeze_language_model,
            freeze_action_expert=self.freeze_action_expert,
            freeze_vision_expert=self.freeze_vision_expert,
            freeze_patterns=tuple(self.freeze_patterns),
        )


class ZSightLaunchConfig(LaunchConfig):
    """LaunchConfig with the concrete Z-sight model type (exposes ``--model.*``)."""

    model: ZSightModelConfig
