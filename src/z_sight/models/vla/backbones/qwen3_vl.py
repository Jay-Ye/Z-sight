"""Qwen3-VL backbone adapter.

Subclasses the Qwen2.5-VL adapter — the text stack is uniformly full-attention, so the
whole MoT layer loop is inherited. Family deltas:

  - per-head **q/k norm** in the attention projections (``_qkv`` override);
  - **interleaved M-RoPE**: the interleaving lives inside the family rotary embedding,
    so ``_apply_rope`` is the plain rotate (no mrope_section split);
  - **DeepStack**: the ViT emits per-tap merged features; ``embed_image_with_taps`` /
    the Qwen3 MEM encoder return them, ``ZSightModel.embed_prefix`` stashes them here
    (``stash_deepstack``), and ``_post_layer_prefix_hook`` adds tap ``i`` to the prefix
    stream's image positions after layer ``i`` — matching Qwen3VLTextModel's injection.

Requires transformers >= 4.57 (lazy family imports at construction).
"""

from __future__ import annotations

import copy
import torch

from z_sight.models.vla.backbones.qwen2_5_vl import (
    QwenWithExpertModel,
    _keep_adarms_float32,
    _swap_expert_norms,
)


class Qwen3VLWithExpertModel(QwenWithExpertModel):
    def __init__(self, qcfg, hf_config=None):
        from transformers.models.qwen3_vl import (
            Qwen3VLForConditionalGeneration,
            Qwen3VLTextModel,
        )
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            apply_rotary_pos_emb,
            eager_attention_forward,
        )

        # nn.Module init only — the parent __init__ is 2.5-specific, so the build is
        # replicated here with the family classes (structure kept 1:1).
        torch.nn.Module.__init__(self)
        self.qcfg = qcfg
        self.use_vision_expert = qcfg.use_vision_expert
        self.with_action_expert = getattr(qcfg, "model_type", "flow") != "fast"
        self._apply_rope_fn = apply_rotary_pos_emb

        if hf_config is not None:
            self.prefix = Qwen3VLForConditionalGeneration(hf_config)
        elif qcfg.load_pretrained:
            self.prefix = Qwen3VLForConditionalGeneration.from_pretrained(
                qcfg.pretrained_path or qcfg.qwen_model_id, attn_implementation="eager",
            )
        else:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(qcfg.pretrained_path or qcfg.qwen_model_id)
            self.prefix = Qwen3VLForConditionalGeneration(cfg)

        tcfg = self.prefix.config.text_config
        self.num_layers = tcfg.num_hidden_layers
        self.num_heads = tcfg.num_attention_heads
        self.num_kv_heads = tcfg.num_key_value_heads
        self.head_dim = getattr(tcfg, "head_dim", None) or (
            tcfg.hidden_size // tcfg.num_attention_heads
        )
        self.prefix_hidden = tcfg.hidden_size
        self.mrope_section = None  # interleaving lives inside the family rotary emb
        self.rms_eps = tcfg.rms_norm_eps
        self.out_hidden = self.prefix.config.vision_config.out_hidden_size
        self.image_token_id = self.prefix.config.image_token_id
        vcfg = self.prefix.config.vision_config
        self.patch_multiple = vcfg.patch_size * vcfg.spatial_merge_size
        self.spatial_merge = int(vcfg.spatial_merge_size)
        self.supports_incremental_decode = True

        def build_expert(hidden: int, intermediate: int) -> Qwen3VLTextModel:
            cfg = copy.deepcopy(tcfg)
            cfg.hidden_size = hidden
            cfg.intermediate_size = intermediate
            cfg.head_dim = self.head_dim
            cfg.vocab_size = 8
            cfg._attn_implementation = "eager"
            expert = Qwen3VLTextModel(cfg)
            expert.embed_tokens = None
            return expert

        self.cond_rank = qcfg.adarms_cond_rank
        self.action_width = qcfg.action_expert_width
        self.action_expert = None
        if self.with_action_expert:
            self.action_expert = build_expert(self.action_width, 3 * self.action_width)
            _swap_expert_norms(self.action_expert, self.action_width, self.cond_rank)

        self.vision_width = qcfg.vision_expert_width or self.out_hidden
        self.vision_expert = None
        if self.use_vision_expert:
            self.vision_expert = build_expert(
                self.vision_width,
                tcfg.intermediate_size if self.vision_width == tcfg.hidden_size else 3 * self.vision_width,
            )
            _swap_expert_norms(self.vision_expert, self.vision_width, self.cond_rank)

        self._assert_geometry()
        self._experts = [None, self.vision_expert, self.action_expert]
        self._view_drop_lo = self.num_layers // 4
        self._view_drop_hi = self.num_layers * 3 // 4
        self._eager_attn = eager_attention_forward
        self._pending_deepstack = None

        # from_pretrained follows the checkpoint's stored dtype (bf16 on the hub),
        # so the requested dtype has to be applied explicitly either way.
        if qcfg.dtype == "bfloat16":
            self.to(torch.bfloat16)
            _keep_adarms_float32(self)
        else:
            self.to(torch.float32)
        self.gradient_checkpointing = False

    # ---- family deltas ------------------------------------------------ #
    def _apply_rope(self, q, k, cos, sin):
        return self._apply_rope_fn(q, k, cos, sin, unsqueeze_dim=1)

    def _qkv(self, layer, hidden: torch.Tensor):
        attn = layer.self_attn
        sh = (*hidden.shape[:-1], -1, self.head_dim)
        q = attn.q_norm(attn.q_proj(hidden).view(sh)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(sh)).transpose(1, 2)
        v = attn.v_proj(hidden).view(sh).transpose(1, 2)
        return q, k, v

    # ---- DeepStack ----------------------------------------------------- #
    def stash_deepstack(self, taps: list, is_img: torch.Tensor) -> None:
        """Called by ``ZSightModel.embed_prefix``; consumed layer-by-layer in the loop."""
        self._pending_deepstack = (taps, is_img)

    def _post_layer_prefix_hook(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        # The stash is OVERWRITTEN by the next embed_prefix, never cleared here: under
        # gradient checkpointing the backward-pass recompute re-runs this hook and must
        # still see the same taps. Cached-prefix denoise steps never call the hook
        # (prefix slot is None), so a stale stash is never consumed.
        if self._pending_deepstack is None:
            return hidden
        taps, is_img = self._pending_deepstack
        # Inject only on full-prompt forwards: incremental decode steps (seq len 1) and
        # any other shape mismatch mean the stash belongs to a different sequence.
        if layer_idx >= len(taps) or hidden.shape[1] != is_img.shape[1]:
            return hidden
        tap = taps[layer_idx].to(hidden.dtype)
        return hidden.masked_scatter(
            is_img.unsqueeze(-1),
            hidden[is_img] + tap.reshape(-1, tap.shape[-1]),
        )

    def embed_image_with_taps(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        """ViT encode -> (list of (P_merged, D) per image, per-tap flat features)."""
        out = self.prefix.model.visual(pixel_values, grid_thw)
        feats = out.pooler_output
        n_imgs = grid_thw.shape[0]
        per_img = list(feats.view(n_imgs, feats.shape[0] // n_imgs, -1))
        taps = [t.view(n_imgs, t.shape[0] // n_imgs, -1) for t in (out.deepstack_features or [])]
        return per_img, taps

    def embed_image(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list:
        return self.embed_image_with_taps(pixel_values, grid_thw)[0]

    def build_mem_video_encoder(self, temporal_stride: int, rope_theta: float):
        from z_sight.models.vla.mem_video_encoder_qwen3 import Qwen3MEMVideoEncoder

        return Qwen3MEMVideoEncoder(temporal_stride, rope_theta)

    # ---- vision-expert seeding ----------------------------------------- #
    @torch.no_grad()
    def init_vision_from_qwen(self) -> None:
        """Copy LLM layers into the vision expert (q/k norms included via state_dict)."""
        if self.vision_expert is None:
            raise RuntimeError("vision_expert not built")
        if self.vision_width != self.prefix_hidden:
            return
        for s, d in zip(self._prefix_layers, self.vision_expert.layers, strict=True):
            d.self_attn.load_state_dict(s.self_attn.state_dict())
            d.mlp.load_state_dict(s.mlp.state_dict())
            for attr in ("input_layernorm", "post_attention_layernorm"):
                getattr(d, attr).weight.data.copy_(getattr(s, attr).weight.data)
        self.vision_expert.norm.weight.data.copy_(self._prefix_norm.weight.data)
