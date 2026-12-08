"""Backbone adapter dispatch + the (duck-typed) adapter contract.

One model, N Qwen VLM families. All model math (`flow_model`,
`fast_model`), the transforms/processor prompt contract, the wrapper and the
config axes are family-agnostic; ONLY the MoT backbone adapter differs. Each adapter
module lazy-imports its transformers classes so the package imports cleanly on venvs
that lack that family (qwen2_5_vl needs transformers>=4.49; qwen3_vl >=4.57;
qwen3_5 >=5.2).

Adapter contract (duck-typed; ``Qwen2_5VLWithExpertModel`` is the reference):

  attrs:    prefix (ForConditionalGeneration), action_expert, vision_expert,
            num_layers / num_heads / num_kv_heads / head_dim,
            prefix_hidden / out_hidden / action_width / vision_width,
            image_token_id, with_action_expert, use_vision_expert,
            gradient_checkpointing, patch_multiple (ViT patch * spatial merge, px),
            supports_incremental_decode (False when linear-attention layers make
            token-by-token decode need a recurrent cache we don't thread yet)
  methods:  forward(attention_mask, position_ids, past_key_values, inputs_embeds
                    =[prefix, view, action], use_cache, adarms_cond,
                    view_norm_q/view_norm_k, stream_pad_masks=None),
            embed_image(pixel_values, grid_thw), embed_language_tokens(ids),
            init_vision_from_backbone(), build_mem_video_encoder(stride, rope_theta)
  via prefix: prefix.model.get_rope_index, prefix.model.visual, prefix.lm_head,
            prefix.config (vision_config / text_config / image_token_id)

``stream_pad_masks`` ([prefix, view, action] 2D bool masks, or None entries) is only
consumed by hybrid families whose linear-attention layers run each stream
independently and need a per-stream padding mask; full-attention families ignore it.
"""

from __future__ import annotations

from typing import Optional


# HF config.model_type -> adapter module (lazy) + class name.
_FAMILIES = {
    "qwen2_5_vl": ("z_sight.models.vla.backbones.qwen2_5_vl", "QwenWithExpertModel"),
    "qwen3_vl": ("z_sight.models.vla.backbones.qwen3_vl", "Qwen3VLWithExpertModel"),
    "qwen3_5": ("z_sight.models.vla.backbones.qwen3_5", "Qwen3_5WithExpertModel"),
}


def resolve_family(qcfg, hf_config=None) -> str:
    """HF ``config.model_type`` of the target checkpoint -> adapter family key."""
    if hf_config is not None:
        model_type = hf_config.model_type
    else:
        from transformers import AutoConfig

        model_type = AutoConfig.from_pretrained(
            qcfg.pretrained_path or qcfg.qwen_model_id
        ).model_type
    if model_type not in _FAMILIES:
        raise ValueError(
            f"Unsupported Qwen family {model_type!r}; supported: {sorted(_FAMILIES)}"
        )
    return model_type


def build_backbone(qcfg, hf_config=None):
    """Instantiate the family adapter for ``qcfg`` (dispatch on HF model_type)."""
    import importlib

    family = resolve_family(qcfg, hf_config)
    module_name, cls_name = _FAMILIES[family]
    cls = getattr(importlib.import_module(module_name), cls_name)
    return cls(qcfg, hf_config=hf_config)


def call_norm(norm, x, cond: Optional[object]):
    """Uniform (out, gate) interface over stock RMSNorm and AdaRMSNorm (any family)."""
    from z_sight.models.vla.adarms import AdaRMSNorm

    if isinstance(norm, AdaRMSNorm):
        return norm(x, cond)
    return norm(x), None
