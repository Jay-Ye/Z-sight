"""QwenWithExpertModel — the Qwen2.5-VL Mixture-of-Transformers backbone adapter.

Reference implementation of the adapter contract in ``backbones/base.py``.

The prefix expert is a full **Qwen2.5-VL** VLM (native ViT + Qwen2.5 LLM) and the
action / vision experts are **Qwen2** decoder stacks sized to share Qwen's head geometry
(num_heads / num_kv_heads / head_dim / num_layers) so their Q/K/V concatenate with the
prefix's in one joint attention per layer.

Implementation notes:
  - prefix text path is ``prefix.model.language_model.layers``;
  - RoPE is Qwen **M-RoPE**: ``position_ids`` are ``(3, B, S)``, produced upstream by
    ``Qwen2_5_VLModel.get_rope_index`` (true 2D spatial positions for image tokens) for the
    prefix and sequential text-style positions (broadcast to all 3 sections) for the
    suffix/view streams;
  - adaRMS time-conditioning is injected by **swapping** the expert RMSNorms for
    :class:`~z_sight.models.vla.adarms.AdaRMSNorm` at build time (no transformers patch); the
    prefix norms stay stock and always receive ``cond=None``;
  - the prefix KV cache used at sampling time is built by our **own** manual prefix loop (so the
    caller-provided prompt mask — causal over the prefix, matching Qwen's pretrained
    decoder-only regime — is honored) and stored as a per-layer ``[(k, v), ...]`` list with
    RoPE already applied, and spliced into the joint path.

Slot order: 0 = prefix (Qwen2.5-VL), 1 = view (vision expert),
2 = action expert. A legacy 2-long ``inputs_embeds``/``adarms_cond`` means
``[prefix, action]`` and gets the view slot inserted.
The physical token order in the joint sequence follows the slot order:
``[prefix | view | action]`` — the view stream is blind to actions, the action stream
sees prefix + view + itself.

``knowledge_insulation`` (read from the config): the expert rows attend the prefix K/V
with gradients detached, so expert losses can never reach the VLM.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLConfig
from transformers.models.qwen2 import Qwen2Config, Qwen2Model
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb,
    eager_attention_forward,
)

from z_sight.models.vla.adarms import AdaRMSNorm, gated_residual


def _call_norm(norm: nn.Module, x: torch.Tensor, cond: Optional[torch.Tensor]):
    """Uniform (out, gate) interface over stock Qwen2RMSNorm and AdaRMSNorm."""
    if isinstance(norm, AdaRMSNorm):
        return norm(x, cond)
    return norm(x), None


class QwenWithExpertModel(nn.Module):
    def __init__(self, qcfg, hf_config: Optional[Qwen2_5_VLConfig] = None):
        super().__init__()
        self.qcfg = qcfg
        self.use_vision_expert = qcfg.use_vision_expert

        # ---- prefix: Qwen2.5-VL ----
        if hf_config is not None:
            self.prefix = Qwen2_5_VLForConditionalGeneration(hf_config)
        elif qcfg.load_pretrained:
            self.prefix = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                qcfg.pretrained_path or qcfg.qwen_model_id,
                attn_implementation="eager",
            )
        else:
            cfg = Qwen2_5_VLConfig.from_pretrained(qcfg.pretrained_path or qcfg.qwen_model_id)
            self.prefix = Qwen2_5_VLForConditionalGeneration(cfg)

        tcfg = self.prefix.config.text_config
        self.num_layers = tcfg.num_hidden_layers
        self.num_heads = tcfg.num_attention_heads
        self.num_kv_heads = tcfg.num_key_value_heads
        self.head_dim = getattr(tcfg, "head_dim", None) or (
            tcfg.hidden_size // tcfg.num_attention_heads
        )
        self.prefix_hidden = tcfg.hidden_size
        self.mrope_section = list(tcfg.rope_scaling["mrope_section"])
        self.rms_eps = tcfg.rms_norm_eps
        self.out_hidden = self.prefix.config.vision_config.out_hidden_size
        self.image_token_id = self.prefix.config.image_token_id
        vcfg = self.prefix.config.vision_config
        # px per merged token side: image_size must be divisible by this (28 for 2.5-VL).
        self.patch_multiple = vcfg.patch_size * vcfg.spatial_merge_size
        self.spatial_merge = int(vcfg.spatial_merge_size)
        self.supports_incremental_decode = True  # uniform attention: KV cache suffices

        # Rank of the low-rank adaRMS modulation map, shared by both experts.
        self.cond_rank = qcfg.adarms_cond_rank

        # ---- action expert (smaller residual width; same head geometry) ----
        self.with_action_expert = getattr(qcfg, "model_type", "flow") != "fast"
        self.action_width = qcfg.action_expert_width
        self.action_expert = None
        if self.with_action_expert:
            self.action_expert = self._build_expert(
                hidden=self.action_width,
                intermediate=3 * self.action_width,
                num_layers=self.num_layers,
            )
            _swap_expert_norms(self.action_expert, self.action_width, self.cond_rank)

        # ---- vision expert (width = ViT GT space; mirrors the LLM so it can copy weights) ----
        self.vision_width = qcfg.vision_expert_width or self.out_hidden
        self.vision_expert = None
        if self.use_vision_expert:
            self.vision_expert = self._build_expert(
                hidden=self.vision_width,
                intermediate=tcfg.intermediate_size if self.vision_width == tcfg.hidden_size else 3 * self.vision_width,
                num_layers=self.num_layers,
            )
            _swap_expert_norms(self.vision_expert, self.vision_width, self.cond_rank)

        self._assert_geometry()

        # Slot-index -> module lookup, order [prefix, view, action] (index 0 is
        # the prefix, handled separately via the _prefix_* properties); built once since
        # the experts never change after construction. Absent experts stay None.
        self._experts = [None, self.vision_expert, self.action_expert]

        # Mid-block view-stream dropout window [lo, hi); depends only on num_layers, fixed
        # at construction time.
        self._view_drop_lo = self.num_layers // 4
        self._view_drop_hi = self.num_layers * 3 // 4

        # Family-swappable eager attention fn (same signature in every Qwen family).
        self._eager_attn = eager_attention_forward

        # dtype: from_pretrained follows the checkpoint's stored dtype, so the
        # requested dtype has to be applied explicitly either way.
        if qcfg.dtype == "bfloat16":
            self.to(torch.bfloat16)
            _keep_adarms_float32(self)
        else:
            self.to(torch.float32)
        self.gradient_checkpointing = False

    # ------------------------------------------------------------------ #
    def _build_expert(self, hidden: int, intermediate: int, num_layers: int) -> Qwen2Model:
        cfg = Qwen2Config(
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_hidden_layers=num_layers,
            num_attention_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            head_dim=self.head_dim,  # explicit — else Qwen2 derives hidden//heads (wrong for small width)
            rms_norm_eps=self.rms_eps,
            vocab_size=8,  # embed_tokens is dropped; keep tiny
            max_position_embeddings=32768,
            attn_implementation="eager",
        )
        expert = Qwen2Model(cfg)
        expert.embed_tokens = None  # tokens enter as inputs_embeds; no lookup needed
        return expert

    def _assert_geometry(self) -> None:
        experts = [e for e in (self.action_expert, self.vision_expert) if e is not None]
        for e in experts:
            a = e.layers[0].self_attn
            assert a.head_dim == self.head_dim, f"expert head_dim {a.head_dim} != {self.head_dim}"
            assert e.config.num_key_value_heads == self.num_kv_heads
            assert e.config.num_attention_heads == self.num_heads
            assert len(e.layers) == self.num_layers

    # ------------------------------------------------------------------ #
    @property
    def _prefix_layers(self):
        return self.prefix.model.language_model.layers

    @property
    def _prefix_norm(self):
        return self.prefix.model.language_model.norm

    @property
    def _rotary_emb(self):
        return self.prefix.model.language_model.rotary_emb

    def _layer_for(self, expert_idx: int, layer_idx: int):
        if expert_idx == 0:
            return self._prefix_layers[layer_idx]
        return self._experts[expert_idx].layers[layer_idx]

    def _final_norm_for(self, expert_idx: int):
        if expert_idx == 0:
            return self._prefix_norm
        return self._experts[expert_idx].norm

    def embed_image(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list:
        """Qwen ViT encode -> list of (tokens, out_hidden) per image (see get_image_features).

        transformers 4.x returns the per-image split directly; 5.x wraps it in a
        ModelOutput whose ``pooler_output`` carries the split — accept both.
        """
        out = self.prefix.model.get_image_features(pixel_values, grid_thw)
        if hasattr(out, "pooler_output"):
            return list(out.pooler_output)
        return list(out)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.prefix.model.language_model.embed_tokens(tokens)

    # ------------------------------------------------------------------ #
    def _apply_rope(self, q, k, cos, sin):
        """Family hook: 2.5 uses sectioned multimodal RoPE; Qwen3 families override
        with the standard rotate (interleaving lives inside their rotary_emb)."""
        return apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.mrope_section)

    def _post_layer_prefix_hook(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        """Family hook applied to the PREFIX stream after each layer (qwen3_vl
        injects DeepStack features here). Default: identity."""
        return hidden

    # ------------------------------------------------------------------ #
    def _qkv(self, layer, hidden: torch.Tensor):
        sh = (*hidden.shape[:-1], -1, self.head_dim)
        attn = layer.self_attn
        q = attn.q_proj(hidden).view(sh).transpose(1, 2)
        k = attn.k_proj(hidden).view(sh).transpose(1, 2)
        v = attn.v_proj(hidden).view(sh).transpose(1, 2)
        return q, k, v

    # ------------------------------------------------------------------ #
    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,           # (3, B, S)
        past_key_values=None,                 # list[(k, v)] per layer, RoPE applied
        inputs_embeds: Optional[list] = None, # [prefix, view, action]; len 2 = [prefix, action]
        use_cache: bool = False,
        adarms_cond: Optional[list] = None,
        view_norm_q=None,
        view_norm_k=None,
        stream_pad_masks: Optional[list] = None,  # adapter contract; unused (uniform attention)
    ):
        del stream_pad_masks
        # Normalize to the 3-slot convention [prefix, view, action]; a legacy 2-long
        # list means [prefix, action] (no view slot).
        inputs_embeds = list(inputs_embeds)
        if len(inputs_embeds) == 2:
            inputs_embeds = [inputs_embeds[0], None, inputs_embeds[1]]
        if adarms_cond is None:
            adarms_cond = [None] * 3
        else:
            adarms_cond = list(adarms_cond)
            if len(adarms_cond) == 2:
                adarms_cond = [adarms_cond[0], None, adarms_cond[1]]
        n = len(inputs_embeds)
        # Cast every input stream to the backbone dtype (experts/prefix are bf16 in prod;
        # the model's float32 heads produce float32 embeds). adarms_cond stays as-is —
        # AdaRMSNorm casts it to its own dtype internally.
        bb_dtype = self._prefix_layers[0].self_attn.q_proj.weight.dtype
        inputs_embeds = [e.to(bb_dtype) if e is not None else None for e in inputs_embeds]
        active = [i for i, e in enumerate(inputs_embeds) if e is not None]

        # ---- prefix-only: manual loop, build per-layer KV cache (RoPE applied) ----
        if active == [0]:
            return self._prefix_forward(
                inputs_embeds, attention_mask, position_ids, use_cache, n,
                past_key_values=past_key_values,
            )

        # ---- joint: concat experts per layer, one attention, split back ----
        return self._joint_forward(
            inputs_embeds, attention_mask, position_ids, past_key_values,
            adarms_cond, view_norm_q, view_norm_k, n,
        )

    def _prefix_forward(
        self, inputs_embeds, attention_mask, position_ids, use_cache, n,
        past_key_values=None,
    ):
        """Prefix-only forward. ``past_key_values`` (per-layer ``[(k, v), ...]``, RoPE
        applied) supports the FAST greedy-decode loop: cached K/V are prepended and the
        returned cache carries the concatenation, so each step extends the cache."""
        hidden = inputs_embeds[0]
        B, Sp = hidden.shape[0], hidden.shape[1]
        cos, sin = self._rotary_emb(hidden, position_ids)
        cache: list = []

        def layer_step(li, hidden):
            layer = self._prefix_layers[li]
            residual = hidden
            normed, _ = _call_norm(layer.input_layernorm, hidden, None)
            q, k, v = self._qkv(layer, normed)
            q, k = self._apply_rope(q, k, cos, sin)
            if past_key_values is not None:
                ck, cv = past_key_values[li]
                k = torch.cat([ck.to(k.dtype), k], dim=2)
                v = torch.cat([cv.to(v.dtype), v], dim=2)
            attn, _ = self._eager_attn(
                layer.self_attn, q, k, v, attention_mask, layer.self_attn.scaling
            )
            attn = attn.reshape(B, Sp, self.num_heads * self.head_dim).to(layer.self_attn.o_proj.weight.dtype)
            hidden = residual + layer.self_attn.o_proj(attn)
            residual = hidden
            normed, _ = _call_norm(layer.post_attention_layernorm, hidden, None)
            hidden = residual + layer.mlp(normed)
            hidden = self._post_layer_prefix_hook(li, hidden)
            return hidden, k, v

        # z-sight-fast (no vision expert) trains through THIS path, so it needs gradient
        # checkpointing too; the cache path is inference-only and skips it.
        use_ckpt = self.gradient_checkpointing and self.training and not use_cache
        for li in range(self.num_layers):
            if use_ckpt:
                hidden, k, v = torch.utils.checkpoint.checkpoint(
                    layer_step, li, hidden, use_reentrant=False, preserve_rng_state=False
                )
            else:
                hidden, k, v = layer_step(li, hidden)
            if use_cache:
                cache.append((k, v))
        if use_ckpt:
            final = torch.utils.checkpoint.checkpoint(
                lambda h: _call_norm(self._prefix_norm, h, None)[0], hidden,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            final, _ = _call_norm(self._prefix_norm, hidden, None)
        out = [None] * n
        out[0] = final
        return out, (cache if use_cache else None)

    def _joint_forward(
        self, inputs_embeds, attention_mask, position_ids, past_key_values,
        adarms_cond, view_norm_q, view_norm_k, n,
    ):
        # reference tensor for rotary dtype/device
        ref = next(e for e in inputs_embeds if e is not None)
        cos, sin = self._rotary_emb(ref, position_ids)
        scaling = self._prefix_layers[0].self_attn.scaling
        # Whether the view stream (slot 1) is present *and* its mid-block dropout is armed
        # for this call — invariant across layers, so computed once instead of per-layer.
        view_drop_active = (
            inputs_embeds[1] is not None
            and self.qcfg.view_attn_drop > 0.0 and self.training
        )
        # Knowledge insulation: expert rows read the prefix K/V detached, so expert
        # losses never reach the VLM. Only meaningful when the prefix stream is live
        # (training joint forward); the cached-prefix inference path runs under no_grad.
        ki_active = (
            getattr(self.qcfg, "knowledge_insulation", True)
            and torch.is_grad_enabled()
            and inputs_embeds[0] is not None
        )
        # View-only KI (``view_knowledge_insulation``): only the view rows read the prefix
        # K/V detached; prefix and action rows stay live (see the qwen3_5 adapter).
        view_ki_active = (
            not ki_active
            and getattr(self.qcfg, "view_knowledge_insulation", False)
            and torch.is_grad_enabled()
            and inputs_embeds[0] is not None
            and inputs_embeds[1] is not None
        )

        def layer_step(li, embeds, in_drop_window):
            active = [(i, embeds[i], adarms_cond[i]) for i in range(n) if embeds[i] is not None]
            qs, ks, vs, gates, residuals = [], [], [], [], []
            for i, h, cond_i in active:
                layer = self._layer_for(i, li)
                normed, gate = _call_norm(layer.input_layernorm, h, cond_i)
                gates.append(gate)
                residuals.append(h)
                q, k, v = self._qkv(layer, normed)
                if i == 1 and view_norm_q is not None:
                    q = view_norm_q(q)
                    k = view_norm_k(k)
                qs.append(q); ks.append(k); vs.append(v)
            q = torch.cat(qs, dim=2); k = torch.cat(ks, dim=2); v = torch.cat(vs, dim=2)
            q, k = self._apply_rope(q, k, cos, sin)
            # splice cached prefix KV (inference joint-with-cache path)
            if past_key_values is not None and inputs_embeds[0] is None:
                ck, cv = past_key_values[li]
                k = torch.cat([ck.to(k.dtype), k], dim=2)
                v = torch.cat([cv.to(v.dtype), v], dim=2)
            B = q.shape[0]
            attn_module = self._prefix_layers[li].self_attn
            S_p = embeds[0].shape[1] if embeds[0] is not None else 0
            if ki_active and 0 < S_p < q.shape[2]:
                # Prefix rows keep live K/V; expert rows read the prefix K/V detached
                k_ki = torch.cat([k[:, :, :S_p].detach(), k[:, :, S_p:]], dim=2)
                v_ki = torch.cat([v[:, :, :S_p].detach(), v[:, :, S_p:]], dim=2)
                att_p, _ = self._eager_attn(
                    attn_module, q[:, :, :S_p], k, v, attention_mask[:, :, :S_p, :], scaling
                )
                att_e, _ = self._eager_attn(
                    attn_module, q[:, :, S_p:], k_ki, v_ki, attention_mask[:, :, S_p:, :], scaling
                )
                attn = torch.cat([att_p, att_e], dim=1)
            elif view_ki_active and S_p > 0:
                v_end = S_p + embeds[1].shape[1]
                k_ki = torch.cat([k[:, :, :S_p].detach(), k[:, :, S_p:]], dim=2)
                v_ki = torch.cat([v[:, :, :S_p].detach(), v[:, :, S_p:]], dim=2)
                parts = [
                    self._eager_attn(
                        attn_module, q[:, :, :S_p], k, v, attention_mask[:, :, :S_p, :], scaling
                    )[0],
                    self._eager_attn(
                        attn_module, q[:, :, S_p:v_end], k_ki, v_ki,
                        attention_mask[:, :, S_p:v_end, :], scaling,
                    )[0],
                ]
                if v_end < q.shape[2]:
                    parts.append(self._eager_attn(
                        attn_module, q[:, :, v_end:], k, v, attention_mask[:, :, v_end:, :], scaling
                    )[0])
                attn = torch.cat(parts, dim=1)
            else:
                attn, _ = self._eager_attn(
                    attn_module, q, k, v, attention_mask, scaling
                )
            attn = attn.reshape(B, -1, self.num_heads * self.head_dim)
            new_embeds = [None] * n
            start = 0
            for ai, (i, h, cond_i) in enumerate(active):
                layer = self._layer_for(i, li)
                end = start + h.shape[1]
                o = layer.self_attn.o_proj(attn[:, start:end].to(layer.self_attn.o_proj.weight.dtype))
                if i == 1 and in_drop_window:
                    o = F.dropout(o, p=self.qcfg.view_attn_drop)
                x = gated_residual(residuals[ai], o, gates[ai])
                after = x
                normed2, gate2 = _call_norm(layer.post_attention_layernorm, x, cond_i)
                m = layer.mlp(normed2)
                if i == 1 and in_drop_window:
                    m = F.dropout(m, p=self.qcfg.view_attn_drop)
                x = gated_residual(after, m, gate2)
                if i == 0:
                    x = self._post_layer_prefix_hook(li, x)
                new_embeds[i] = x
                start = end
            return new_embeds

        embeds = list(inputs_embeds)
        for li in range(self.num_layers):
            in_drop_window = view_drop_active and self._view_drop_lo <= li < self._view_drop_hi
            if self.gradient_checkpointing and self.training:
                # layer_step applies dropout only when in_drop_window (view-stream mid-block);
                # when it does, the backward-pass recompute must draw the same mask as the
                # original forward, or the gradients won't correspond to the loss that was
                # actually computed — preserve_rng_state=True saves/restores RNG state around
                # the recompute to guarantee this. Layers/configs that never touch
                # dropout (action-only configs, or layers outside the drop window) skip the
                # RNG save/restore entirely since it would buy nothing there.
                embeds = torch.utils.checkpoint.checkpoint(
                    layer_step, li, embeds, in_drop_window,
                    use_reentrant=False, preserve_rng_state=in_drop_window,
                )
            else:
                embeds = layer_step(li, embeds, in_drop_window)

        def final_norms(embeds_list):
            outs = [None] * n
            for i in range(n):
                if embeds_list[i] is None:
                    continue
                outs[i], _ = _call_norm(self._final_norm_for(i), embeds_list[i], adarms_cond[i])
            return outs

        if self.gradient_checkpointing and self.training:
            # AdaRMSNorm computes in fp32, so the un-checkpointed final norms would pin
            # several fp32 (B, S, W) intermediates per stream. No dropout inside ->
            # preserve_rng_state buys nothing.
            out = torch.utils.checkpoint.checkpoint(
                final_norms, embeds, use_reentrant=False, preserve_rng_state=False
            )
        else:
            out = final_norms(embeds)
        return out, None

    def build_mem_video_encoder(self, temporal_stride: int, rope_theta: float):
        from z_sight.models.vla.mem_video_encoder import QwenMEMVideoEncoder

        return QwenMEMVideoEncoder(temporal_stride, rope_theta)

    def init_vision_from_backbone(self) -> None:
        """Adapter-contract alias for :meth:`init_vision_from_qwen`."""
        self.init_vision_from_qwen()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def init_vision_from_qwen(self) -> None:
        """Copy the Qwen LLM per-layer weights into the vision expert (no-op at init).

        Requires ``vision_width == LLM hidden`` (so q/k/v/o/mlp shapes match). The adaRMS
        modulation is left zero-init so the vision expert acts as identity at start.
        """
        if self.vision_expert is None:
            raise RuntimeError("vision_expert not built")
        if self.vision_width != self.prefix_hidden:
            # widths differ -> can't copy; leave random init.
            return
        src_layers = self._prefix_layers
        dst_layers = self.vision_expert.layers
        for s, d in zip(src_layers, dst_layers, strict=True):
            d.self_attn.q_proj.load_state_dict(s.self_attn.q_proj.state_dict())
            d.self_attn.k_proj.load_state_dict(s.self_attn.k_proj.state_dict())
            d.self_attn.v_proj.load_state_dict(s.self_attn.v_proj.state_dict())
            d.self_attn.o_proj.load_state_dict(s.self_attn.o_proj.state_dict())
            d.mlp.load_state_dict(s.mlp.state_dict())
            for attr in ("input_layernorm", "post_attention_layernorm"):
                getattr(d, attr).weight.data.copy_(getattr(s, attr).weight.data)
        self.vision_expert.norm.weight.data.copy_(self._prefix_norm.weight.data)


def _swap_expert_norms(expert, cond_dim: int, cond_rank: int = 64) -> None:
    """Replace an expert's RMSNorms with AdaRMSNorm (copies scale; adaLN-zero modulation).

    ``cond_rank`` is the rank of the low-rank modulation map (see adarms.py)."""
    for layer in expert.layers:
        layer.input_layernorm = AdaRMSNorm.from_rmsnorm(layer.input_layernorm, cond_dim, cond_rank)
        layer.post_attention_layernorm = AdaRMSNorm.from_rmsnorm(
            layer.post_attention_layernorm, cond_dim, cond_rank
        )
    expert.norm = AdaRMSNorm.from_rmsnorm(expert.norm, cond_dim, cond_rank)


def _keep_adarms_float32(model: nn.Module) -> None:
    """Protect adaRMS time-conditioning norms from the whole-model bf16 cast.
    """
    for m in model.modules():
        if isinstance(m, AdaRMSNorm):
            m.to(torch.float32)
    # Also pin the stock norms (incl. the VLM prefix's) to fp32. Low numeric impact (HF
    # RMSNorm upcasts internally) but keeps the scale weights at full precision.
    for name, param in model.named_parameters():
        if any(s in name for s in ("input_layernorm", "post_attention_layernorm", ".norm.")) \
                and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32)
