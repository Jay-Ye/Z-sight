"""Qwen3.5 backbone adapter — hybrid Gated-DeltaNet / full-attention MoT.

Qwen3.5 interleaves ~3 Gated DeltaNet (linear-attention) layers per full-attention
layer (``text_config.layer_types``). The MoT consequences (mirrors InternVLA-A1.5):

  - streams couple ONLY at full-attention layers (joint concat, like the 2.5 adapter,
    plus Qwen3.5's per-head q/k norm and the output gate: q_proj emits [q || gate] and
    the attention output is ``attn * sigmoid(gate)`` before o_proj);
  - DeltaNet layers run each stream INDEPENDENTLY (the recurrent state cannot be
    shared), each with its own 2D padding mask (``stream_pad_masks``) — knowledge
    insulation is structural there; at full-attn layers KI uses the same detached
    prefix-K/V split as the 2.5 adapter;
  - the sampling cache is per layer type: full-attn layers store (k, v), DeltaNet layers
    store the PREFIX stream's recurrent state (conv + state matrix, in HF's
    ``Qwen3_5DynamicCache``). The suffix/view streams need no prefix state at a DeltaNet
    layer — they never saw it in training either — so only stream 0 threads a cache, and
    token-by-token FAST decode resumes from it instead of recomputing the prompt.

Requires transformers >= 5.2 (lazy-imported); kernels (fla / causal_conv1d) are
optional — HF falls back to pure-torch DeltaNet.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

import logging

from z_sight.models.vla.adarms import AdaRMSNorm, gated_residual

logger = logging.getLogger(__name__)
from z_sight.models.vla.backbones.base import call_norm
from z_sight.models.vla.backbones.qwen2_5_vl import (
    _keep_adarms_float32,
    _swap_expert_norms,
)


def _use_compilable_deltanet(expert) -> int:
    """Swap an expert's Gated-DeltaNet layers onto the pure-torch path.

    ``fla``'s Triton kernels and its ``FusedRMSNormGated`` are opaque to Dynamo (the
    kernels are custom ops without a traceable path; the fused norm is explicitly
    ``torch.compiler.disable()``d), so a compiled denoise step breaks into dozens of
    graphs and CUDA graphs never capture it — the expert streams then pay full
    kernel-launch latency on 30-50 token sequences, which is where the whole cost is.
    HF ships pure-torch equivalents of exactly these pieces (they are the no-fla
    fallback), so pointing the EXPERTS at them makes the step capturable. The prefix /
    backbone keeps the Triton kernels: it runs once per inference on a much longer
    sequence, where kernel efficiency beats launch overhead.

    Returns the number of layers switched. State-dict keys are unchanged (both norms
    expose a single ``weight``), so checkpoints stay compatible.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNormGated,
        torch_causal_conv1d_update,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    n = 0
    for layer in expert.layers:
        if layer.layer_type != "linear_attention":
            continue
        la = layer.linear_attn
        if not isinstance(la.norm, Qwen3_5RMSNormGated):
            src = la.norm
            norm = Qwen3_5RMSNormGated(src.weight.shape[0], eps=getattr(src, "eps", 1e-6))
            with torch.no_grad():
                norm.weight.copy_(src.weight.detach())
            la.norm = norm.to(device=src.weight.device, dtype=src.weight.dtype)
        la.causal_conv1d_fn = None            # -> F.silu(self.conv1d(x)), compilable
        la.causal_conv1d_update = torch_causal_conv1d_update
        la.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        la.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
        n += 1
    return n


class Qwen3_5WithExpertModel(nn.Module):
    def __init__(self, qcfg, hf_config=None):
        super().__init__()
        from transformers.models.qwen3_5 import (
            Qwen3_5ForConditionalGeneration,
            Qwen3_5TextModel,
        )

        self.qcfg = qcfg
        self.use_vision_expert = qcfg.use_vision_expert
        self.with_action_expert = getattr(qcfg, "model_type", "flow") != "fast"

        if hf_config is not None:
            self.prefix = Qwen3_5ForConditionalGeneration(hf_config)
        elif qcfg.load_pretrained:
            self.prefix = Qwen3_5ForConditionalGeneration.from_pretrained(
                qcfg.pretrained_path or qcfg.qwen_model_id, attn_implementation="eager",
            )
        else:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(qcfg.pretrained_path or qcfg.qwen_model_id)
            self.prefix = Qwen3_5ForConditionalGeneration(cfg)

        tcfg = self.prefix.config.text_config
        self.num_layers = tcfg.num_hidden_layers
        self.num_heads = tcfg.num_attention_heads
        self.num_kv_heads = tcfg.num_key_value_heads
        self.head_dim = getattr(tcfg, "head_dim", None) or (
            tcfg.hidden_size // tcfg.num_attention_heads
        )
        self.prefix_hidden = tcfg.hidden_size
        self.rms_eps = tcfg.rms_norm_eps
        self.layer_types = list(tcfg.layer_types)
        self.out_hidden = self.prefix.config.vision_config.out_hidden_size
        self.image_token_id = self.prefix.config.image_token_id
        vcfg = self.prefix.config.vision_config
        self.patch_multiple = vcfg.patch_size * vcfg.spatial_merge_size
        self.spatial_merge = int(vcfg.spatial_merge_size)
        self.supports_incremental_decode = True

        def build_expert(hidden: int, intermediate: int) -> Qwen3_5TextModel:
            cfg = copy.deepcopy(tcfg)
            cfg.hidden_size = hidden
            cfg.intermediate_size = intermediate
            cfg.head_dim = self.head_dim  # attention projects to backbone geometry
            cfg.vocab_size = 8  # embed_tokens is dropped; keep tiny
            cfg._attn_implementation = "eager"
            expert = Qwen3_5TextModel(cfg)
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

        # Expert DeltaNet implementation: "torch" makes the compiled denoise step
        # capturable (see _use_compilable_deltanet); "auto" picks it whenever compile is
        # on, since that is the only regime where it pays.
        impl = getattr(qcfg, "expert_deltanet", "auto")
        if impl == "auto":
            impl = "fla"          # training-optimal; serving overrides (see config.py)
        if impl == "torch":
            switched = sum(
                _use_compilable_deltanet(e)
                for e in (self.action_expert, self.vision_expert) if e is not None
            )
            logger.info("qwen3_5: pure-torch DeltaNet on %d expert layers (compilable)", switched)

        self._experts = [None, self.vision_expert, self.action_expert]
        self._view_drop_lo = self.num_layers // 4 # drop view-attn in the middle layers (like JiT) 
        self._view_drop_hi = self.num_layers * 3 // 4

        # from_pretrained follows the checkpoint's stored dtype (bf16 on the hub),
        # so the requested dtype has to be applied explicitly either way.
        if qcfg.dtype == "bfloat16":
            self.to(torch.bfloat16)
            _keep_adarms_float32(self)
        else:
            self.to(torch.float32)
        self.gradient_checkpointing = False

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
        """Qwen3.5 ViT encode -> list of (P_merged, out_hidden) per image."""
        out = self.prefix.model.visual(pixel_values, grid_thw).pooler_output
        n_imgs = grid_thw.shape[0]
        return list(out.view(n_imgs, out.shape[0] // n_imgs, -1))

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.prefix.model.language_model.embed_tokens(tokens)

    def build_mem_video_encoder(self, temporal_stride: int, rope_theta: float):
        from z_sight.models.vla.mem_video_encoder_qwen3 import Qwen3MEMVideoEncoder

        return Qwen3MEMVideoEncoder(temporal_stride, rope_theta)

    # ------------------------------------------------------------------ #
    def _qkv_gate(self, layer, hidden):
        """Full-attn projections: q_proj emits [q || gate]; per-head q/k norm applied."""
        attn = layer.self_attn
        input_shape = hidden.shape[:-1]
        qg = attn.q_proj(hidden).view(*input_shape, -1, self.head_dim * 2)
        q, out_gate = torch.chunk(qg, 2, dim=-1)
        out_gate = out_gate.reshape(*input_shape, -1)
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = attn.q_norm(q.reshape(hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(hidden).view(hidden_shape).transpose(1, 2)
        return q, k, v, out_gate

    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,            # (3, B, S)
        past_key_values=None,                  # per layer: (k, v) for full-attn, None for linear
        inputs_embeds: Optional[list] = None,  # [prefix, view, action]; len 2 = [prefix, action]
        use_cache: bool = False,
        adarms_cond: Optional[list] = None,
        view_norm_q=None,
        view_norm_k=None,
        stream_pad_masks: Optional[list] = None,
    ):
        inputs_embeds = list(inputs_embeds)
        if len(inputs_embeds) == 2:
            inputs_embeds = [inputs_embeds[0], None, inputs_embeds[1]]
        if adarms_cond is None:
            adarms_cond = [None] * 3
        else:
            adarms_cond = list(adarms_cond)
            if len(adarms_cond) == 2:
                adarms_cond = [adarms_cond[0], None, adarms_cond[1]]
        if stream_pad_masks is None:
            stream_pad_masks = [None] * 3
        n = 3
        bb_dtype = self._prefix_layers[0].mlp.up_proj.weight.dtype
        inputs_embeds = [e.to(bb_dtype) if e is not None else None for e in inputs_embeds]
        active = [i for i, e in enumerate(inputs_embeds) if e is not None]

        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_rotary_pos_emb,
            eager_attention_forward,
        )

        ref = next(e for e in inputs_embeds if e is not None)
        cos, sin = self._rotary_emb(ref, position_ids)
        scaling = None
        for layer in self._prefix_layers:
            if layer.layer_type == "full_attention":
                scaling = layer.self_attn.scaling
                break

        view_drop_active = (
            inputs_embeds[1] is not None
            and self.qcfg.view_attn_drop > 0.0 and self.training
        )
        ki_active = (
            getattr(self.qcfg, "knowledge_insulation", True)
            and torch.is_grad_enabled()
            and inputs_embeds[0] is not None
        )
        # View-only knowledge insulation (``view_knowledge_insulation``, used with KI off):
        # the view stream's rows read the prefix K/V detached, so the view loss never
        # reaches the VLM (ViT / LM / state_proj) while the prefix and action rows keep
        # live K/V and the action loss still finetunes it. Full KI already covers it.
        view_ki_active = (
            not ki_active
            and getattr(self.qcfg, "view_knowledge_insulation", False)
            and torch.is_grad_enabled()
            and inputs_embeds[0] is not None
            and inputs_embeds[1] is not None
        )
        prefix_only = active == [0]
        cache: list = []
        # DeltaNet carries a recurrent (conv + state-matrix) cache rather than K/V, so a
        # token-by-token decode has to resume from it. It belongs to the PREFIX stream's
        # sequence only: at a linear layer every stream runs its own expert over its own
        # tokens, and the view/action streams start fresh on each denoise step.
        delta_cache = None
        if use_cache and prefix_only:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

            delta_cache = next(
                (c for c in (past_key_values or []) if isinstance(c, Qwen3_5DynamicCache)),
                None,
            ) or Qwen3_5DynamicCache(self.prefix.config.text_config)

        def linear_step(li, embeds, in_drop_window): # linear_attention
            new_embeds = [None] * n
            for i in active:
                h = embeds[i]
                layer = self._layer_for(i, li)
                normed, gate = call_norm(layer.input_layernorm, h, adarms_cond[i])
                mask2d = stream_pad_masks[i]
                if mask2d is not None:
                    mask2d = mask2d.to(device=h.device, dtype=torch.long)
                # Only the prefix stream continues an existing sequence; a single-token
                # step with a populated cache takes the recurrent path, a multi-token
                # prefill takes the chunked path and writes the state out.
                cache_position = None
                if delta_cache is not None and i == 0 and normed.shape[1] == 1:
                    cache_position = torch.zeros(1, dtype=torch.long, device=h.device)
                out = layer.linear_attn(
                    hidden_states=normed,
                    cache_params=delta_cache if i == 0 else None,
                    cache_position=cache_position,
                    attention_mask=mask2d,
                )
                if i == 1 and in_drop_window: # dropout in the middle of the view-attn window (like JiT)
                    out = F.dropout(out, p=self.qcfg.view_attn_drop)
                x = gated_residual(h, out, gate)
                after = x
                normed2, gate2 = call_norm(layer.post_attention_layernorm, x, adarms_cond[i])
                m = layer.mlp(normed2.to(bb_dtype))
                if i == 1 and in_drop_window: # dropout in the middle of the view-attn window (like JiT)
                    m = F.dropout(m, p=self.qcfg.view_attn_drop)
                new_embeds[i] = gated_residual(after, m, gate2)
            return new_embeds

        def full_step(li, embeds, in_drop_window): # full_attention
            qs, ks, vs, out_gates, gates, residuals, order = [], [], [], [], [], [], []
            for i in active:
                h = embeds[i]
                layer = self._layer_for(i, li)
                normed, gate = call_norm(layer.input_layernorm, h, adarms_cond[i])
                q, k, v, og = self._qkv_gate(layer, normed.to(bb_dtype))
                if i == 1 and view_norm_q is not None:
                    q = view_norm_q(q)
                    k = view_norm_k(k)
                qs.append(q); ks.append(k); vs.append(v)
                out_gates.append(og); gates.append(gate); residuals.append(h); order.append(i)
            q = torch.cat(qs, dim=2); k = torch.cat(ks, dim=2); v = torch.cat(vs, dim=2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
            if past_key_values is not None:
                cached = past_key_values[li]
                if isinstance(cached, tuple):
                    ck, cv = cached
                    k = torch.cat([ck.to(k.dtype), k], dim=2)
                    v = torch.cat([cv.to(v.dtype), v], dim=2)
            if prefix_only and use_cache:
                cache.append((k, v))
            attn_module = self._prefix_layers[li].self_attn
            B = q.shape[0]
            S_p = embeds[0].shape[1] if embeds[0] is not None else 0
            if ki_active and 0 < S_p < q.shape[2]:
                k_ki = torch.cat([k[:, :, :S_p].detach(), k[:, :, S_p:]], dim=2)
                v_ki = torch.cat([v[:, :, :S_p].detach(), v[:, :, S_p:]], dim=2)
                att_p, _ = eager_attention_forward(
                    attn_module, q[:, :, :S_p], k, v, attention_mask[:, :, :S_p, :], scaling
                )
                att_e, _ = eager_attention_forward(
                    attn_module, q[:, :, S_p:], k_ki, v_ki, attention_mask[:, :, S_p:, :], scaling
                )
                attn = torch.cat([att_p, att_e], dim=1)
            elif view_ki_active and S_p > 0:
                # Rows are [prefix | view | action]; only the view rows see a detached prefix.
                v_end = S_p + embeds[1].shape[1]
                k_ki = torch.cat([k[:, :, :S_p].detach(), k[:, :, S_p:]], dim=2)
                v_ki = torch.cat([v[:, :, :S_p].detach(), v[:, :, S_p:]], dim=2)
                parts = [
                    eager_attention_forward(
                        attn_module, q[:, :, :S_p], k, v, attention_mask[:, :, :S_p, :], scaling
                    )[0],
                    eager_attention_forward(
                        attn_module, q[:, :, S_p:v_end], k_ki, v_ki,
                        attention_mask[:, :, S_p:v_end, :], scaling,
                    )[0],
                ]
                if v_end < q.shape[2]:
                    parts.append(eager_attention_forward(
                        attn_module, q[:, :, v_end:], k, v, attention_mask[:, :, v_end:, :], scaling
                    )[0])
                attn = torch.cat(parts, dim=1)
            else:
                attn = eager_attention_forward(attn_module, q, k, v, attention_mask, scaling)[0]
            attn = attn.reshape(B, -1, self.num_heads * self.head_dim)
            gates_joint = torch.cat(out_gates, dim=1)
            new_embeds = [None] * n
            start = 0
            for ai, i in enumerate(order):
                layer = self._layer_for(i, li)
                end = start + embeds[i].shape[1]
                o = attn[:, start:end] * torch.sigmoid(gates_joint[:, start:end])
                o = layer.self_attn.o_proj(o.to(layer.self_attn.o_proj.weight.dtype))
                if i == 1 and in_drop_window:
                    o = F.dropout(o, p=self.qcfg.view_attn_drop)
                x = gated_residual(residuals[ai], o, gates[ai])
                after = x
                normed2, gate2 = call_norm(layer.post_attention_layernorm, x, adarms_cond[i])
                m = layer.mlp(normed2.to(bb_dtype))
                if i == 1 and in_drop_window:
                    m = F.dropout(m, p=self.qcfg.view_attn_drop)
                new_embeds[i] = gated_residual(after, m, gate2)
                start = end
            return new_embeds

        embeds = list(inputs_embeds)
        for li in range(self.num_layers):
            in_drop_window = view_drop_active and self._view_drop_lo <= li < self._view_drop_hi
            step = full_step if self.layer_types[li] == "full_attention" else linear_step
            if self.layer_types[li] == "linear_attention" and prefix_only and use_cache:
                # Same object in every linear slot: the recurrent state is indexed by the
                # layer's own layer_idx, so the list stays a flat per-layer cache.
                cache.append(delta_cache)
            if self.gradient_checkpointing and self.training:
                embeds = torch.utils.checkpoint.checkpoint(
                    step, li, embeds, in_drop_window,
                    use_reentrant=False, preserve_rng_state=in_drop_window,
                )
            else:
                embeds = step(li, embeds, in_drop_window)

        def final_norms(embeds_list):
            outs = [None] * n
            for i in range(n):
                if embeds_list[i] is None:
                    continue
                outs[i], _ = call_norm(self._final_norm_for(i), embeds_list[i], adarms_cond[i])
            return outs

        if self.gradient_checkpointing and self.training:
            # No dropout inside -> preserve_rng_state=False (see the 2.5 adapter).
            out = torch.utils.checkpoint.checkpoint(
                final_norms, embeds, use_reentrant=False, preserve_rng_state=False
            )
        else:
            out = final_norms(embeds)
        return out, (cache if (prefix_only and use_cache) else None)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def init_vision_from_backbone(self) -> None:
        """Copy the LLM per-layer weights into the vision expert (widths must match)."""
        if self.vision_expert is None:
            raise RuntimeError("vision_expert not built")
        if self.vision_width != self.prefix_hidden:
            return  # widths differ -> keep random init
        for s, d in zip(self._prefix_layers, self.vision_expert.layers, strict=True):
            if d.layer_type == "full_attention":
                d.self_attn.load_state_dict(s.self_attn.state_dict())
            else:
                d.linear_attn.load_state_dict(s.linear_attn.state_dict())
            d.mlp.load_state_dict(s.mlp.state_dict())
            for attr in ("input_layernorm", "post_attention_layernorm"):
                getattr(d, attr).weight.data.copy_(getattr(s, attr).weight.data)
        self.vision_expert.norm.weight.data.copy_(self._prefix_norm.weight.data)
