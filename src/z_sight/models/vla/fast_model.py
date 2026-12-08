"""Z-sight-FAST: actions as discrete tokens through the Qwen LM head.

``ZSightFastModel`` subclasses :class:`ZSightModel` and flips the
``_with_action_expert`` template hook to ``False`` — the action expert, its I/O
projections and its time-MLP are never built. The action chunk is FAST-encoded into the
assistant turn of the chat prompt (by ``QwenFastTokenizeTransform``) and supervised with
next-token cross-entropy through ``prefix.lm_head``.

Conventions:

  - the prefix is **fully causal** (Qwen decoder-only regime), so no ``token_ar_mask``
    is needed — the FAST span is autoregressive for free.
  - state rides in the prompt in BOTH state modes (``ZSightConfig.state_input``):
    discrete text, or the continuous placeholder token that
    ``embed_prefix`` overwrites with the projected state.

The vision expert IS supported: streams run as ``[prefix | view]`` with the same JiT
machinery as the flow model, and the view stream is barred from
reading the FAST span (those tokens are the ground-truth future actions, and the span
does not exist once an action expert replaces discrete decoding).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812

from z_sight.models.vla.nn_utils import make_att_2d_masks
from z_sight.models.vla.flow_model import ZSightModel

# Qwen's <|im_end|> — the assistant-turn terminator doubles as the decode stop token.
QWEN_IM_END_TOKEN = 151645

# lm_head chunk size (in supervised tokens) for the CE loss.
_CE_CHUNK_TOKENS = 1024  # chunked sum over the (chunk x 250k-vocab) fp32 CE; 1024 keeps the transient near 5 GB for long FAST spans, numerics unchanged


class ZSightFastModel(ZSightModel):
    """z-sight-fast: next-token cross-entropy over FAST action tokens, no action expert."""

    _with_action_expert = False

    # ------------------------------------------------------------------- training

    def forward(self, obs, actions=None, noise=None, time=None) -> dict:
        """Training forward pass.

        Returns ``{"loss_action", "loss_view", "pred_tokens", "view_copy_baseline"}``. ``loss_action`` is the
        next-token CE over the supervised (FAST) positions; ``loss_view`` is present only
        when the vision expert is active and the batch carries future frames.
        ``actions``/``noise``/``time`` are accepted (and ignored) so the wrapper can call
        both models through one signature — the action chunk rides in ``obs.input_ids``.
        """
        if obs.token_loss_mask is None:
            raise ValueError("z-sight-fast requires token_loss_mask (produced by QwenFastTokenizeTransform)")
        keys = self._ordered_keys(obs)
        view_cond = None
        if self._use_vision_expert:
            prefix_embs, prefix_pad, prefix_att, view_cond = self.embed_prefix(
                obs, keys, return_view_cond=True
            )
        else:
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(obs, keys)

        use_view = self._use_vision_expert and obs.future_pixel_values is not None
        if use_view:
            out = self._forward_with_view(obs, keys, prefix_embs, prefix_pad, prefix_att, view_cond)
        else:
            att_2d = make_att_2d_masks(prefix_pad, prefix_att)
            prefix_pos, _ = self._prefix_positions(obs, keys)
            outs, _ = self.qwen.forward(
                attention_mask=self._mask4d(att_2d), position_ids=prefix_pos,
                inputs_embeds=[prefix_embs, None, None],
            )
            out = {"prefix_out": outs[0], "loss_view": None, "view_copy_baseline": None}

        hidden = out["prefix_out"][:, :-1]  # position i predicts token i+1
        targets = obs.input_ids[:, 1:].to(device=hidden.device, dtype=torch.long)
        loss_mask = obs.token_loss_mask[:, 1:].to(device=hidden.device, dtype=torch.bool)
        lm_head = self.qwen.prefix.lm_head
        loss_action = _token_ce_loss(hidden, lm_head, targets, loss_mask)
        pred_tokens = _predict_tokens(hidden, lm_head, loss_mask)
        return {
            "loss_action": loss_action,
            "loss_view": out["loss_view"],
            "pred_tokens": pred_tokens,
            "view_copy_baseline": out.get("view_copy_baseline"),
        }

    def _forward_with_view(self, obs, keys, prefix_embs, prefix_pad, prefix_att, view_cond):
        """[prefix | view] joint forward (no action stream). Mirrors the flow model's
        ``_forward_3stream`` view setup + the FAST-span carve-out."""
        B = obs.state.shape[0]
        device = obs.state.device
        num_cams = len(keys)
        clean_view = self._extract_view_gt(obs, keys)  # (B, S_v, D)

        z = torch.randn(B, device=device, dtype=torch.float32)
        t_v = torch.sigmoid(z * 0.8 - 0.8)
        sigma_v = 1.0 - t_v
        eps_v = torch.randn_like(clean_view)
        sig_b = sigma_v.view(-1, 1, 1)
        noisy_view = sig_b * eps_v + (1.0 - sig_b) * clean_view

        view_valid, cam_role_ids = self._view_valid_and_roles(obs, keys, B, num_cams, device)
        view_cond_flat = self._flatten_view_cond(view_cond)
        view_embs, view_pad, view_att, cond_v = self.embed_view(
            noisy_view, num_cams, sigma_v, view_valid, cam_role_ids,
            view_cond=view_cond if self._use_frame_cond else None,
        )

        pad = torch.cat([prefix_pad, view_pad], dim=1)
        att = torch.cat([prefix_att, view_att], dim=1)
        att_2d = make_att_2d_masks(pad, att)
        # The view stream must not read the FAST span: those tokens are the ground-truth
        # future actions. token_loss_mask is True exactly on the FAST span.
        Sp = prefix_pad.shape[1]
        fast_cols = obs.token_loss_mask.to(device=device, dtype=torch.bool)
        att_2d[:, Sp:, :Sp] &= ~fast_cols[:, None, :]

        prefix_pos, next_pos = self._prefix_positions(obs, keys)
        # View position ids continue from the last non-FAST prefix position, as if the
        # FAST span were absent
        n_fast = fast_cols.sum(dim=1)
        pos = torch.cat(
            [prefix_pos, self._pos3d_after(next_pos - n_fast, view_pad)], dim=2
        )
        outs, _ = self.qwen.forward(
            attention_mask=self._mask4d(att_2d), 
            position_ids=pos,
            inputs_embeds=[prefix_embs, view_embs, None],
            adarms_cond=[None, cond_v, None],
            view_norm_q=self.view_norm_q, 
            view_norm_k=self.view_norm_k,
        )
        loss_view = self._view_loss(outs[1], cond_v, clean_view, noisy_view, eps_v, sigma_v, obs, keys)
        return {
            "prefix_out": outs[0],
            "loss_view": loss_view,
            "view_copy_baseline": self._view_copy_baseline(clean_view, view_cond_flat, sigma_v, obs, keys),
        }

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def sample_actions(self, obs, max_decode_len: int = 256, eos_token_id: int = QWEN_IM_END_TOKEN) -> torch.Tensor:
        """Greedy autoregressive decode of the FAST action postfix, KV-cached.

        Returns the generated token ids ``(B, <=max_decode_len)`` — NOT continuous
        actions. Detokenizing needs the processor's ``QwenFastPromptTokenizer``
        (``extract_actions``).
        """
        # The transform chain tokenizes whatever actions ride in the sample (GT during
        # eval, dummies during serving) into the prompt tail. Mask that span out of the
        # attention so the decode is conditioned on observations only.
        if obs.token_loss_mask is not None and bool(obs.token_loss_mask.any()):
            import dataclasses

            obs = dataclasses.replace(
                obs,
                attention_mask=obs.attention_mask.to(torch.bool)
                & ~obs.token_loss_mask.to(torch.bool),
            )
        keys = self._ordered_keys(obs)
        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(obs, keys)
        B, L = prefix_pad.shape
        device = prefix_pad.device

        if not getattr(self.qwen, "supports_incremental_decode", True):
            # Hybrid families (Qwen3.5): the Gated DeltaNet layers need a recurrent
            # cache we don't thread through the manual loop yet — decode by full
            # prefix recompute per token (correct, O(T) forwards; perf TODO).
            return self._sample_actions_recompute(obs, keys, max_decode_len, eos_token_id)

        att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        prefix_pos, next_pos = self._prefix_positions(obs, keys)
        outs, cache = self.qwen.forward(
            attention_mask=self._mask4d(att_2d), position_ids=prefix_pos,
            inputs_embeds=[prefix_embs, None, None], use_cache=True,
            stream_pad_masks=[prefix_pad, None, None],
        )
        lm_head = self.qwen.prefix.lm_head
        # The prompt is right-padded and text length varies per sample: the next token
        # is predicted at each sample's LAST ATTENDED position.
        last = _last_attended(prefix_pad)  # (B,)
        h_last = outs[0][torch.arange(B, device=device), last]  # (B, W)
        next_token = lm_head(h_last).argmax(dim=-1, keepdim=True)  # (B, 1)
        generated = [next_token]
        finished = next_token[:, 0] == eos_token_id

        pad_run = prefix_pad
        for k in range(max_decode_len - 1):
            if bool(finished.all()):
                break
            tok_emb = self.qwen.embed_language_tokens(next_token).to(self._compute_dtype)
            pad_run = torch.cat(
                [pad_run, torch.ones(B, 1, dtype=pad_run.dtype, device=device)], dim=1
            )
            # Single-query row over [prefix | generated so far | itself]; padded prompt
            # positions stay masked out.
            step_mask = pad_run[:, None, :]  # (B, 1, L+k+1)
            pos = (next_pos + k).view(-1, 1)[None].expand(3, -1, -1).contiguous()
            outs, cache = self.qwen.forward(
                attention_mask=self._mask4d(step_mask), position_ids=pos,
                past_key_values=cache, inputs_embeds=[tok_emb, None, None], use_cache=True,
            )
            next_token = lm_head(outs[0][:, -1]).argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            finished = finished | (next_token[:, 0] == eos_token_id)

        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def _sample_actions_recompute(self, obs, keys, max_decode_len, eos_token_id):
        """Cache-free greedy decode: full prefix forward per token.

        Correct for hybrid (DeltaNet) families where token-by-token decode would need a
        recurrent cache; O(max_decode_len) full forwards — smoke/eval only, perf TODO.
        The appended token sits physically after the right-padding; the causal cumsum
        mask and get_rope_index's pad-skipping positions both handle that correctly.
        """
        import dataclasses

        device = obs.state.device
        input_ids = obs.input_ids.to(device)
        attn = obs.attention_mask.to(device=device, dtype=torch.bool)
        B = input_ids.shape[0]
        lm_head = self.qwen.prefix.lm_head
        generated = []
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_decode_len):
            obs_k = dataclasses.replace(obs, input_ids=input_ids, attention_mask=attn)
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(obs_k, keys)
            att_2d = make_att_2d_masks(prefix_pad, prefix_att)
            pos, _ = self._prefix_positions(obs_k, keys)
            outs, _ = self.qwen.forward(
                attention_mask=self._mask4d(att_2d), position_ids=pos,
                inputs_embeds=[prefix_embs, None, None],
                stream_pad_masks=[prefix_pad, None, None],
            )
            last = _last_attended(prefix_pad)
            h = outs[0][torch.arange(B, device=device), last]
            nxt = lm_head(h).argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            finished = finished | (nxt[:, 0] == eos_token_id)
            if bool(finished.all()):
                break
            input_ids = torch.cat([input_ids, nxt], dim=1)
            attn = torch.cat([attn, torch.ones(B, 1, dtype=attn.dtype, device=device)], dim=1)
        return torch.cat(generated, dim=1)


def _last_attended(pad: torch.Tensor) -> torch.Tensor:
    """(B, L) bool attention mask -> (B,) index of each row's last attended position.

    ``sample_actions`` deliberately masks the GT FAST span out of the prompt 
    (the experts must not see the ground-truth action tokens), so the mask has a hole and the
    count points into it.
    """
    return pad.shape[1] - 1 - pad.flip(1).long().argmax(dim=1)


def _token_ce_loss(hidden, lm_head, targets, loss_mask) -> torch.Tensor:
    """Next-token CE, normalized per example over its supervised tokens.

    The per-example denominator is
    ``clip(sum(loss_mask), 1)`` so every example contributes equally regardless of how
    many action tokens it holds; a batch element with nothing supervised yields 0.
    lm_head runs chunked (and checkpointed under grad) so the (tokens, vocab) logits
    never materialize at full sequence length.
    """
    batch = targets.shape[0]
    counts = loss_mask.sum(dim=-1)  # (B,)
    if int(counts.sum()) == 0:
        return lm_head(hidden[:, :1]).float().sum() * 0.0

    flat_mask = loss_mask.reshape(-1)
    sel_hidden = hidden.reshape(-1, hidden.shape[-1])[flat_mask]  # (S, W)
    sel_targets = targets.reshape(-1)[flat_mask]  # (S,)

    def _chunk_ce(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(lm_head(h).float(), t, reduction="none")

    parts = []
    for start in range(0, sel_hidden.shape[0], _CE_CHUNK_TOKENS):
        h = sel_hidden[start : start + _CE_CHUNK_TOKENS]
        t = sel_targets[start : start + _CE_CHUNK_TOKENS]
        if torch.is_grad_enabled() and h.requires_grad:
            parts.append(
                torch.utils.checkpoint.checkpoint(
                    _chunk_ce, h, t, use_reentrant=False, preserve_rng_state=False
                )
            )
        else:
            parts.append(_chunk_ce(h, t))
    ce = torch.cat(parts)  # (S,)

    example_idx = torch.nonzero(loss_mask, as_tuple=True)[0]
    sums = torch.zeros(batch, device=ce.device, dtype=ce.dtype)
    sums = sums.index_add(0, example_idx, ce)
    per_example = sums / counts.clamp(min=1).to(ce.dtype)
    return per_example.mean()


@torch.no_grad()
def _predict_tokens(hidden, lm_head, loss_mask) -> torch.Tensor:
    """Teacher-forced argmax at the supervised positions only -> (B, S) ids, -1 elsewhere.

    The wrapper's token-accuracy / FAST-decode metrics index with the loss mask, so the
    unsupervised positions never need logits — computing them would be pure waste at
    Qwen's 152k vocab.
    """
    B, S, W = hidden.shape
    flat_mask = loss_mask.reshape(-1)
    preds = torch.full((B * S,), -1, dtype=torch.long, device=hidden.device)
    sel = hidden.reshape(-1, W)[flat_mask]
    out = torch.empty(sel.shape[0], dtype=torch.long, device=hidden.device)
    for start in range(0, sel.shape[0], _CE_CHUNK_TOKENS):
        out[start : start + _CE_CHUNK_TOKENS] = (
            lm_head(sel[start : start + _CE_CHUNK_TOKENS]).argmax(dim=-1)
        )
    preds[flat_mask] = out
    return preds.view(B, S)


class ZSightFlowFastModel(ZSightModel):
    """flow + FAST joint supervision in one forward.

    Subclasses the FLOW model (full module set incl. the action expert); the FAST span
    rides in the prompt and adds a prefix-side CE. Under knowledge insulation the CE is
    what trains the VLM while the flow/view losses stay insulated. Three deltas vs the
    parent forward, mirroring A1.5:

      1. the expert streams (action AND view) are barred from attending the FAST span
         (those tokens are the ground-truth actions);
      2. suffix/view positions anchor BEFORE the FAST span (as if it were absent), so
         inference — where the span is masked out — sees identical positions;
      3. ``loss = ce + flow_loss_weight * mse (+ vision_expert_loss_weight * view)``
         (combined in the wrapper).

    Inference: the parent's flow sampler, with the tokenized dummy/GT span stripped
    from attention first (same trick as ZSightFastModel.sample_actions).
    """

    def forward(self, obs, actions, noise=None, time=None):
        if obs.token_loss_mask is None:
            raise ValueError("flow_fast requires token_loss_mask (QwenFastTokenizeTransform)")
        keys = self._ordered_keys(obs)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        te = time[:, None, None]
        x_t = te * noise + (1 - te) * actions
        u_t = noise - actions

        view_cond = None
        if self._use_vision_expert:
            prefix_embs, prefix_pad, prefix_att, view_cond = self.embed_prefix(
                obs, keys, return_view_cond=True
            )
        else:
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(obs, keys)
        suffix_embs, suffix_pad, suffix_att, cond = self.embed_suffix(x_t, time)
        fast_cols = obs.token_loss_mask.to(device=prefix_pad.device, dtype=torch.bool)
        prefix_pos, next_pos = self._prefix_positions(obs, keys)
        anchor = next_pos - fast_cols.sum(dim=1)  # positions as-if the FAST span were absent
        Sp = prefix_pad.shape[1]

        use_view = self._use_vision_expert and obs.future_pixel_values is not None
        if use_view:
            B = actions.shape[0]
            device = actions.device
            num_cams = len(keys)
            clean_view = self._extract_view_gt(obs, keys)
            sigma_v = self.sample_view_sigma(B, device, action_time=time)
            eps_v = torch.randn_like(clean_view)
            sig_b = sigma_v.view(-1, 1, 1)
            noisy_view = sig_b * eps_v + (1.0 - sig_b) * clean_view
            view_valid, cam_role_ids = self._view_valid_and_roles(obs, keys, B, num_cams, device)
            view_cond_flat = self._flatten_view_cond(view_cond)
            view_embs, view_pad, view_att, cond_v = self.embed_view(
                noisy_view, num_cams, sigma_v, view_valid, cam_role_ids,
                view_cond=view_cond if self._use_frame_cond else None,
            )
            pad = torch.cat([prefix_pad, view_pad, suffix_pad], dim=1)
            att = torch.cat([prefix_att, view_att, suffix_att], dim=1)
            att_2d = make_att_2d_masks(pad, att)
            att_2d[:, Sp:, :Sp] &= ~fast_cols[:, None, :]
            pos = torch.cat(
                [prefix_pos, self._pos3d_after(anchor, torch.cat([view_pad, suffix_pad], dim=1))],
                dim=2,
            )
            out, _ = self.qwen.forward(
                attention_mask=self._mask4d(att_2d), position_ids=pos,
                inputs_embeds=[prefix_embs, view_embs, suffix_embs],
                adarms_cond=[None, cond_v, cond],
                view_norm_q=self.view_norm_q, view_norm_k=self.view_norm_k,
                stream_pad_masks=[prefix_pad, view_pad, suffix_pad],
            )
            loss_view = self._view_loss(out[1], cond_v, clean_view, noisy_view, eps_v, sigma_v, obs, keys)
            view_copy_baseline = self._view_copy_baseline(clean_view, view_cond_flat, sigma_v, obs, keys)
        else:
            pad = torch.cat([prefix_pad, suffix_pad], dim=1)
            att = torch.cat([prefix_att, suffix_att], dim=1)
            att_2d = make_att_2d_masks(pad, att)
            att_2d[:, Sp:, :Sp] &= ~fast_cols[:, None, :]
            pos = torch.cat([prefix_pos, self._pos3d_after(anchor, suffix_pad)], dim=2)
            out, _ = self.qwen.forward(
                attention_mask=self._mask4d(att_2d), position_ids=pos,
                inputs_embeds=[prefix_embs, suffix_embs], adarms_cond=[None, cond],
                stream_pad_masks=[prefix_pad, None, suffix_pad],
            )
            loss_view = None
            view_copy_baseline = None

        suffix_out = out[2][:, -self.config.action_horizon:].to(torch.float32)
        v_pred = self.action_out_proj(suffix_out)
        loss_action = self._reduce_action_loss(
            F.mse_loss(v_pred, u_t, reduction="none"), obs.action_pad_mask
        )

        hidden = out[0][:, :-1]
        targets = obs.input_ids[:, 1:].to(device=hidden.device, dtype=torch.long)
        loss_mask = fast_cols[:, 1:]
        lm_head = self.qwen.prefix.lm_head
        loss_fast = _token_ce_loss(hidden, lm_head, targets, loss_mask)
        pred_tokens = _predict_tokens(hidden, lm_head, loss_mask)
        return {
            "loss_action": loss_action, "loss_fast": loss_fast,
            "loss_view": loss_view, "pred_tokens": pred_tokens,
            "view_copy_baseline": view_copy_baseline,
        }

    @staticmethod
    def _strip_fast_span(obs):
        import dataclasses

        return dataclasses.replace(
            obs,
            attention_mask=obs.attention_mask.to(torch.bool)
            & ~obs.token_loss_mask.to(torch.bool),
        )

    def _prepare_layout_obs(self, obs):
        # Host-side twin of the strip below (obs is the CPU batch here), so the layout's
        # positions match what the sampler attends to.
        strip = obs.token_loss_mask is not None and bool(obs.token_loss_mask.any())
        return (self._strip_fast_span(obs) if strip else obs), strip

    @torch.no_grad()
    def sample_actions(self, device, obs, noise=None, num_steps=10, layout=None):
        # Strip the tokenized dummy/GT FAST span from attention so the flow sampler is
        # conditioned on observations only — and sees the same positions as training
        # (the anchor above skipped the span there too). With a layout the decision was
        # taken on the host (no device sync).
        strip = (
            layout.strip_fast_span if layout is not None
            else obs.token_loss_mask is not None and bool(obs.token_loss_mask.any())
        )
        if strip:
            obs = self._strip_fast_span(obs)
        return super().sample_actions(device, obs, noise=noise, num_steps=num_steps, layout=layout)
