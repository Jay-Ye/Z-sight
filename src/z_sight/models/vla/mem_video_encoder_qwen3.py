"""MEM-style dense short-term video encoder for the Qwen3-VL / Qwen3.5 vision towers.

Subclasses :class:`~z_sight.models.vla.mem_video_encoder.QwenMEMEncoderBase` — the
shared skeleton (geometry cache, checkpoint/compile wrapper, factorized space-time
attention, output shaping) lives there. This family is the structurally simpler one:

  - **no window attention / window permutation** — every block attends within its
    image, so tokens stay per-frame contiguous and in order for free, segments are
    always whole frames, and no ragged fallback exists;
  - learnable absolute pos-embed (interpolated) is added in the preamble, on top of
    the 2D vision RoPE — it reads ``visual.pos_embed`` so it can NOT be cached;
  - Qwen3-VL only: **DeepStack** taps — when the tower carries
    ``deepstack_visual_indexes``, the per-tap merged features are collected (with the
    temporal context already mixed in) and returned for the adapter to inject into the
    early LLM layers.

forward returns ``(out, deepstack)`` where ``out`` is ``(B, x, P_merged, D)`` exactly
like the 2.5 encoder, and ``deepstack`` is a list of ``(B, x, P_merged, D)`` per tap
(empty when the tower has no DeepStack).
"""

from __future__ import annotations

import torch
from torch import nn

from z_sight.models.vla.mem_video_encoder import QwenMEMEncoderBase


class Qwen3MEMVideoEncoder(QwenMEMEncoderBase):
    def forward(
        self,
        visual: nn.Module,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        num_frames: int,
        target_frame_index: int | None = None,
        grid_key: tuple | None = None,
    ):
        """``pixel_values``: (B*T*P_raw, patch_dim), frame-minor per batch item;
        ``grid_thw``: (B*T, 3), all rows identical (fixed square resolution)."""
        batch_size = self._validate(grid_thw, num_frames, grid_key)

        # Preamble — verbatim from the tower forward up to the block loop. The
        # interpolated pos-embed stays live (learnable) while training; under the
        # serving fast path the tower is frozen and inference-only, so its output is
        # cached per grid (it is a pure function of grid values + frozen weights,
        # and computing it needs ``grid_thw.tolist()``, a device sync). The RoPE table
        # is always cached.
        hidden = visual.patch_embed(pixel_values.type(visual.dtype))
        if self.serve_static and grid_key is not None and not torch.is_grad_enabled():
            pe_key = (grid_key, id(visual), grid_thw.device)
            pos_embed = self._pos_embed_cache.get(pe_key)
            if pos_embed is None:
                pos_embed = visual.fast_pos_embed_interpolate(grid_thw)
                self._pos_embed_cache[pe_key] = pos_embed
        else:
            pos_embed = visual.fast_pos_embed_interpolate(grid_thw)
        hidden = hidden + pos_embed
        position_embeddings = self._geometry(visual, grid_thw, grid_key)

        # Segments are always whole frames here and every frame shares one grid
        # (checked above), so a single stride replaces cu_seqlens outright.
        tokens_per_frame = hidden.shape[0] // (batch_size * num_frames)

        ds_indexes = list(getattr(visual, "deepstack_visual_indexes", []) or [])
        deepstack: list[torch.Tensor] = []

        for block_index, block in enumerate(visual.blocks):
            # ``start=1`` matches the SigLIP MEM encoder: the temporal step lands on the
            # ``temporal_stride``-th block, not the 0th (an untouched block runs first).
            apply_mem = num_frames > 1 and (block_index + 1) % self.temporal_stride == 0
            if apply_mem:
                hidden = self._checkpointed(
                    self._mem_block, block, hidden, position_embeddings, None,
                    tokens_per_frame, batch_size, num_frames, tokens_per_frame,
                )
            else:
                hidden = self._checkpointed(
                    self._plain_block, block, hidden, position_embeddings, tokens_per_frame
                )
            if block_index in ds_indexes:
                feats = visual.deepstack_merger_list[ds_indexes.index(block_index)](hidden)
                deepstack.append(
                    self._per_frame(feats, batch_size, num_frames, target_frame_index)
                )

        merged = visual.merger(hidden)
        out = self._per_frame(merged, batch_size, num_frames, target_frame_index)
        return out, deepstack

    def _compute_geometry(self, visual: nn.Module, grid_thw: torch.Tensor):
        """This tower's grid-derived tensors: just the 2D RoPE table as cos/sin —
        no windows, so no permutation and no segment boundaries."""
        rotary = visual.rot_pos_emb(grid_thw)
        emb = torch.cat((rotary, rotary), dim=-1)
        return (emb.cos(), emb.sin())
