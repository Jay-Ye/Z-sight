"""MEM-style dense short-term video encoders for the Qwen vision towers.

Temporal attention uses the ``temporal_rope`` / ``apply_rotary`` helpers in ``nn_utils``.
:class:`QwenMEMEncoderBase` holds everything
the Qwen families share — the uniform-grid contract, the geometry cache, the
checkpoint/compile wrapper, the factorized space-time attention and the output shaping.
A family encoder adds only what its tower actually does differently:

  - :class:`QwenMEMVideoEncoder` (Qwen2.5-VL, this module): **window attention** except
    on ``fullatt_block_indexes``, with tokens permuted by ``window_index`` before the
    blocks run (undone after the merger) — and therefore a ragged-segment fallback for
    resolutions whose merged grid does not divide evenly by the window.
  - ``Qwen3MEMVideoEncoder`` (:mod:`.mem_video_encoder_qwen3`): no windows, a learnable
    interpolated pos-embed in the preamble, optional DeepStack taps.

Both towers are **flat**: hidden states are ``(seq_len, D)`` with images concatenated
along the sequence — there is no batch axis — and QKV is one fused ``attn.qkv``
projection. Because every frame is the same fixed square resolution (enforced by
``ZSightConfig.image_size``), each image's tokens stay contiguous and in order (for 2.5:
``window_index`` is identical for every frame), so token index ``i`` of frame ``t``
corresponds to token index ``i`` of frame ``t'`` — which is what makes the per-token
temporal attention well-defined. The base class asserts that invariant.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from z_sight.models.vla.nn_utils import apply_rotary, temporal_rope


def _fused_qkv(attn, x: torch.Tensor):
    """One fused QKV projection -> three ``(N, H, d)`` tensors (upstream layout)."""
    n = x.shape[0]
    h, d = attn.num_heads, attn.head_dim
    return attn.qkv(x).reshape(n, 3, h, d).permute(1, 0, 2, 3).unbind(0)


def _apply_vision_rotary(q, k, cos, sin):
    """2D vision RoPE, rotate-half convention — identical math in every Qwen family
    (bit-equal to each family's ``apply_rotary_pos_emb_vision``; the parity tests pin
    this against the upstream blocks)."""

    def rot_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    orig = q.dtype
    q, k = q.float(), k.float()
    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()
    q = (q * cos) + (rot_half(q) * sin)
    k = (k * cos) + (rot_half(k) * sin)
    return q.to(orig), k.to(orig)


def _segment_sdpa(q, k, v, seg: int, scaling: float) -> torch.Tensor:
    """Equal-length segments as a batch axis: ``(N, H, d) -> (N/seg, H, seg, d)`` SDPA,
    returned re-packed as ``(N, H*d)`` ready for ``attn.proj``.

    This is the same operator the upstream per-segment Python loop runs — SDPA batch
    elements are independent by definition, so the block-diagonal structure needs
    neither a loop nor a mask. One kernel instead of N/seg.
    """
    to_bt = "(bt s) h d -> bt h s d"
    # no-flash: see _space_time_attention — same backward kernel fault
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(
            rearrange(q, to_bt, s=seg), rearrange(k, to_bt, s=seg),
            rearrange(v, to_bt, s=seg),
            scale=scaling,
        )
    return rearrange(out, "bt h s d -> (bt s) (h d)")


class QwenMEMEncoderBase(nn.Module):
    """Shared skeleton of the family MEM encoders. Owns no learnable parameters —
    it borrows the host tower's weights.

    Most blocks run unmodified. Every ``temporal_stride`` blocks, the block's single
    attention is replaced by a factorized space-time attention reusing the block's
    *one* fused QKV projection (mirrors the SigLIP MEM encoder)::

        q, k, v = qkv(norm1(x))                     # one shared projection
        v = TemporalAttn(q, k; RoPE over T, causal) @ v   # per-token over T
        a = SpatialAttn(q, k; Qwen 2D RoPE) @ v     # within-frame (pretrained)
        x = x + proj(a)                             # one attention residual
        x = x + MLP(norm2(x))                       # standard Qwen MLP

    Subclasses implement ``forward`` (their tower's preamble + block loop) and
    ``_compute_geometry`` (what their tower derives from the grid).
    """

    def __init__(self, temporal_stride: int = 4, rope_theta: float = 10000.0):
        super().__init__()
        if temporal_stride <= 0:
            raise ValueError(f"temporal_stride must be positive, got {temporal_stride}")
        self.temporal_stride = temporal_stride
        self.rope_theta = rope_theta
        self.gradient_checkpointing = False
        # Everything the tower derives from grid_thw and non-learnable buffers, computed
        # once per geometry (see _geometry).
        self._geom_cache: dict = {}
        # Set from ZSightConfig.pytorch_compile_mode. Only the BLOCKS are compiled: the
        # preambles read learnable state (2.5: none, but Qwen3's interpolated pos-embed
        # cannot be cached) and derive shapes from grid_thw VALUES, which Dynamo turns
        # into unbacked SymInts. Inside a block everything is statically shaped, and the
        # towers carry no compiler-opaque kernel.
        self.compile_mode: str | None = None
        # Serving fast path (ZSightModel sets it): callers pass ``grid_key`` = the grid
        # VALUES as CPU ints, so every grid-derived lookup below is keyed without a
        # device sync — a prerequisite for replaying the tower from a CUDA graph. The
        # uniform-grid contract is still checked once per key (the first, eager call).
        self.serve_static: bool = False
        self._validated_keys: set = set()
        self._segment_cache: dict = {}
        self._pos_embed_cache: dict = {}

    # ------------------------------------------------------------- plumbing

    @staticmethod
    def grid_key_of(grid_thw: torch.Tensor) -> tuple:
        """``(rows, t, h, w)`` from a CPU grid (row 0; the contract makes rows equal)."""
        g = grid_thw.reshape(-1, 3)
        return (int(g.shape[0]),) + tuple(int(v) for v in g[0].tolist())

    def _validate(self, grid_thw: torch.Tensor, num_frames: int, grid_key: tuple | None = None) -> int:
        """Check the uniform-grid contract; returns the batch size."""
        if grid_thw.shape[0] % num_frames != 0:
            raise ValueError(
                f"grid_thw rows ({grid_thw.shape[0]}) must be divisible by num_frames ({num_frames})"
            )
        if grid_key is not None and grid_key in self._validated_keys:
            return grid_thw.shape[0] // num_frames
        if not bool((grid_thw == grid_thw[0]).all()):
            raise ValueError(
                f"{type(self).__name__} requires every frame to share one grid_thw "
                "(one fixed resolution per batch); mixed grids would break the "
                "per-token temporal correspondence."
            )
        if grid_key is not None:
            self._validated_keys.add(grid_key)
        return grid_thw.shape[0] // num_frames

    def _geometry(self, visual: nn.Module, grid_thw: torch.Tensor, grid_key: tuple | None = None):
        """Cached ``_compute_geometry``: the tower's grid-derived tensors, once per grid.

        The upstream helpers behind it (``rot_pos_emb``, 2.5's ``get_window_index``)
        start with ``grid_thw.tolist()`` — a device sync — then loop over every frame in
        Python, yet their result depends only on the grid and on NON-LEARNABLE rotary
        buffers, so it is the same tensors on every step. That is also why the live
        tower and the EMA teacher may share entries: the key carries no module identity,
        and nothing in the payload distinguishes them.
        """
        if grid_key is not None:
            key = (grid_key[1:], grid_key[0], grid_thw.device, visual.dtype)
        else:
            key = (tuple(grid_thw[0].tolist()), int(grid_thw.shape[0]),
                   grid_thw.device, visual.dtype)
        hit = self._geom_cache.get(key)
        if hit is None:
            hit = self._compute_geometry(visual, grid_thw)
            self._geom_cache[key] = hit
        return hit

    def _compute_geometry(self, visual: nn.Module, grid_thw: torch.Tensor):
        raise NotImplementedError

    def _compiled(self, fn):
        """Compile each block function once. A fresh ``torch.compile()`` per call reuses
        Dynamo's cache but leaks its wrapper object (24/step), which grows gen-2 GC pauses."""
        key = getattr(fn, "__func__", fn)
        cache = self.__dict__.setdefault("_compiled_fns", {})
        if key not in cache:
            cache[key] = torch.compile(fn, dynamic=False, mode=self.compile_mode)
        return cache[key]

    def _checkpointed(self, fn, *args):
        if self.compile_mode is not None:
            fn = self._compiled(fn)
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    @staticmethod
    def _per_frame(flat, batch_size, num_frames, target_frame_index):
        """(B*T*P_merged, D) -> (B, x, P_merged, D); x == T or 1 (target selected).

        ``-1`` selects the furthest/current frame — the same wrap-around semantics as
        the SigLIP encoder's ``_target_frame_indices``.
        """
        merged_per_frame = flat.shape[0] // (batch_size * num_frames)
        out = flat.view(batch_size, num_frames, merged_per_frame, -1)
        if target_frame_index is None:
            return out
        if not -num_frames <= target_frame_index < num_frames:
            raise IndexError(
                f"target_frame_index {target_frame_index} out of range for {num_frames} frames"
            )
        idx = target_frame_index % num_frames
        return out[:, idx : idx + 1]

    # ------------------------------------------------------------- blocks

    @staticmethod
    def _plain_block(block, hidden, position_embeddings, seg):
        """An untouched tower block, with its attention batched over segments.

        Upstream's vision attention takes a varlen ``cu_seqlens`` fast path only under
        flash-attention; on sdpa and eager alike it splits the packed sequence and runs
        ONE attention call per segment in a Python loop (plus a ``lengths.tolist()``
        device sync per block). Equal-length segments make that loop exactly a
        segment-batched SDPA: same operator, different batch shape, bit-identical
        output. The 2.5 subclass wraps this with a ragged fallback.
        """
        attn = block.attn
        q, k, v = _fused_qkv(attn, block.norm1(hidden))
        q, k = _apply_vision_rotary(q, k, *position_embeddings)
        hidden = hidden + attn.proj(_segment_sdpa(q, k, v, seg, attn.scaling))
        return hidden + block.mlp(block.norm2(hidden))

    def _mem_block(
        self, block, hidden, position_embeddings, attention_mask, seg,
        batch_size, num_frames, tokens_per_frame,
    ):
        """One block with its attention replaced by factorized space-time attention."""
        hidden = hidden + self._space_time_attention(
            block, hidden, position_embeddings=position_embeddings,
            attention_mask=attention_mask, seg=seg, batch_size=batch_size,
            num_frames=num_frames, tokens_per_frame=tokens_per_frame,
        )
        return hidden + block.mlp(block.norm2(hidden))

    def _space_time_attention(
        self, block, hidden, *, position_embeddings, attention_mask, seg,
        batch_size, num_frames, tokens_per_frame,
    ) -> torch.Tensor:
        attn = block.attn
        b, t, s = batch_size, num_frames, tokens_per_frame
        n = hidden.shape[0]
        q, k, v = _fused_qkv(attn, block.norm1(hidden))

        # --- temporal step: causal over T, per token position, temporal RoPE on a COPY
        # of q/k (the spatial step below uses the un-RoPE'd originals, mirroring the
        # SigLIP MEM encoder).
        to_bsht = "(b t s) h d -> (b s) h t d"
        q_t = rearrange(q, to_bsht, b=b, t=t, s=s)
        k_t = rearrange(k, to_bsht, b=b, t=t, s=s)
        v_t = rearrange(v, to_bsht, b=b, t=t, s=s)
        cos, sin = temporal_rope(t, attn.head_dim, q_t.device, q_t.dtype, self.rope_theta)
        q_t = apply_rotary(q_t, cos, sin)
        k_t = apply_rotary(k_t, cos, sin)
        # no-flash: the flash SDPA *backward* kernel miscomputes at native_height
        # token counts (NaN grads / illegal memory access); efficient/math are fine
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            v_mixed = F.scaled_dot_product_attention(
                q_t, k_t, v_t, is_causal=True, scale=attn.scaling,
            )                                                      # (B*S, H, T, d)
        v_mixed = rearrange(v_mixed, "(b s) h t d -> (b t s) h d", b=b, s=s)

        # --- spatial step: within-frame/window, family 2D RoPE on the ORIGINAL q/k.
        q_s, k_s = _apply_vision_rotary(q, k, *position_embeddings)
        if seg is not None:
            # Equal-length segments carry the block-diagonal structure on a batch axis
            # instead of an (N, N) additive mask
            return attn.proj(_segment_sdpa(q_s, k_s, v_mixed, seg, attn.scaling))
        # Ragged segments (2.5 window attention at resolutions not divisible by the
        # window)
        out = F.scaled_dot_product_attention(
            q_s.transpose(0, 1).unsqueeze(0),                      # (1, H, N, d)
            k_s.transpose(0, 1).unsqueeze(0),
            v_mixed.transpose(0, 1).unsqueeze(0),
            attn_mask=attention_mask, scale=attn.scaling,
        )
        return attn.proj(out.transpose(1, 2).reshape(n, -1))


class QwenMEMVideoEncoder(QwenMEMEncoderBase):
    """Qwen2.5-VL MEM encoder: window attention + window permutation on top of the
    shared skeleton. See the module docstring for the family differences."""

    def __init__(self, temporal_stride: int = 4, rope_theta: float = 10000.0):
        super().__init__(temporal_stride, rope_theta)
        self._blocks_take_mask: bool | None = None   # one-time upstream capability probe

    def forward(
        self,
        visual: nn.Module,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        num_frames: int,
        target_frame_index: int | None = None,
        grid_key: tuple | None = None,
    ) -> torch.Tensor:
        """Encode ``B * T`` frames laid out frame-minor within each batch item.

        ``pixel_values``: ``(B * T * P_raw, patch_dim)`` — the flattened per-frame patch
        rows, ordered ``[b0t0, b0t1, ..., b1t0, ...]``.
        ``grid_thw``: ``(B * T, 3)``, one row per frame, all rows identical.

        Returns ``(B, x, P_merged, out_hidden)`` with ``x == T`` when
        ``target_frame_index`` is None, else ``x == 1``. Causal temporal attention keeps
        a frame's tokens from depending on later frames.
        """
        batch_size = self._validate(grid_thw, num_frames, grid_key)
        (position_embeddings, cu_seqlens, cu_window_seqlens,
         window_index, inv_window_index) = self._geometry(visual, grid_thw, grid_key)

        # Preamble — patch-embed, then the window permutation (verbatim from upstream
        # ``Qwen2_5_VisionTransformerPretrainedModel.forward`` minus the cached geometry).
        hidden = visual.patch_embed(pixel_values.type(visual.dtype))
        seq_len = hidden.shape[0]
        unit = visual.spatial_merge_unit
        hidden = hidden.reshape(seq_len // unit, unit, -1)[window_index, :, :]
        hidden = hidden.reshape(seq_len, -1)
        tokens_per_frame = seq_len // (batch_size * num_frames)

        blocks_take_mask = self._takes_mask(visual)
        # Segment size for the batched-SDPA blocks, resolved ONCE per call (each probe
        # is a device sync; per block it would be one sync per block).
        segs = self._segment_cache.get(grid_key) if grid_key is not None else None
        if segs is None:
            segs = (self._uniform_segment(cu_seqlens), self._uniform_segment(cu_window_seqlens))
            if grid_key is not None:
                self._segment_cache[grid_key] = segs
        seg_full, seg_window = segs
        for block_index, block in enumerate(visual.blocks):
            full_att = block_index in visual.fullatt_block_indexes
            cu_seqlens_now = cu_seqlens if full_att else cu_window_seqlens
            seg = seg_full if full_att else seg_window
            # ``start=1`` matches the SigLIP MEM encoder: the temporal step lands on the
            # ``temporal_stride``-th block, not the 0th (an untouched block runs first).
            apply_mem = num_frames > 1 and (block_index + 1) % self.temporal_stride == 0
            # The dense mask is (N, N) with N = B*T*P_raw -- 679 MB at B=24/T=3/224px.
            # Equal-length segments make it unnecessary everywhere (the batched paths
            # express the same block-diagonal structure as a batch axis), so it is only
            # built for the ragged fallback.
            attention_mask = (
                self._block_diag_mask(hidden, cu_seqlens_now)
                if seg is None and (apply_mem or blocks_take_mask) else None
            )

            if apply_mem:
                hidden = self._checkpointed(
                    self._mem_block, block, hidden, position_embeddings, attention_mask,
                    seg, batch_size, num_frames, tokens_per_frame,
                )
            else:
                hidden = self._checkpointed(
                    self._plain_block, block, hidden, position_embeddings,
                    attention_mask if blocks_take_mask else None, cu_seqlens_now, seg,
                )

        # Merger: 2x2 spatial merge + projection to out_hidden_size, then undo the
        # window permutation (exactly as upstream).
        hidden = visual.merger(hidden)
        hidden = hidden[inv_window_index, :]
        return self._per_frame(hidden, batch_size, num_frames, target_frame_index)

    # ------------------------------------------------------------- family bits

    def _compute_geometry(self, visual: nn.Module, grid_thw: torch.Tensor):
        """This tower's grid-derived tensors: the window-permuted 2D RoPE (as cos/sin),
        both segment-boundary vectors, and the window permutation with its inverse."""
        rotary = visual.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens = visual.get_window_index(grid_thw)
        # Fully-padded windows produce repeated boundaries (upstream pads the grid to a
        # whole number of windows even when it already divides evenly).
        cu_window_seqlens = torch.unique_consecutive(
            torch.tensor(cu_window_seqlens, device=grid_thw.device, dtype=torch.int32)
        )
        seq_len = rotary.shape[0]
        unit = visual.spatial_merge_unit
        rotary = rotary.reshape(seq_len // unit, unit, -1)[window_index, :, :]
        rotary = rotary.reshape(seq_len, -1)
        emb = torch.cat((rotary, rotary), dim=-1)
        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        return ((emb.cos(), emb.sin()), cu_seqlens, cu_window_seqlens,
                window_index, torch.argsort(window_index))

    def _takes_mask(self, visual: nn.Module) -> bool:
        """Does this transformers version's vision block accept ``attention_mask``?

        4.53 did, 5.x does not (it takes ``cu_seqlens``). Probed rather than pinned to a
        version, and cached: ``inspect.signature`` per forward would run 9x per step.
        """
        if self._blocks_take_mask is None:
            import inspect

            self._blocks_take_mask = "attention_mask" in inspect.signature(
                visual.blocks[0].forward
            ).parameters
        return self._blocks_take_mask

    @staticmethod
    def _uniform_segment(cu_seqlens) -> int | None:
        """Common segment length, or None when the segments differ.

        The batched blocks need every attention segment to be the same length. That
        holds for the frame segments (fixed square resolution) and for the window
        segments whenever the image side divides evenly by the window (224px does:
        224 = 2x112) — but a partial trailing window would break it, so this is probed
        rather than assumed.
        """
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        if lengths.numel() == 0:
            return None
        return int(lengths[0]) if bool((lengths == lengths[0]).all()) else None

    @staticmethod
    def _block_diag_mask(hidden, cu_seqlens):
        """Additive (1, 1, N, N) block-diagonal mask from cu_seqlens (replaces the
        4.53-era ``visual._prepare_attention_mask``, removed in transformers 5.x).

        Built from a segment-id broadcast rather than a Python loop over cu_seqlens:
        at our shapes that loop is one device->host sync and one slice-write kernel per
        window (288 windows per call at B=24/T=3), on every block.
        """
        n = hidden.shape[0]
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
        seg = torch.repeat_interleave(
            torch.arange(lengths.shape[0], device=cu_seqlens.device), lengths, output_size=n,
        )                                                    # (N,) segment id per token
        return torch.where(
            seg[:, None] == seg[None, :],
            torch.zeros((), device=hidden.device, dtype=hidden.dtype),
            torch.full((), torch.finfo(hidden.dtype).min,
                       device=hidden.device, dtype=hidden.dtype),
        )[None, None]

    @staticmethod
    def _plain_block(block, hidden, position_embeddings, attention_mask, cu_seqlens, seg):
        """Base ``_plain_block`` plus this family's ragged fallback: with window
        attention, one call per WINDOW — 288 of them per block at B=24/T=3/224px —
        so unequal windows hand the packed sequence back to the upstream block."""
        if seg is None:
            kwargs = {} if attention_mask is None else {"attention_mask": attention_mask}
            return block(
                hidden,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return QwenMEMEncoderBase._plain_block(block, hidden, position_embeddings, seg)
