"""EMA teacher for the Qwen2.5-VL vision encoder.

Qwen bundles the ViT and its projector into the single ``visual`` tower (the ``merger``
submodule *is* the projector), so this class owns one EMA copy of that tower.

Exposes ``get_image_features`` with the same signature as
``Qwen2_5_VLModel.get_image_features`` so ``ZSightModel._encode_camera`` can route through
the teacher by swapping the module, and ``.visual`` so the MEM encoder can borrow the
teacher's weights.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


class QwenVisionEncoderEMA(nn.Module):
    """Owns an EMA copy of the Qwen ``visual`` tower (ViT + patch merger).

    EMA params have ``requires_grad=False`` and are persisted in ``state_dict`` for resume.
    """

    def __init__(self, visual: nn.Module, decay: float = 0.9999) -> None:
        super().__init__()
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be in (0, 1); got {decay}")
        self.decay = decay
        self.visual = copy.deepcopy(visual)
        for p in self.parameters():
            p.requires_grad = False
        # EMA in eval mode so dropout behaves deterministically.
        self.eval()

    @torch.no_grad()
    def update(self, live_visual: nn.Module) -> None:
        for ema_p, live_p in zip(self.visual.parameters(), live_visual.parameters()):
            ema_p.data.mul_(self.decay).add_(live_p.data, alpha=1.0 - self.decay)
        for ema_b, live_b in zip(self.visual.buffers(), live_visual.buffers()):
            ema_b.data.copy_(live_b.data)

    @torch.no_grad()
    def get_image_features(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        """Mirror of ``get_image_features`` against the EMA tower — family/version
        generic: transformers 4.x towers return the flat tensor, 5.x (and the Qwen3
        families) wrap it in a ModelOutput whose ``pooler_output`` carries it."""
        out = self.visual(pixel_values.type(self.visual.dtype), grid_thw=grid_thw)
        embeds = getattr(out, "pooler_output", out)
        split_sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        return torch.split(embeds, split_sizes)
