"""Observation struct for the Z-sight model (Qwen image inputs + prompt + state)."""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch


@dataclasses.dataclass
class QwenObservation:
    """Model input produced by ``ZSightProcessor``.

    Images enter as Qwen-ViT ``pixel_values`` (flattened patches) + ``image_grid_thw``,
    one entry per camera (role-named key). Both carry an explicit frame axis ``T``: the
    MEM history window when ``use_mem_video_encoder`` is on, else ``T == 1`` (current
    frame only). The prompt is Qwen chat-format ``input_ids`` (+ mask) carrying one
    ``<|vision_start|>{image_pad...}<|vision_end|>`` block per prefix frame (role order);
    the model scatters ViT embeddings into the placeholder positions. Vision-expert
    futures (optional) are per-camera, per-frame pixel_values/grids/masks.
    """

    pixel_values: dict[str, torch.Tensor]       # cam -> (B, T, P_raw, patch_dim)
    image_grid_thw: dict[str, torch.Tensor]     # cam -> (B, T, 3)
    image_masks: dict[str, torch.Tensor]        # cam -> (B,)
    image_roles: dict[str, torch.Tensor]        # cam -> (B,)
    input_ids: torch.Tensor                      # (B, L)
    attention_mask: torch.Tensor                 # (B, L)
    state: torch.Tensor                          # (B, action_dim)

    future_pixel_values: Optional[dict[str, torch.Tensor]] = None   # cam -> (B, F, P_raw, patch_dim)
    future_image_grid_thw: Optional[dict[str, torch.Tensor]] = None # cam -> (B, F, 3)
    future_image_masks: Optional[dict[str, torch.Tensor]] = None    # cam -> (B, F)
    action_pad_mask: Optional[torch.Tensor] = None                  # (B, H) True = real
    # model_type="fast": True on the FAST action span (CE-supervised positions).
    token_loss_mask: Optional[torch.Tensor] = None                  # (B, L)

    @classmethod
    def from_dict(cls, data: dict) -> "QwenObservation":
        return cls(
            pixel_values=data["pixel_values"],
            image_grid_thw=data["image_grid_thw"],
            image_masks=data["image_mask"],
            image_roles=data["image_role"],
            input_ids=data["input_ids"],
            attention_mask=data["attention_mask"],
            state=data["state"],
            future_pixel_values=data.get("future_pixel_values"),
            future_image_grid_thw=data.get("future_image_grid_thw"),
            future_image_masks=data.get("future_obs_valid_mask"),
            action_pad_mask=data.get("action_pad_mask"),
            token_loss_mask=data.get("token_loss_mask"),
        )
