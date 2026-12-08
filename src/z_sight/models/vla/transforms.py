"""Z-sight transform factory.

Data-layer chain (flatten -> video aug -> quantile-normalize -> concat state/action)
followed by the finalize step :class:`ZSightFinalize`, which builds
Qwen-ViT ``pixel_values`` + ``image_grid_thw`` (current frame per camera, fixed resolution)
and tokenizes the prompt with the Qwen tokenizer. Vision-expert future frames are encoded
into per-frame pixel_values/grids for the GT path.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from z_sight.data.transforms.base import ComposedModalityTransform, ModalityTransform
from z_sight.data.transforms.adapter import FlattenVLAStep
from z_sight.data.transforms.action_transform import build_action_transforms
from z_sight.data.transforms.state_action import (
    ConcatStateAction,
    PadActionDim,
    PadStateDim,
    QuantileNormalize,
    BoundsNormalize,
)
from z_sight.data.transforms.video import (
    VideoColorJitter,
    VideoHistoryColdStart,
    VideoRandomRotation,
    VideoResizeNativeHeight,
    VideoResizeWithPad,
    VideoResizedCrop,
)
from z_sight.data.view_roles import ViewRole, role_key

_WRIST_ROLES = (ViewRole.LEFT_WRIST, ViewRole.RIGHT_WRIST)


class ZSightFinalize(ModalityTransform):
    """Flat dict -> Z-sight sample dict (Qwen pixel_values/grid + tokenized prompt).

    The prompt is the native Qwen2.5-VL-Instruct chat format: each prefix frame appears
    as a ``<|vision_start|>{image_pad x N}<|vision_end|>`` block (camera-role order,
    matching the model's ``_ordered_keys``) inside the user turn, followed by the task
    text. The model scatters ViT embeddings into the ``image_pad`` positions and derives
    2D M-RoPE positions from these ids via ``get_rope_index``.
    """

    def __init__(self, modality_configs, image_processor, tokenizer, max_token_len,
                 use_vision_expert, default_prompt="", use_mem_video_encoder=False,
                 mem_video_target_frame_index=None, image_size=224, state_input="discrete", need_future_frames=None):
        super().__init__()
        self.modality_configs = modality_configs
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_token_len = max_token_len
        self.use_vision_expert = use_vision_expert
        # Future frames are also needed by the FLARE-style control (no expert, alignment loss).
        self.need_future_frames = use_vision_expert if need_future_frames is None else bool(need_future_frames)
        self.use_mem_video_encoder = use_mem_video_encoder
        self.mem_video_target_frame_index = mem_video_target_frame_index
        self.default_prompt = default_prompt
        # px per merged token side, from the family's image processor (28 for
        # Qwen2.5-VL, 32 for Qwen3-VL / Qwen3.5).
        self._merge = int(
            getattr(image_processor, "merge_size", getattr(image_processor, "spatial_merge_size", 2))
        )
        patch_multiple = int(image_processor.patch_size) * self._merge
        if image_size % patch_multiple != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by {patch_multiple} "
                "(this family's ViT patch * spatial merge)."
            )
        # "discrete": 256-bin state text. "continuous": one
        # placeholder token at the end of the user turn that the model overwrites with
        # the projected state (same scatter mechanism as the image placeholders).
        self.state_input = state_input
        if state_input == "continuous":
            from z_sight.models.vla.config import STATE_PLACEHOLDER_TOKEN

            ph = tokenizer.convert_tokens_to_ids(STATE_PLACEHOLDER_TOKEN)
            if ph is None or ph == getattr(tokenizer, "unk_token_id", None):
                raise ValueError(
                    f"tokenizer lacks {STATE_PLACEHOLDER_TOKEN} — cannot place the "
                    "continuous state token for this family."
                )
            self._state_ph_id = int(ph)
            self._state_tail_ids = tokenizer(";", add_special_tokens=False)["input_ids"]
        self._tokens_per_frame = (image_size // patch_multiple) ** 2
        ids = tokenizer.convert_tokens_to_ids(["<|image_pad|>", "<|vision_start|>", "<|vision_end|>"])
        self._image_pad_id, self._vision_start_id, self._vision_end_id = ids
        self._pad_id = tokenizer.pad_token_id
        self._pre_ids = tokenizer(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
            add_special_tokens=False,
        )["input_ids"]
        self._post_ids = tokenizer("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]

    def _encode_images(self, frames: list) -> tuple[np.ndarray, np.ndarray]:
        """list of HWC uint8 -> (pixel_values (N*P_raw, pd) float16, grid_thw (N, 3)).
        """
        try:
            out = self.image_processor(images=frames, return_tensors="np")
            pv, grid = np.asarray(out["pixel_values"]), np.asarray(out["image_grid_thw"])
        except ValueError:
            # transformers 5.x fast image processors only return pt tensors.
            out = self.image_processor(images=frames, return_tensors="pt")
            pv, grid = out["pixel_values"].numpy(), out["image_grid_thw"].numpy()
        return pv.astype(np.float16), grid

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        emb = data["embodiment"]
        deltas = list(self.modality_configs[emb]["video"].delta_indices)
        cur = deltas.index(0)
        video_pad = data.get("_video_pad", {})

        pixel_values, image_grid_thw, image_mask, image_role = {}, {}, {}, {}
        future_pixel_values, future_grid, future_valid = {}, {}, {}

        # Camera-role order, so the prompt's vision-block order matches the model's
        # role-sorted ``_ordered_keys``.
        video_keys = sorted(
            (k for k in data if isinstance(k, str) and k.startswith("video.")),
            key=lambda k: int(ViewRole[k.split(".", 1)[1].upper()]),
        )
        prefix_frames = 1
        slot_tokens: dict[str, int] = {}
        for key in video_keys:
            slot = key.split(".", 1)[1]
            role = int(ViewRole[slot.upper()])
            frames = np.asarray(data[key])  # (T, H, W, C) uint8
            # MEM consumes the history window [-(H-1)*S, ..., 0]; without it only the
            # current frame is encoded (the history frames the loader decoded are dropped).
            past = list(frames[: cur + 1]) if self.use_mem_video_encoder else [frames[cur]]
            # Frames whose tokens enter the prefix: an integer MEM target collapses the
            # window to one frame's tokens (see ZSightModel._encode_camera).
            prefix_frames = (
                1 if (not self.use_mem_video_encoder or self.mem_video_target_frame_index is not None)
                else len(past)
            )
            pv, grid = self._encode_images(past)
            # Always carry an explicit leading frame axis so the collated shapes are
            # (B, T, P_raw, pd) / (B, T, 3) for both the MEM and single-frame paths.
            pixel_values[slot] = pv.reshape(len(past), -1, pv.shape[-1])  # (T, P_raw, pd)
            image_grid_thw[slot] = grid                                   # (T, 3)
            # Merged tokens per frame
            g0 = grid[0]
            slot_tokens[slot] = int(g0[0]) * (int(g0[1]) // self._merge) * (int(g0[2]) // self._merge)
            image_mask[slot] = np.True_
            image_role[slot] = np.int64(role)

            if self.need_future_frames:
                future = frames[cur + 1:]
                if len(future) > 0:
                    fpv, fgrid = self._encode_images(list(future))   # (F*P_raw, pd), (F,3)
                    P_raw = fpv.shape[0] // len(future)
                    future_pixel_values[slot] = fpv.reshape(len(future), P_raw, fpv.shape[-1])
                    future_grid[slot] = fgrid                        # (F, 3)
                    pad = video_pad.get(slot)
                    valid = (~np.asarray(pad, dtype=bool)[cur + 1:]
                             if pad is not None else np.ones(len(future), dtype=bool))
                    future_valid[slot] = valid

        state = np.asarray(data["state"], dtype=np.float32)
        if state.ndim == 2 and state.shape[0] == 1:
            state = state[0]
        actions = np.asarray(data["action"], dtype=np.float32)

        text = data.get("text") or self.default_prompt
        text = text.strip().replace("_", " ").replace("\n", " ")
        # Key-major block order (all prefix frames of camera 0, then camera 1, ...),
        # matching the model's role-sorted scatter order in embed_prefix.
        vision_ids: list[int] = []
        for key in video_keys:
            n_tok = slot_tokens.get(key.split(".", 1)[1], self._tokens_per_frame)
            block = [self._vision_start_id] + [self._image_pad_id] * n_tok + [self._vision_end_id]
            vision_ids += block * prefix_frames
        if self.state_input == "discrete":
            # 256 bins over [-1, 1].
            ds = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            text = f"Task: {text}, State: {' '.join(map(str, ds))};"
            text_ids = self.tokenizer(
                text, add_special_tokens=False, max_length=self.max_token_len, truncation=True,
            )["input_ids"]
        else:
            # One placeholder token at the end of the user turn; the model
            # scatters the projected state into it.
            head = self.tokenizer(
                f"Task: {text}, State: ", add_special_tokens=False,
                max_length=self.max_token_len - 1 - len(self._state_tail_ids), truncation=True,
            )["input_ids"]
            text_ids = head + [self._state_ph_id] + self._state_tail_ids
        ids = self._pre_ids + vision_ids + text_ids + self._post_ids
        # Fixed total length (constant per embodiment) so samples collate by stacking.
        total = len(self._pre_ids) + len(vision_ids) + self.max_token_len + len(self._post_ids)
        input_ids = np.full(total, self._pad_id, dtype=np.int64)
        input_ids[: len(ids)] = ids
        attention_mask = np.zeros(total, dtype=bool)
        attention_mask[: len(ids)] = True

        out: dict[str, Any] = {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "image_mask": image_mask,
            "image_role": image_role,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "state": state,
            "actions": actions,
        }
        if future_pixel_values:
            out["future_pixel_values"] = future_pixel_values
            out["future_image_grid_thw"] = future_grid
            out["future_obs_valid_mask"] = future_valid
        # Masking contract: prefer the (H, D) per-dim validity
        # mask when the loader produced one (invalid/sentinel values), else the (H,)
        # per-timestep pad mask.
        action_pad = data.get("_action_pad")      # raw is_pad (True = clamped/padded)
        action_valid = data.get("_action_valid")  # (H, D) True = trustworthy, if produced
        if isinstance(action_valid, np.ndarray):
            mask = action_valid.astype(bool)
            if action_pad is not None:
                mask = mask & ~np.asarray(action_pad, dtype=bool)[:, None]
            out["action_pad_mask"] = mask  # (H, D) True = supervise this dim
        elif action_pad is not None:
            out["action_pad_mask"] = ~np.asarray(action_pad, dtype=bool)  # (H,)
        return out


class QwenFastTokenizeTransform(ModalityTransform):
    """Append the FAST action postfix to the assistant turn (model_type="fast").

    MUST run after ``ZSightFinalize`` (the
    FAST tokenizer is fitted on the normalized action distribution, and the chat prefix
    — including the discretized state — is already built). Pops the float ``actions``
    target so the flow-matching loss can never engage silently; keeps ``actions_gt``
    for the wrapper's real-action-error metrics. The fixed prompt total grows by
    ``max_action_tokens`` so samples still collate by stacking.
    """

    def __init__(self, tokenizer, pad_id: int, max_action_tokens: int, keep_actions: bool = False):
        super().__init__()
        self.tokenizer = tokenizer
        self.pad_id = pad_id
        self.max_action_tokens = max_action_tokens
        # flow_fast: the float chunk stays a live training target (flow MSE) next to
        # the FAST CE; fast-only pops it so flow can never engage silently.
        self.keep_actions = keep_actions

    def apply(self, sample: dict[str, Any]) -> dict[str, Any]:
        out = dict(sample)
        actions = out.get("actions") if self.keep_actions else out.pop("actions", None)
        ids = np.asarray(out["input_ids"], dtype=np.int64)
        mask = np.asarray(out["attention_mask"], dtype=bool)
        total = ids.shape[0] + self.max_action_tokens
        new_ids = np.full(total, self.pad_id, dtype=np.int64)
        new_ids[: ids.shape[0]] = ids
        new_mask = np.zeros(total, dtype=bool)
        loss_mask = np.zeros(total, dtype=bool)
        n = int(mask.sum())  # unpadded prefix length (ends with the assistant header)
        new_mask[:n] = True
        if actions is not None:
            post = self.tokenizer.action_postfix(actions)
            new_ids[n : n + len(post)] = post
            new_mask[n : n + len(post)] = True
            loss_mask[n : n + len(post)] = True
            out["actions_gt"] = np.asarray(actions, dtype=np.float32)
        out["input_ids"] = new_ids
        out["attention_mask"] = new_mask
        out["token_loss_mask"] = loss_mask
        return out


def build_qwen_transforms(
    modality_configs, video_roles, image_processor, tokenizer, max_token_len,
    use_vision_expert, image_size=224, default_prompt="", need_future_frames=None,
    action_transforms: Mapping[str, Any] | None = None,
    action_dim: int | None = None,
    use_mem_video_encoder: bool = False,
    mem_video_target_frame_index: int | None = None,
    state_input: str = "discrete",
    state_dim: int | None = None,
    fast_tokenizer=None,
    max_action_tokens: int = 256,
    keep_flow_actions: bool = False,
    image_aspect: str = "square",
    img_history_dup_prob: float = 0.0,
    image_aug_crop_scale: float | None = None,
    image_aug_rotation_deg: float = 0.0,
    image_aug_color_jitter: bool = False,
    state_action_norm: str = "quantile",
) -> tuple[ComposedModalityTransform, ComposedModalityTransform]:
    """Return ``(train_chain, eval_chain)`` for the Z-sight model.

    Includes the per-embodiment action codecs (``action_transforms``, from each topology's
    ``action_transform``) that relativize actions BEFORE normalization and route the
    converted keys to their domain's stats bucket, and ``PadActionDim`` so mixed-width
    embodiments share one action projection.

    ``state_input`` (from ``ZSightConfig.state_input``; orthogonal to model_type) picks
    discrete state text vs the continuous placeholder — either
    way the prompt is identical across flow/fast. ``fast_tokenizer`` (a
    ``QwenFastPromptTokenizer``; model_type="fast" only) appends a final
    :class:`QwenFastTokenizeTransform` to both chains.
    """
    all_video = [f"video.{role_key(r)}" for r in ViewRole]
    non_wrist = [f"video.{role_key(r)}" for r in ViewRole if r not in _WRIST_ROLES]

    # "square": letterbox into image_size^2 (legacy; bars are dead tokens).
    # "native_height": aspect-preserving resize to height=image_size, width snapped to
    # the ViT patch*merge multiple — no bars, full vertical resolution, per-embodiment
    # constant token count.
    native_height_width_multiple = None
    if image_aspect == "native_height":
        pm = int(image_processor.patch_size) * int(
            getattr(image_processor, "merge_size", getattr(image_processor, "spatial_merge_size", 2))
        )
        native_height_width_multiple = pm
        resize_transform = VideoResizeNativeHeight(all_video, height=image_size, width_multiple=pm)
    elif image_aspect == "square":
        resize_transform = VideoResizeWithPad(all_video, size=image_size)
    else:
        raise ValueError(f"unknown image_aspect {image_aspect!r} (square | native_height)")

    codecs, relative_keys, relative_modality = build_action_transforms(action_transforms or {})

    def _build(train: bool) -> ComposedModalityTransform:
        transforms: list[ModalityTransform] = [FlattenVLAStep(modality_configs, video_roles)]
        # Train-only viewpoint / lighting augmentation (ZSightConfig.image_aug_*).
        # Crop directly to the final native-height grid, or to the square-fit size
        # before padding. Geometry runs on non-wrist cameras;
        # every transform draws once per camera, shared across the history + future
        # window. Eval chain: center crop at the mean scale, rotation / jitter no-op.
        if image_aug_crop_scale is not None:
            transforms.append(
                VideoResizedCrop(
                    non_wrist, size=image_size, scale=(image_aug_crop_scale, 1.0),
                    native_height_width_multiple=native_height_width_multiple,
                )
            )
        if image_aug_rotation_deg > 0.0:
            transforms.append(VideoRandomRotation(non_wrist, degrees=image_aug_rotation_deg))
        transforms.append(resize_transform)
        if image_aug_color_jitter:
            transforms.append(
                VideoColorJitter(all_video, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.05)
            )
        if img_history_dup_prob > 0.0:
            # After the resize; guarded by self.training,
            # so the eval chain carries it inert.
            transforms.append(
                VideoHistoryColdStart(all_video, modality_configs, prob=img_history_dup_prob)
            )
        # Codecs relativize raw actions BEFORE normalization (need the un-normalized state ref).
        transforms += codecs
        # "quantile": q01/q99 -> [-1, 1], no clipping (default). "bounds": stats min/max -> [-1, 1],
        # clipped on both sides (psi0's action_norm_type=bounds); decode (unapply) mirrors it.
        if state_action_norm not in ("quantile", "bounds"):
            raise ValueError(
                f"state_action_norm must be 'quantile' or 'bounds', got {state_action_norm!r}"
            )
        norm_cls = QuantileNormalize if state_action_norm == "quantile" else BoundsNormalize
        transforms += [
            norm_cls("state"),
            norm_cls(
                "action", relative_keys=relative_keys, relative_modality=relative_modality
            ),
            ConcatStateAction("state", modality_configs),
            ConcatStateAction("action", modality_configs),
        ]
        if action_dim is not None:
            transforms.append(PadActionDim(action_dim))
        # Continuous state feeds one shared state_proj across the mix; widths differ per
        # embodiment, so pad like actions. Discrete state is text -- width-agnostic.
        if state_input == "continuous" and (state_dim or action_dim) is not None:
            transforms.append(PadStateDim(state_dim or action_dim))
        transforms += [
            ZSightFinalize(modality_configs, image_processor, tokenizer, max_token_len,
                           use_vision_expert, default_prompt, use_mem_video_encoder,
                           mem_video_target_frame_index, image_size,
                           state_input=state_input, need_future_frames=need_future_frames),
        ]
        if fast_tokenizer is not None:
            transforms.append(
                QwenFastTokenizeTransform(fast_tokenizer, tokenizer.pad_token_id,
                                          max_action_tokens, keep_actions=keep_flow_actions)
            )
        chain = ComposedModalityTransform(transforms)
        chain.train() if train else chain.eval()
        return chain

    return _build(True), _build(False)
