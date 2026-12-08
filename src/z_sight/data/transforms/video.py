"""Video transforms operating on flat ``video.<role>`` entries.

Each entry is a ``(T, H, W, C)`` uint8 array spanning a camera's full loaded window
(history + current + future). Augmentation samples *one* parameter set per camera
per call and applies it to **all T frames**, so a camera's history and its
vision-expert future GT receive identical geometry/color — a hard requirement for
consistent future-latent targets. Crops are random in training and centered in
evaluation; rotation and color jitter are train-only. Output resizing also runs
in evaluation / serving.

Augmentation: geometry (RandomResizedCrop + small rotation) on non-wrist roles only,
color jitter on all roles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torchvision.transforms.v2 as T2
import torchvision.transforms.v2.functional as TF
import torch.nn.functional as F

from z_sight.data.transforms.base import ModalityTransform

def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """PyTorch version of resize_with_pad. Resizes an image to a target height and width without distortion
    by padding with black. If the image is float32, it must be in the range [-1, 1].

    Args:
        images: Tensor of shape [*b, h, w, c] or [*b, c, h, w]
        height: Target height
        width: Target width
        mode: Interpolation mode ('bilinear', 'nearest', etc.)

    Returns:
        Resized and padded tensor with same shape format as input
    """
    # Check if input is in channels-last format [*b, h, w, c] or channels-first [*b, c, h, w]
    if images.shape[-1] <= 4:  # Assume channels-last format
        channels_last = True
        # Convert to channels-first for torch operations
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension
        images = images.permute(0, 3, 1, 2)  # [b, h, w, c] -> [b, c, h, w]
    else:
        channels_last = False
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension

    batch_size, channels, cur_height, cur_width = images.shape

    # Calculate resize ratio
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    if images.dtype not in (torch.uint8, torch.float32):
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # Resize (skipped when the input is already at the fit size, e.g. pre-shrunk
    # by VideoResizedCrop — then only padding remains)
    if (resized_height, resized_width) == (cur_height, cur_width):
        resized_images = images
    else:
        resized_images = F.interpolate(
            images, size=(resized_height, resized_width), mode=mode, align_corners=False if mode == "bilinear" else None
        )
        if images.dtype == torch.uint8:
            resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
        elif images.dtype == torch.float32:
            resized_images = resized_images.clamp(-1.0, 1.0)
        else:
            raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # Calculate padding
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    # Pad
    constant_value = 0 if images.dtype == torch.uint8 else -1.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),  # left, right, top, bottom
        mode="constant",
        value=constant_value,
    )

    # Convert back to original format if needed
    if channels_last:
        padded_images = padded_images.permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]
        if batch_size == 1 and images.shape[0] == 1:
            padded_images = padded_images.squeeze(0)  # Remove batch dimension if it was added

    return padded_images


def to_video_bt_c_h_w(image: torch.Tensor) -> torch.Tensor:
    """Coerce a 4D image or 5D video to channels-first video (B, T, C, H, W).

    A 4D image becomes a 1-frame video. Accepts channels-first or channels-last.
    """
    if image.ndim == 4:
        if image.shape[1] == 3:                  # (B,C,H,W)
            video = image.unsqueeze(1)
        elif image.shape[-1] == 3:               # (B,H,W,C)
            video = image.permute(0, 3, 1, 2).unsqueeze(1).contiguous()
        else:
            raise ValueError(f"Unsupported 4D image layout: {tuple(image.shape)}")
    elif image.ndim == 5:
        if image.shape[2] == 3:                  # (B,T,C,H,W)
            video = image
        elif image.shape[-1] == 3:               # (B,T,H,W,C)
            video = image.permute(0, 1, 4, 2, 3).contiguous()
        else:
            raise ValueError(f"Unsupported 5D image layout: {tuple(image.shape)}")
    else:
        raise ValueError(f"Expected 4D or 5D image tensor, got rank {image.ndim}")
    return video


def uint8_to_neg1_1(value, key: str = "image"):
    """uint8 image/video in [0, 255] -> float [-1, 1]; non-uint8 passes through unchanged.

    numpy uint8 is normalized as-is; torch uint8 is additionally permuted to channels-first
    ((B,[T,]H,W,C) -> (B,[T,]C,H,W)). ``key`` is used only for error messages.
    """
    if hasattr(value, "dtype") and value.dtype == np.uint8:
        return value.astype(np.float32) / 255.0 * 2.0 - 1.0
    if hasattr(value, "dtype") and value.dtype == torch.uint8:
        image = value.to(torch.float32)
        if image.ndim == 4:
            if image.shape[-1] == 3:
                image = image.permute(0, 3, 1, 2)
            elif image.shape[1] != 3:
                raise ValueError(f"Unsupported torch image layout for {key}: {tuple(image.shape)}")
        elif image.ndim == 5:
            if image.shape[-1] == 3:
                image = image.permute(0, 1, 4, 2, 3)
            elif image.shape[2] != 3:
                raise ValueError(f"Unsupported torch image layout for {key}: {tuple(image.shape)}")
        else:
            raise ValueError(f"Unsupported torch image rank for {key}: {image.ndim}")
        return image / 255.0 * 2.0 - 1.0
    return value


def _to_tchw(arr: np.ndarray) -> torch.Tensor:
    """(T, H, W, C) uint8 ndarray -> (T, C, H, W) uint8 torch tensor."""
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(arr, dtype=np.uint8)))
    return t.permute(0, 3, 1, 2).contiguous()


def _to_thwc(t: torch.Tensor) -> np.ndarray:
    """(T, C, H, W) uint8 torch tensor -> (T, H, W, C) uint8 ndarray."""
    return t.permute(0, 2, 3, 1).contiguous().numpy().astype(np.uint8)


class VideoResizeWithPad(ModalityTransform):
    """Aspect-preserving resize to ``size`` with black padding (no aug; always on).

    ``size`` is an int (square) or a ``(height, width)`` pair; wraps
    :func:`resize_with_pad_torch`.
    """

    def __init__(self, apply_to: list[str], size: int | tuple[int, int] = 224):
        super().__init__(apply_to=apply_to)
        self.height, self.width = (size, size) if isinstance(size, int) else size

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            arr = np.ascontiguousarray(np.asarray(data[key], dtype=np.uint8))  # (T,H,W,C)
            r = resize_with_pad_torch(torch.from_numpy(arr), self.height, self.width)
            if r.ndim == 3:  # single-frame window squeezed by resize_with_pad_torch
                r = r.unsqueeze(0)
            data[key] = r.numpy().astype(np.uint8)
        return data


def _native_height_size(h: int, w: int, height: int, width_multiple: int) -> tuple[int, int]:
    return height, max(1, round(w * height / h / width_multiple)) * width_multiple


class VideoResizeNativeHeight(ModalityTransform):
    """Aspect-preserving resize to a fixed ``height``; the width follows each
    source's own aspect ratio, snapped to the nearest multiple of
    ``width_multiple`` """

    def __init__(self, apply_to: list[str], height: int = 224, width_multiple: int = 32):
        super().__init__(apply_to=apply_to)
        self.height = int(height)
        self.multiple = int(width_multiple)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            arr = np.ascontiguousarray(np.asarray(data[key], dtype=np.uint8))  # (T,H,W,C)
            t = torch.from_numpy(arr).permute(0, 3, 1, 2)  # (T,C,H,W)
            h, w = int(t.shape[-2]), int(t.shape[-1])
            out_hw = _native_height_size(h, w, self.height, self.multiple)
            if out_hw != (h, w):
                t = F.interpolate(t, size=out_hw, mode="bilinear",
                                  align_corners=False)
                t = torch.round(t).clamp(0, 255).to(torch.uint8)
            data[key] = t.permute(0, 2, 3, 1).contiguous().numpy()
        return data


class VideoResizedCrop(ModalityTransform):
    """Aspect-preserving "random zoom": per-dim crop, then resize the crop straight to
    the aspect-fit of the native frame inside ``(size, size)``; shared across T frames;
    **mode-aware**.

    The crop is a ``(s*H, s*W)`` window (same linear fraction on both axes => aspect
    preserved, and always feasible since ``s<=1``). Its resize target uses the same
    ratio formula as :func:`resize_with_pad_torch`, so the downstream
    :class:`VideoResizeWithPad` only pads (its resize is a no-op) and the final
    letterbox geometry matches the ``resize_with_pad`` convention exactly.

    With ``native_height_width_multiple`` set, ``size`` is the output height instead:
    resize directly to the native-aspect grid, with width derived from the ORIGINAL
    frame rather than the rounded crop. The following :class:`VideoResizeNativeHeight`
    is then a no-op, avoiding downsampling to a square-fit size and upsampling again.

    - train: random scale ``s ~ U(scale)`` AND random crop position — real spatial+scale aug.
    - eval: deterministic CENTER crop at ``s = mean(scale)`` — same crop *fraction* as the
      typical train crop, only the position differs (no train/eval geometry gap).
    """

    def __init__(
        self,
        apply_to: list[str],
        size: int = 224,
        scale: tuple[float, float] = (0.9, 1.0),
        *,
        native_height_width_multiple: int | None = None,
    ):
        super().__init__(apply_to=apply_to)
        self.size = int(size)
        self.native_height_width_multiple = native_height_width_multiple
        self.scale = (float(scale[0]), float(scale[1]))  # per-dim LINEAR fraction range
        self.eval_scale = (self.scale[0] + self.scale[1]) / 2.0

    def _crop_box(self, h: int, w: int) -> tuple[int, int, int, int]:
        """Return ``(i, j, ch, cw)``: a ``(s*h, s*w)`` box (aspect preserved). Train uses a
        random scale + random top-left; eval uses ``mean(scale)`` + a centered top-left."""
        if self.training:
            s = self.scale[0] + float(torch.rand(()).item()) * (self.scale[1] - self.scale[0])
        else:
            s = self.eval_scale
        ch = max(1, min(h, int(round(s * h))))
        cw = max(1, min(w, int(round(s * w))))
        if self.training:
            i = int(torch.randint(0, h - ch + 1, ()).item())
            j = int(torch.randint(0, w - cw + 1, ()).item())
        else:
            i, j = (h - ch) // 2, (w - cw) // 2
        return i, j, ch, cw

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            t = _to_tchw(data[key])  # (T,C,H,W) uint8
            h, w = t.shape[-2], t.shape[-1]
            i, j, ch, cw = self._crop_box(h, w)  # one box, shared over T
            if self.native_height_width_multiple is None:
                ratio = max(h / self.size, w / self.size)
                out_hw = [int(h / ratio), int(w / ratio)] if ratio > 1.0 else [h, w]
            else:
                out_hw = list(_native_height_size(h, w, self.size, self.native_height_width_multiple))
            t = TF.resized_crop(t, i, j, ch, cw, out_hw, antialias=False)
            data[key] = _to_thwc(t)
        return data


class VideoRandomRotation(ModalityTransform):
    """Train-only small random rotation; shared across T frames."""

    def __init__(self, apply_to: list[str], degrees: float = 5.0):
        super().__init__(apply_to=apply_to)
        self.degrees = float(degrees)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.training:
            return data
        for key in self.apply_to:
            if key not in data:
                continue
            angle = float(torch.empty(1).uniform_(-self.degrees, self.degrees).item())
            t = _to_tchw(data[key])
            t = TF.rotate(t, angle)
            data[key] = _to_thwc(t)
        return data


class VideoColorJitter(ModalityTransform):
    """Train-only brightness/contrast/saturation/hue jitter; shared across T frames."""

    def __init__(
        self,
        apply_to: list[str],
        brightness: float = 0.3,
        contrast: float = 0.4,
        saturation: float = 0.5,
        hue: float = 0.05,
    ):
        super().__init__(apply_to=apply_to)
        self._b = [max(0.0, 1.0 - brightness), 1.0 + brightness] if brightness else None
        self._c = [max(0.0, 1.0 - contrast), 1.0 + contrast] if contrast else None
        self._s = [max(0.0, 1.0 - saturation), 1.0 + saturation] if saturation else None
        self._h = [-hue, hue] if hue else None

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.training:
            return data
        for key in self.apply_to:
            if key not in data:
                continue
            t = _to_tchw(data[key])
            order, b, c, s, h = T2.ColorJitter.get_params(self._b, self._c, self._s, self._h)
            f = t.to(torch.float32).div_(255.0)
            for fn_id in order:
                if fn_id == 0 and b is not None:
                    f = TF.adjust_brightness(f, b)
                elif fn_id == 1 and c is not None:
                    f = TF.adjust_contrast(f, c)
                elif fn_id == 2 and s is not None:
                    f = TF.adjust_saturation(f, s)
                elif fn_id == 3 and h is not None:
                    f = TF.adjust_hue(f, h)
            t = f.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)
            data[key] = _to_thwc(t)
        return data


class VideoHistoryColdStart(ModalityTransform):
    """Train-only cold-start augmentation for the frame-history window.

    With probability ``prob`` (per sample), draws ``k ~ U{1..cur}`` once and overwrites
    the ``k`` oldest history frames of EVERY camera with copies of the frame at index
    ``k``; the current frame and any future (vision-expert GT) frames are never
    touched. ``k == cur`` reproduces a fresh deployment buffer (history == repeats of
    the current frame), smaller ``k`` a partially refilled one — at inference the
    history starts cold and is never an expert trajectory, so expert-only training
    histories overfit.

    NOTE: in the future, if we add history state as input, we should do random duplicate
    just as for video.
    """

    def __init__(self, apply_to: list[str], modality_configs, prob: float):
        super().__init__(apply_to=apply_to)
        self.modality_configs = modality_configs
        self.prob = float(prob)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.training or self.prob <= 0.0:
            return data
        deltas = list(self.modality_configs[data["embodiment"]]["video"].delta_indices)
        cur = deltas.index(0)
        if cur < 1 or float(torch.rand(())) >= self.prob:
            return data
        k = int(torch.randint(1, cur + 1, ()))
        for key in self.apply_to:
            if key not in data:
                continue
            # Copy first: the window may be a view into the loader's shared decode cache.
            frames = np.asarray(data[key]).copy()
            frames[:k] = frames[k]
            data[key] = frames
        return data
