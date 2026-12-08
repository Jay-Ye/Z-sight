"""Z-sight wrapper + factories (registry entry points).

Public API (imported by ``register.py``): ``build_qwen_model``, ``build_qwen_processor``,
``ZSightWrapper``.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator
import os
import torch

from z_sight.config.config import DataConfig
from z_sight.models.base import BaseVLAWrapper
from z_sight.models.vla.collate import _obs_to_device
from z_sight.models.vla.config import ZSightConfig, ZSightModelConfig
from z_sight.models.vla.flow_model import ZSightModel
from z_sight.models.vla.processor import ZSightProcessor

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Factories
# --------------------------------------------------------------------------- #

def _debug_hf_config(qcfg: ZSightConfig):
    """Tiny RANDOM Qwen2.5-VL config (CI/smoke). Vision patch params MUST match the real
    image processor (patch 14 / merge 2 / temporal 2 / 3ch) so pixel_values line up; vocab
    must cover the real Qwen tokenizer ids; out_hidden == text hidden (shared role emb)."""
    from transformers import Qwen2_5_VLConfig

    return Qwen2_5_VLConfig(
        text_config=dict(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, intermediate_size=256, vocab_size=152064,
            rope_scaling={"type": "mrope", "mrope_section": [4, 6, 6]}, rms_norm_eps=1e-6,
        ),
        vision_config=dict(
            depth=2, hidden_size=64, num_heads=4, out_hidden_size=128, intermediate_size=128,
            patch_size=14, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
        ),
        # Real-tokenizer special ids; hub checkpoints carry these in config.json but a
        # hand-built config does not, and get_rope_index / the placeholder scatter need them.
        vision_start_token_id=151652, vision_end_token_id=151653,
        image_token_id=151655, video_token_id=151656,
    )


def build_qwen_model(model_cfg: ZSightModelConfig) -> ZSightModel:
    """Build the z_sight model selected by ``model_cfg.model_type``.
    """
    qcfg = model_cfg.to_zsight_config()
    hf_config = _debug_hf_config(qcfg) if os.getenv("DEBUG_TINY") else None
    state_token_id = None
    if qcfg.state_input == "continuous":
        from transformers import AutoTokenizer

        from z_sight.models.vla.config import STATE_PLACEHOLDER_TOKEN

        tok = AutoTokenizer.from_pretrained(qcfg.pretrained_path or qcfg.qwen_model_id)
        state_token_id = tok.convert_tokens_to_ids(STATE_PLACEHOLDER_TOKEN)
        if state_token_id is None:
            raise ValueError(f"tokenizer lacks {STATE_PLACEHOLDER_TOKEN}")
    if qcfg.model_type in ("fast", "flow_fast"):
        from z_sight.models.vla.fast_model import (
            ZSightFastModel,
            ZSightFlowFastModel,
        )

        cls = ZSightFastModel if qcfg.model_type == "fast" else ZSightFlowFastModel
        model: ZSightModel = cls(qcfg, hf_config=hf_config, state_token_id=state_token_id)
    else:
        model = ZSightModel(qcfg, hf_config=hf_config, state_token_id=state_token_id)
    if qcfg.model_type in ("fast", "flow_fast") or model_cfg.reserve_fast_tokens:
        # Register the appended action-token block and grow the embedding/lm_head
        from transformers import AutoTokenizer

        from z_sight.models.vla.tokenizer import ensure_action_tokens
        from z_sight.tokenizer.fast import FastActionTokenizer

        # A fitted tokenizer's processor_config pins the action_dim it was fit on; the
        # model's dims must win or decode() reshapes to the wrong width (encode reads
        # the input shape, so only the recon/decode_ok diagnostics were affected).
        ftok = FastActionTokenizer(
            pretrained=None if (model_cfg.fast_tokenizer_path in (None, "official"))
            else model_cfg.fast_tokenizer_path,
            time_horizon=model_cfg.action_horizon,
            action_dim=model_cfg.action_dim,
        )
        tok = AutoTokenizer.from_pretrained(qcfg.pretrained_path or qcfg.qwen_model_id)
        ensure_action_tokens(tok, model.qwen.prefix, num_tokens=ftok.vocab_size)
    if qcfg.use_vision_expert:
        model.qwen.init_vision_from_backbone()
    return model


def build_qwen_processor(model_cfg: ZSightModelConfig, data_cfg: DataConfig) -> ZSightProcessor:
    from transformers import AutoProcessor

    from z_sight.data.embodiment_topology import EMBODIMENT_TOPOLOGY
    from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
    from z_sight.models.vla.modality import build_modality_config  # model-agnostic

    qcfg = model_cfg.to_zsight_config()
    modality_configs: dict = {}
    video_roles: dict[str, list[int]] = {}
    action_transforms: dict[str, Any] = {}
    for e in list(data_cfg.datasets) + list(data_cfg.val_datasets or []):
        if e.embodiment not in EMBODIMENT_TOPOLOGY:
            raise ValueError(
                f"Unknown embodiment topology {e.embodiment!r}; "
                f"available: {sorted(EMBODIMENT_TOPOLOGY)}"
            )
        topology = EMBODIMENT_TOPOLOGY[e.embodiment]
        emb_value = EmbodimentTag.resolve(e.embodiment).value
        modality_configs[emb_value] = build_modality_config(topology, model_cfg, e.backend)
        video_roles[emb_value] = [int(r) for r in topology.video_roles]
        if topology.action_transform is not None:
            action_transforms[emb_value] = topology.action_transform

    path = model_cfg.pretrained_path or model_cfg.qwen_model_id
    px = qcfg.image_size * qcfg.image_size
    if qcfg.image_aspect == "native_height":
        # The resize transform already emits patch-multiple-aligned sizes; a wide
        # bracket makes the HF smart-resize a no-op (4*px covers up to ~4:1 aspect).
        proc = AutoProcessor.from_pretrained(path, min_pixels=1024, max_pixels=4 * px)
    else:
        proc = AutoProcessor.from_pretrained(path, min_pixels=px, max_pixels=px)
    fast_tokenizer_path = None
    if qcfg.model_type in ("fast", "flow_fast"):
        fast_tokenizer_path = model_cfg.fast_tokenizer_path or "official"
    return ZSightProcessor(
        modality_configs=modality_configs,
        image_processor=proc.image_processor,
        tokenizer=proc.tokenizer,
        max_token_len=qcfg.max_token_len,
        use_vision_expert=qcfg.use_vision_expert,
        need_future_frames=qcfg.use_vision_expert,
        video_roles=video_roles,
        image_size=qcfg.image_size,
        image_aspect=qcfg.image_aspect,
        image_aug_crop_scale=qcfg.image_aug_crop_scale,
        image_aug_rotation_deg=qcfg.image_aug_rotation_deg,
        image_aug_color_jitter=qcfg.image_aug_color_jitter,
        state_action_norm=qcfg.state_action_norm,
        img_history_dup_prob=qcfg.img_history_dup_prob,
        action_transforms=action_transforms,
        action_dim=qcfg.action_dim,
        use_mem_video_encoder=qcfg.use_mem_video_encoder,
        mem_video_target_frame_index=qcfg.mem_video_target_frame_index,
        state_input=qcfg.state_input,
        state_dim=qcfg.state_dim,
        fast_tokenizer_path=fast_tokenizer_path,
        max_action_tokens=qcfg.max_action_tokens,
        fast_clip_bound=qcfg.fast_clip_bound,
        keep_flow_actions=qcfg.model_type == "flow_fast",
    )


# --------------------------------------------------------------------------- #
# Freeze predicate
# --------------------------------------------------------------------------- #

def _obs_to_device_async(obs, device: torch.device):
    """``_obs_to_device`` through pinned host memory + non_blocking copies (same
    values; the copies overlap with the previous kernels instead of stalling the host)."""
    import dataclasses

    def _mv(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _mv(v) for k, v in x.items()}
        if isinstance(x, torch.Tensor):
            if device.type == "cuda" and x.device.type == "cpu":
                return x.pin_memory().to(device, non_blocking=True)
            return x.to(device)
        return x

    return dataclasses.replace(
        obs,
        **{
            f.name: _mv(getattr(obs, f.name))
            for f in dataclasses.fields(obs)
            if getattr(obs, f.name) is not None
        },
    )


def is_frozen(name: str, cfg: ZSightConfig) -> bool:
    if ".prefix.model.visual." in name and cfg.freeze_vision_tower:
        return True
    if ".prefix.model.language_model." in name and cfg.freeze_language_model:
        return True
    if ".prefix.lm_head." in name and cfg.freeze_language_model:
        return True
    if ".action_expert." in name and cfg.freeze_action_expert:
        return True
    if ".vision_expert." in name and cfg.freeze_vision_expert:
        return True
    if any(pattern in name for pattern in cfg.freeze_patterns):
        return True
    return False


# --------------------------------------------------------------------------- #
# Wrapper
# --------------------------------------------------------------------------- #

class ZSightWrapper(BaseVLAWrapper):
    """Adapter for the shared trainer around :class:`ZSightModel`.

    Implements :class:`~z_sight.models.base.BaseVLAWrapper` and
    :class:`~z_sight.models.base.SupportsVisionEMA` (the trainer feature-detects the
    latter via ``isinstance``, so both methods must exist for the EMA to run at all).
    """

    # ------------------------------------------------------------------ #
    # Vision-encoder EMA                                                  #
    # ------------------------------------------------------------------ #

    def setup_vision_ema(self) -> None:
        """Create the vision-encoder EMA teacher (used as the view-GT target).

        Wired only when ``use_vision_expert``
        is on and ``vision_tower_ema_decay`` is set, and skipped when the tower is frozen
        (an EMA of a frozen module never changes). Qwen has no separate projector, so the
        single ``freeze_vision_tower`` flag decides.
        """
        cfg = self.model.config
        decay = getattr(cfg, "vision_tower_ema_decay", None)
        if not cfg.use_vision_expert or decay is None:
            return
        if cfg.freeze_vision_tower:
            return  # EMA of a frozen module never changes
        from z_sight.models.vla.ema_pytorch import QwenVisionEncoderEMA

        self.vision_ema = QwenVisionEncoderEMA(self.model.qwen.prefix.model.visual, decay=decay)
        self.model.vision_ema = self.vision_ema

    def vision_ema_update(self) -> None:
        """EMA-update the teacher from the live Qwen vision tower (per step)."""
        self.vision_ema.update(self.model.qwen.prefix.model.visual)

    def trainable_named_parameters(self) -> Iterator[tuple[str, torch.nn.Parameter]]:
        for name, param in self.model.named_parameters():
            if not is_frozen(name, self.model.config):
                yield name, param

    def apply_freeze(self) -> None:
        cfg = self.model.config
        n_frozen = n_total = 0
        hits = {pattern: 0 for pattern in cfg.freeze_patterns}
        for name, param in self.model.named_parameters():
            n_total += 1
            for pattern in hits:
                if pattern in name:
                    hits[pattern] += 1
            if is_frozen(name, cfg):
                param.requires_grad_(False)
                n_frozen += 1
        unmatched = [pattern for pattern, n in hits.items() if n == 0]
        if unmatched:  # almost always a typo'd module path
            raise ValueError(
                f"model.freeze_patterns pattern(s) matched no parameter: {unmatched}. "
                "Check the substring against the model's parameter names (e.g. 'view_role_emb.')."
            )
        for pattern, n in hits.items():
            print(f"freeze_patterns: {n} params match {pattern!r} -> frozen", flush=True)
        logger.info("z_sight: froze %d/%d parameter tensors", n_frozen, n_total)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled:
            self.model.gradient_checkpointing_enable()
        else:
            self.model.gradient_checkpointing_disable()

    def compute_loss(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        device = self.device
        if os.environ.get("DEBUG"):
            breakpoint()
        obs, actions = self.processor.to_model_input(batch)
        obs = _obs_to_device(obs, device)
        # model_type="fast": the processor returns actions=None — the chunk rides in
        # obs.input_ids as FAST tokens and the model ignores the actions argument.
        if actions is not None:
            actions = actions.to(device=device, dtype=torch.float32)
        out = self.forward_model(obs, actions)
        pred_tokens = out.pop("pred_tokens", None)
        loss_action = out["loss_action"].mean()
        result: dict[str, torch.Tensor] = {"loss_action": loss_action}
        loss = loss_action
        if out.get("loss_fast") is not None:
            loss_fast = out["loss_fast"].mean()
            loss = loss_fast + self.model.config.flow_loss_weight * loss_action
            result["loss_fast"] = loss_fast
        if out.get("loss_view") is not None:
            loss_view = out["loss_view"].mean()
            loss = loss + self.model.config.vision_expert_loss_weight * loss_view
            result["loss_view"] = loss_view
        if out.get("view_copy_baseline") is not None:
            result["view_copy_baseline"] = out["view_copy_baseline"].mean().detach()
        result["loss"] = loss
        if pred_tokens is not None and getattr(self.processor, "fast_tokenizer", None) is not None:
            result.update(self._fast_action_metrics(pred_tokens, obs, batch))
        return result

    @torch.no_grad()
    def _fast_action_metrics(self, pred_tokens, obs, batch) -> dict[str, torch.Tensor]:
        """CE alone hides how wrong the actions are — report the real error.

        Reports ``token_acc`` (supervised
        positions), ``action_l1`` (FAST-decoded predictions vs the decoded GT
        tokens, over decodable samples — the codec's quantization floor is
        factored out), ``fast_decode_ok``, and ``fast_recon_l1`` (GT tokens
        decoded vs GT floats = that quantization floor).
        """
        import numpy as np

        targets = obs.input_ids[:, 1:]
        m = obs.token_loss_mask[:, 1:].to(dtype=torch.bool)
        res: dict[str, torch.Tensor] = {}
        if not bool(m.any()):
            return res
        res["token_acc"] = (((pred_tokens == targets) & m).sum() / m.sum()).float()

        gt = batch.get("actions_gt")
        if gt is None:
            return res
        gt = torch.as_tensor(np.asarray(gt)).float().cpu()
        B, H, D = gt.shape
        ft = self.processor.fast_tokenizer
        fast_vocab = ft.fast_vocab_size

        pred_np = pred_tokens.cpu().numpy()
        tgt_np = targets.cpu().numpy()
        m_np = m.cpu().numpy()
        pred_lists, gt_lists = [], []
        for b in range(B):
            # Positions where GT holds a FAST token (the span's trailing
            # <|im_end|> falls outside the pinned block and is excluded for
            # BOTH sequences — clipping it would corrupt the tail).
            gt_act = ft.qwen_to_act(tgt_np[b][m_np[b]])
            in_block = (gt_act >= 0) & (gt_act < fast_vocab)
            gt_lists.append(gt_act[in_block].tolist())
            pred_act = ft.qwen_to_act(pred_np[b][m_np[b]])[in_block]
            pred_lists.append(np.clip(pred_act, 0, fast_vocab - 1).tolist())

        dec_pred = torch.from_numpy(
            ft.fast.decode(pred_lists, time_horizon=H, action_dim=D)
        ).float()
        dec_gt = torch.from_numpy(
            ft.fast.decode(gt_lists, time_horizon=H, action_dim=D)
        ).float()

        ok = dec_pred.abs().sum(dim=(1, 2)) > 0  # patched decode: zeros = undecodable
        res["fast_decode_ok"] = ok.float().mean()
        if bool(ok.any()):
            res["action_l1"] = (dec_pred[ok] - dec_gt[ok]).abs().mean()
        ok_gt = dec_gt.abs().sum(dim=(1, 2)) > 0
        if bool(ok_gt.any()):
            res["fast_recon_l1"] = (dec_gt[ok_gt] - gt[ok_gt]).abs().mean()
        return res

    @torch.no_grad()
    def predict(self, batch: dict, num_steps: int = 10) -> torch.Tensor:
        """flow integrates the flow ODE and returns continuous actions; fast greedily
        decodes and returns FAST **token ids** that still need the processor's
        ``QwenFastPromptTokenizer`` to become actions."""
        obs, _ = self.processor.to_model_input(batch)
        dev = next(self.model.parameters()).device
        if not getattr(self.model, "_with_action_expert", True):
            obs = _obs_to_device(obs, dev)
            return self.model.sample_actions(
                obs, eos_token_id=self.processor.fast_tokenizer.eos_id
            )
        # Host-side prompt layout from the CPU batch (placeholder positions, grid
        # checks, M-RoPE positions), then an asynchronous pinned H2D copy: the device
        # pass then runs without a single host<->device sync (see PrefixLayout).
        layout = self.model.prefix_layout(obs) if hasattr(self.model, "prefix_layout") else None
        obs = _obs_to_device_async(obs, dev)
        return self.model.sample_actions(str(dev), obs, num_steps=num_steps, layout=layout)
