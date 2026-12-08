"""Z-sight processor — holds the Qwen transform chain and the model-input contract.

Owns the collator, ``to_model_input``, ``decode_action`` and the statistics contract, and
builds the Qwen sample dict (pixel_values + grid_thw + tokenized prompt) via
:func:`~z_sight.models.vla.transforms.build_qwen_transforms`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from z_sight.data.gr00t.interfaces import BaseProcessor
from z_sight.data.transforms.state_action import RELATIVE_STATS_MODALITY
from z_sight.models.vla.collate import NestedCollator
from z_sight.models.vla.transforms import build_qwen_transforms
from z_sight.models.vla.types import QwenObservation


class ZSightProcessor(BaseProcessor):
    def __init__(
        self,
        modality_configs: dict,
        image_processor,
        tokenizer,
        max_token_len: int,
        use_vision_expert: bool,
        video_roles: dict[str, list[int]] | None = None,
        image_size: int = 224,
        default_prompt: str = "",
        action_transforms: dict[str, Any] | None = None,
        action_dim: int | None = None,
        use_mem_video_encoder: bool = False,
        mem_video_target_frame_index: int | None = None,
        state_input: str = "discrete",
        state_dim: int | None = None,
        fast_tokenizer_path: str | None = None,
        max_action_tokens: int = 256,
        fast_clip_bound: float = 1.0,
        keep_flow_actions: bool = False,
        image_aspect: str = "square",
        img_history_dup_prob: float = 0.0,
        image_aug_crop_scale: float | None = None,
        need_future_frames: bool | None = None,
        image_aug_rotation_deg: float = 0.0,
        image_aug_color_jitter: bool = False,
        state_action_norm: str = "quantile",
    ):
        self.modality_configs = modality_configs
        self.state_action_norm = state_action_norm
        self.video_roles = video_roles or {}
        self.max_token_len = max_token_len
        self.use_vision_expert = use_vision_expert
        self.image_size = image_size
        self.default_prompt = default_prompt
        self.action_transforms = action_transforms or {}
        self.action_dim = action_dim
        self.keep_flow_actions = keep_flow_actions

        # fast_tokenizer_path set (model_type="fast"): actions are supervised as discrete
        # tokens through the LM head instead of a flow-matching action expert. "official"
        # resolves to the released universal FAST+ tokenizer.
        if fast_tokenizer_path is not None:
            from z_sight.models.vla.tokenizer import QwenFastPromptTokenizer

            self.fast_tokenizer = QwenFastPromptTokenizer(
                tokenizer,
                fast_pretrained=None if fast_tokenizer_path == "official" else fast_tokenizer_path,
                max_action_tokens=max_action_tokens,
                clip_bound=fast_clip_bound,
            )
        else:
            self.fast_tokenizer = None

        self.statistics: dict[str, Any] | None = None
        self.training = True
        self._collator = NestedCollator()
        self.train_chain, self.eval_chain = build_qwen_transforms(
            modality_configs, self.video_roles, image_processor, tokenizer,
            max_token_len, use_vision_expert, image_size, default_prompt,
            action_transforms=self.action_transforms, action_dim=action_dim,
            use_mem_video_encoder=use_mem_video_encoder,
            mem_video_target_frame_index=mem_video_target_frame_index,
            state_input=state_input, state_dim=state_dim,
            fast_tokenizer=self.fast_tokenizer,
            max_action_tokens=max_action_tokens,
            keep_flow_actions=keep_flow_actions,
            image_aspect=image_aspect,
            img_history_dup_prob=img_history_dup_prob,
            image_aug_crop_scale=image_aug_crop_scale,
            image_aug_rotation_deg=image_aug_rotation_deg,
            image_aug_color_jitter=image_aug_color_jitter,
            state_action_norm=state_action_norm,
            need_future_frames=need_future_frames,
        )

    # ---- statistics ----
    def set_statistics(self, statistics: dict[str, Any], override: bool = False) -> None:
        self.statistics = statistics
        self.train_chain.set_statistics(statistics)
        self.eval_chain.set_statistics(statistics)
        self._assert_relative_stats_present(statistics)

    def _assert_relative_stats_present(self, statistics: dict[str, Any]) -> None:
        """Fail if a codec embodiment lacks its domain's stats bucket."""
        lo, hi = ("min", "max") if self.state_action_norm == "bounds" else ("q01", "q99")
        for emb, spec in self.action_transforms.items():
            bucket = RELATIVE_STATS_MODALITY[spec.domain]
            rel = (statistics.get(emb) or {}).get(bucket) or {}
            missing = [
                sub for sub in spec.refs
                if sub not in rel or lo not in rel[sub] or hi not in rel[sub]
            ]
            if missing:
                raise ValueError(
                    f"Embodiment {emb!r} trains {spec.transform!r}/{spec.domain!r} actions "
                    f"but its {bucket} stats are missing/incomplete for {sorted(missing)}. "
                    f"Generate them first: scripts/data/generate_relative_stats.py"
                )

    def _stat(self, emb, modality, group, stat_type) -> np.ndarray:
        if self.statistics is None:
            raise ValueError("ZSightProcessor.statistics is not set; call set_statistics(...) first.")
        return np.asarray(self.statistics[emb][modality][group][stat_type], dtype=np.float32)

    def get_modality_configs(self) -> dict:
        return self.modality_configs

    # ---- chains ----
    def chain(self, train: bool | None = None):
        use_train = self.training if train is None else train
        return self.train_chain if use_train else self.eval_chain

    def __call__(self, messages, train: bool | None = None) -> dict[str, Any]:
        vla = messages[0]["content"] if isinstance(messages, list) else messages
        return self.chain(train)(vla)

    @property
    def collator(self):
        return self._collator

    # ---- decode ----
    def decode_action(self, action, embodiment_tag, state=None) -> dict[str, np.ndarray]:
        emb = embodiment_tag.value if hasattr(embodiment_tag, "value") else embodiment_tag
        decoded = self.eval_chain.unapply(
            {"action": np.asarray(action, dtype=np.float32), "embodiment": emb}
        )
        return {
            k.split(".", 1)[1]: np.asarray(v, dtype=np.float32)
            for k, v in decoded.items()
            if isinstance(k, str) and k.startswith("action.")
        }

    def to_model_input(self, batch):
        # model_type="fast": the action chunk rides in `input_ids` as FAST tokens (with
        # token_loss_mask), and QwenFastTokenizeTransform deliberately dropped the float
        # "actions" target so the flow-matching loss can never engage silently.
        actions = (
            batch["actions"]
            if (self.fast_tokenizer is None or self.keep_flow_actions)
            else None
        )
        return QwenObservation.from_dict(batch), actions

    def train(self):
        self.training = True

    def eval(self):
        self.training = False
