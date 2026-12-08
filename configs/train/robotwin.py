"""Post-training on RoboTwin 2.0 (clean demonstrations, 50 tasks), from the 14-D adapted Stage-2 checkpoint.

Reference run: 8 GPUs x batch 32 (global batch 256), 100k steps.
"""
from __future__ import annotations

import os

from z_sight.config.config import DataConfig, DatasetEntry, TrainConfig, WandbConfig
from z_sight.models.vla.config import ZSightLaunchConfig, ZSightModelConfig


def get_config() -> ZSightLaunchConfig:
    data_root = os.environ.get('ZSIGHT_ROBOTWIN_DATA', 'data/robotwin2.0-clean480').rstrip('/')
    return ZSightLaunchConfig(
        name='z_sight',
        exp_name='zsight_robotwin',
        init_from=os.environ.get('ZSIGHT_INIT_FROM', 'pretrained/midtrain-adapted'),
        wandb=WandbConfig(
            enabled=True,
            project='z-sight',
        ),
        model=ZSightModelConfig(
            qwen_model_id='Qwen/Qwen3.5-2B',
            load_pretrained=False,
            fast_tokenizer_path='unified48d_union-30x48-v2048-s10',
            reserve_fast_tokens=True,
            state_input='continuous',
            state_dim=48,
            action_horizon=50,
            max_action_tokens=128,
            image_size=256,
            image_aspect='native_height',
            use_vision_expert=True,
            vision_expert_width=1024,
            vision_expert_stride=25,
            vision_expert_frame_cond=True,
            vision_expert_target_norm='token',
            img_history_size=2,
            img_history_dup_prob=0.45,
            vision_tower_ema_decay=0.999,
            view_attn_drop=0.0,
            view_noise_coupling='coupled_floor',
            knowledge_insulation=False,
            view_knowledge_insulation=True,
            use_mem_video_encoder=True,
            mem_video_target_frame_index=-1,
            pytorch_compile_mode='default',
            freeze_vision_tower=False,
            freeze_language_model=False,
            freeze_patterns=(
                '.prefix.model.language_model.layers.23.self_attn.q_proj.',
                '.prefix.model.language_model.layers.23.self_attn.q_norm.',
                '.prefix.model.language_model.layers.23.self_attn.o_proj.',
                '.prefix.model.language_model.layers.23.mlp.',
                '.prefix.model.language_model.layers.23.post_attention_layernorm.',
                '.prefix.model.language_model.norm.',
            ),
        ),
        data=DataConfig(
            datasets=[
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='robotwin_fastwam',
                    dataset_path=data_root,
                    stats_key='robotwin_fastwam_aac262c35d',
                ),
            ],
            num_workers=int(os.environ.get('ZSIGHT_NUM_WORKERS', '12')),
            shard_size=512,
        ),
        train=TrainConfig(
            weight_decay=0.01,
            peak_lr=0.0001,
            decay_lr=1e-05,
            decay_steps=100000,
            lr_scales={
                '.prefix.model.language_model.': 0.5,
                '.prefix.model.visual.': 0.1,
            },
            fused_adamw=True,
            save_interval=10000,
            checkpoint_base_dir=os.environ.get('ZSIGHT_CHECKPOINT_DIR', 'checkpoints'),
            val_num_batches=20,
            save_total_limit=2,
            keep_period=10000,
        ),
    )
