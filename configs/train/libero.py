"""Post-training on LIBERO (Spatial, Object, Goal, Long jointly), from the 7-D adapted Stage-2 checkpoint.

Reference run: 8 GPUs x batch 16 (global batch 128), 80k steps.
"""
from __future__ import annotations

import os

from z_sight.config.config import DataConfig, DatasetEntry, TrainConfig, WandbConfig
from z_sight.models.vla.config import ZSightLaunchConfig, ZSightModelConfig


def get_config() -> ZSightLaunchConfig:
    data_root = os.environ.get('ZSIGHT_LIBERO_DATA', 'data/LIBERO-fastwam/lerobot_v30').rstrip('/')
    return ZSightLaunchConfig(
        name='z_sight',
        exp_name='zsight_libero',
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
            action_dim=7,
            state_dim=48,
            max_action_tokens=128,
            image_aspect='native_height',
            use_vision_expert=True,
            vision_expert_width=1024,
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
                    embodiment='libero_spatial_fastwam',
                    dataset_path=f'{data_root}/libero_spatial_no_noops_lerobot',
                    stats_key='libero_spatial_fastwam_ee018b997c',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='libero_object_fastwam',
                    dataset_path=f'{data_root}/libero_object_no_noops_lerobot',
                    stats_key='libero_object_fastwam_ee018b997c',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='libero_goal_fastwam',
                    dataset_path=f'{data_root}/libero_goal_no_noops_lerobot',
                    stats_key='libero_goal_fastwam_ee018b997c',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='libero_10_fastwam',
                    dataset_path=f'{data_root}/libero_10_no_noops_lerobot',
                    stats_key='libero_10_fastwam_ee018b997c',
                ),
            ],
            shard_size=512,
        ),
        train=TrainConfig(
            batch_size=16,
            num_train_steps=80000,
            weight_decay=0.01,
            warmup_steps=2000,
            peak_lr=5e-05,
            decay_lr=5e-06,
            decay_steps=100000,
            lr_scales={
                '.prefix.model.language_model.': 1.0,
                '.prefix.model.visual.': 0.1,
            },
            gradient_checkpointing=False,
            fused_adamw=True,
            save_interval=5000,
            checkpoint_base_dir=os.environ.get('ZSIGHT_CHECKPOINT_DIR', 'checkpoints'),
            val_num_batches=20,
            save_total_limit=6,
            keep_period=10000,
        ),
    )
