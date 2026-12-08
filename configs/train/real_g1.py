"""Post-training on the ten real-world Unitree G1 tasks, from the G1-adapted Stage-2 checkpoint.

Reference run: 8 GPUs x batch 16 (global batch 128), 20k steps.
"""
from __future__ import annotations

import os

from z_sight.config.config import DataConfig, DatasetEntry, TrainConfig, WandbConfig
from z_sight.models.vla.config import ZSightLaunchConfig, ZSightModelConfig


def get_config() -> ZSightLaunchConfig:
    data_root = os.environ.get('ZSIGHT_G1_DATA', 'data/Z-Sight-data').rstrip('/')
    return ZSightLaunchConfig(
        name='z_sight',
        exp_name='zsight_real_g1',
        init_from=os.environ.get('ZSIGHT_INIT_FROM', 'pretrained/midtrain-adapted'),
        wandb=WandbConfig(
            enabled=True,
            project='z-sight',
        ),
        model=ZSightModelConfig(
            qwen_model_id='Qwen/Qwen3.5-2B',
            load_pretrained=False,
            reserve_fast_tokens=True,
            state_input='continuous',
            state_dropout_prob=0.1,
            action_dim=78,
            state_dim=48,
            action_horizon=30,
            max_token_len=32,
            max_action_tokens=1024,
            image_aspect='native_height',
            image_aug_crop_scale=0.9,
            image_aug_rotation_deg=5.0,
            image_aug_color_jitter=True,
            use_vision_expert=True,
            vision_expert_width=1024,
            vision_expert_stride=10,
            vision_expert_frame_cond=True,
            vision_expert_target_norm='token',
            img_history_size=3,
            img_history_dup_prob=0.45,
            vision_tower_ema_decay=0.999,
            view_attn_drop=0.0,
            view_noise_coupling='coupled',
            knowledge_insulation=False,
            view_knowledge_insulation=True,
            use_mem_video_encoder=True,
            mem_video_target_frame_index=-1,
            pytorch_compile_mode='default',
            freeze_vision_tower=False,
            freeze_language_model=False,
            freeze_patterns=(
                'view_role_emb.',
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
                    embodiment='real_g1',
                    weight=189.34360300786506,
                    dataset_path=f'{data_root}/bottle',
                    stats_key='g1_self_collected_bottle_20260909',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=97.82126558167197,
                    dataset_path=f'{data_root}/dog',
                    stats_key='g1_self_collected_dog_20260909',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=120.3951826278776,
                    dataset_path=f'{data_root}/plate',
                    stats_key='g1_self_collected_plate_20260909',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=117.56700217322886,
                    dataset_path=f'{data_root}/pour',
                    stats_key='g1_self_collected_pour_20260909',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=116.47317287684749,
                    dataset_path=f'{data_root}/puffs',
                    stats_key='g1_self_collected_puffs_20260912',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=132.01893803541975,
                    dataset_path=f'{data_root}/walking',
                    stats_key='g1_self_collected_walking_20260912',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=157.49920634720672,
                    dataset_path=f'{data_root}/chair',
                    stats_key='g1_self_collected_chair_20261013',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=182.73204426153615,
                    dataset_path=f'{data_root}/book',
                    stats_key='g1_self_collected_book_20261013',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=181.52410308275867,
                    dataset_path=f'{data_root}/trash',
                    stats_key='g1_self_collected_trash_20261013',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='real_g1',
                    weight=218.44907873461037,
                    dataset_path=f'{data_root}/fruit',
                    stats_key='g1_self_collected_fruit_20261013',
                ),
            ],
            val_fraction=0.1,
            num_workers=int(os.environ.get('ZSIGHT_NUM_WORKERS', '8')),
            val_num_workers=0,
            shard_size=512,
            shard_sampling_rate=0.3,
        ),
        train=TrainConfig(
            batch_size=16,
            num_train_steps=20000,
            weight_decay=0.01,
            warmup_steps=500,
            peak_lr=0.0001,
            decay_lr=1e-05,
            decay_steps=20000,
            lr_scales={
                '.prefix.model.language_model.': 0.5,
                '.prefix.model.visual.': 0.1,
            },
            fused_adamw=True,
            save_interval=2500,
            checkpoint_base_dir=os.environ.get('ZSIGHT_CHECKPOINT_DIR', 'checkpoints'),
            resume=True,
            validation_interval=2500,
            val_num_batches=20,
            validate_at_start=True,
            save_total_limit=2,
            keep_period=None,
        ),
    )
