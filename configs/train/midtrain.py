"""Stage 2, mid-training: joint foresight + action learning on robot and human data (AgiBot World, Humanoid
Everyday, EgoDex, EgoVerse), warm-started from the Stage-1 checkpoint.

Reference run: 32 GPUs x batch 32 (global batch 1024), 300k steps. Data is streamed from the Hugging Face Hub.
"""
from __future__ import annotations

import os

from z_sight.config.config import DataConfig, DatasetEntry, TrainConfig, WandbConfig
from z_sight.models.vla.config import ZSightLaunchConfig, ZSightModelConfig


def get_config() -> ZSightLaunchConfig:
    return ZSightLaunchConfig(
        name='z_sight',
        exp_name='zsight_midtrain',
        init_from=os.environ.get('ZSIGHT_INIT_FROM', 'pretrained/pretrain'),
        wandb=WandbConfig(
            enabled=True,
            project='z-sight',
        ),
        model=ZSightModelConfig(
            qwen_model_id='Qwen/Qwen3.5-2B',
            model_type='flow_fast',
            fast_tokenizer_path='unified48d_union-30x48-v2048-s10',
            state_input='continuous',
            action_dim=48,
            action_horizon=30,
            max_token_len=96,
            max_action_tokens=224,
            image_aspect='native_height',
            use_vision_expert=True,
            vision_expert_width=1024,
            vision_expert_stride=10,
            vision_expert_frame_cond=True,
            vision_expert_target_norm='token',
            img_history_size=3,
            img_history_dup_prob=0.45,
            vision_tower_ema_decay=0.99,
            view_attn_drop=0.0,
            view_noise_coupling='coupled',
            use_mem_video_encoder=True,
            mem_video_target_frame_index=-1,
            pytorch_compile_mode='max-autotune',
            freeze_vision_tower=False,
            freeze_language_model=False,
        ),
        data=DataConfig(
            datasets=[
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='agibot_beta_gripper',
                    weight=282.5,
                    dataset_path='hf://datasets/jay-ye99/AgiBotWorld-Beta-gripper-LeRobot-V3.0',
                    stats_key='agibot_beta_gripper',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='agibot_beta_dexhand',
                    weight=11.44,
                    dataset_path='hf://datasets/jay-ye99/AgiBotWorld-Beta-dexhand-LeRobot-V3.0',
                    stats_key='agibot_beta_dexhand',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='humanoid_everyday_g1',
                    weight=17.8,
                    dataset_path='hf://datasets/Jay-Ye/HumanoidEveryday-G1-LeRobot-V3.0',
                    stats_key='humanoid_everyday_g1',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='humanoid_everyday_h1',
                    weight=16.6,
                    dataset_path='hf://datasets/Jay-Ye/HumanoidEveryday-H1-LeRobot-V3.0',
                    stats_key='humanoid_everyday_h1',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='egodex',
                    weight=12.563744448240518,
                    dataset_path='hf://datasets/Jay-Ye/EgoDex-LeRobot-V3.0',
                    stats_key='egodex',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='egoverse_mecka',
                    weight=50.04745165698668,
                    dataset_path='hf://datasets/Jay-Ye/EgoVerse-Mecka-LeRobot-V3.0',
                    stats_key='egoverse_mecka',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='egoverse_scale',
                    weight=13.119017082336864,
                    dataset_path='hf://datasets/Jay-Ye/EgoVerse-Scale-LeRobot-V3.0',
                    stats_key='egoverse_scale',
                ),
                DatasetEntry(
                    backend='lerobot_v3',
                    embodiment='egoverse_aria',
                    weight=6.3547868124359415,
                    dataset_path='hf://datasets/Jay-Ye/EgoVerse-Aria-LeRobot-V3.0',
                    stats_key='egoverse_aria',
                ),
            ],
            val_fraction=0.05,
            num_workers=int(os.environ.get('ZSIGHT_NUM_WORKERS', '8')),
            val_num_workers=0,
            shard_sampling_rate=0.3,
            require_valid_actions=True,
        ),
        train=TrainConfig(
            num_train_steps=300000,
            warmup_steps=2000,
            peak_lr=5e-05,
            lr_schedule='constant',
            lr_scales={
                '.prefix.model.visual.': 0.1,
            },
            save_interval=10000,
            checkpoint_base_dir=os.environ.get('ZSIGHT_CHECKPOINT_DIR', 'checkpoints'),
            resume=True,
            validation_interval=6000,
            val_num_batches=200,
            save_total_limit=2,
            keep_period=30000,
        ),
    )
