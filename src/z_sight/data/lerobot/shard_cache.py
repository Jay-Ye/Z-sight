"""In-RAM shard cache serving the WindowBackend get_window contract.

ShardCache.build() bulk-loads one shard's episodes: tabular columns via
per-episode parquet reads, and (when video keys are configured) ALL frames of
each episode decoded once per camera (one decoder per mp4 file, episodes
grouped by file and decoded in from_timestamp order). get_window() then
reproduces the official reader's semantics — windows clamped to episode
bounds, {feature}_is_pad flags, "task" string — from memory, so
sharded_dataset.assemble_vla_step works on top of either backend unchanged.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from z_sight.data.gr00t.types import ModalityConfig
from z_sight.data.lerobot.hf_source import open_media
from z_sight.data.lerobot.meta import V3DatasetMeta
from z_sight.data.lerobot.modality import ModalitySchema


def _stack_column(series) -> np.ndarray:
    """Stack a parquet feature column into ``(T, ...)`` float32."""
    def _coerce(x):
        a = np.asarray(x)
        if a.dtype == object:
            a = np.array(x.tolist() if hasattr(x, "tolist") else x, dtype=np.float32)
        return a.astype(np.float32, copy=False)

    out = np.stack([_coerce(x) for x in series])
    # PyArrow exposes a feature with shape [1] either as a one-element list
    # column or as a scalar float column. Normalize both representations to the
    # loader's (T, D) tabular contract; otherwise a scalar (T,) window is
    # mistaken for one row in assemble_vla_step and its temporal axis collapses.
    if out.ndim == 1:
        out = out[:, None]
    return out


class ShardCache:
    def __init__(
        self,
        fps: float,
        delta_frames: dict[str, list[int]],
        episode_lengths: dict[int, int],
        tabular: dict[int, dict[str, np.ndarray]],
        tasks: dict[int, list[str]],
        video: dict[int, dict[str, np.ndarray]],
    ):
        self.fps = fps
        self._deltas = delta_frames
        self._ep_len = episode_lengths
        self._tabular = tabular
        self._tasks = tasks
        self._video = video  # ep -> {video_feature: (len,H,W,C) uint8}

    @classmethod
    def build(
        cls,
        meta: V3DatasetMeta,
        schema: ModalitySchema,
        modality_configs: dict[str, ModalityConfig],
        episodes: list[int],
        video_backend: str = "torchcodec",
        window_stride: int = 1,
    ) -> "ShardCache":
        tabular_window, video_window = schema.feat_window(modality_configs)
        deltas = {**tabular_window, **video_window}
        if window_stride != 1:
            # modality delta_indices are MODEL steps; scale every window (video/
            # state/action alike) to raw frames so the dataset loads at target_fps.
            deltas = {k: [window_stride * d for d in v] for k, v in deltas.items()}
        tab_feats = sorted(tabular_window)
        video_feats = sorted(video_window)

        task_col = "task_index"
        lang_cfg = modality_configs.get("language")
        if lang_cfg and lang_cfg.modality_keys:
            resolved = schema.annotation_original_key(lang_cfg.modality_keys[0])
            if resolved:
                task_col = resolved

        tabular: dict[int, dict[str, np.ndarray]] = {}
        tasks: dict[int, list[str]] = {}
        # grouped read: each distinct parquet parsed once (hot path — runs in
        # the prefetch thread for every shard, every epoch)
        tables = meta.read_episode_tables(list(episodes), columns=tab_feats + [task_col]) # FIXME: also load extra attributes we added, e.g., subtasks, scene description, skill, etc.
        for ep, df in tables.items():
            tabular[ep] = {f: _stack_column(df[f]) for f in tab_feats}
            tasks[ep] = meta.task_strings(df[task_col].to_numpy())

        frames: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
        if video_feats:
            assert video_backend == "torchcodec", "shard cache supports torchcodec only"
            from torchcodec.decoders import VideoDecoder

            for feat in video_feats:
                by_file: dict[str, list[int]] = defaultdict(list)
                for ep in episodes:
                    by_file[str(meta.video_file(feat, ep))].append(ep) # which file to load this ep from
                for path, eps_in_file in by_file.items():
                    eps_in_file.sort(key=lambda e: meta.video_from_timestamp(feat, e))
                    source, closeable = open_media(path)
                    try:
                        decoder = VideoDecoder(source, seek_mode="approximate")
                        # Mirror lerobot's decode_video_frames_torchcodec exactly:
                        # frame index = round(ts * file average_fps), fetched via
                        # get_frames_at. get_frames_played_at(seconds=...) can pick
                        # the previous frame when encoded pts drift past the exact
                        # k/fps grid (observed at large offsets in concatenated
                        # files), breaking parity with the official reader.
                        avg_fps = float(decoder.metadata.average_fps)
                        for ep in eps_in_file:
                            ts = meta.video_from_timestamp(feat, ep) + np.arange(
                                meta.episode_lengths[ep]
                            ) / meta.fps
                            indices = [round(t * avg_fps) for t in ts.tolist()]
                            batch = decoder.get_frames_at(indices=indices)
                            data = batch.data  # (T,C,H,W)
                            if data.dtype != torch.uint8:
                                data = (data * 255.0).round().clamp(0, 255).to(torch.uint8)
                            frames[ep][feat] = data.permute(0, 2, 3, 1).contiguous().numpy()
                        del decoder
                    finally:
                        if closeable is not None:
                            closeable.close()

        return cls(
            fps=meta.fps,
            delta_frames=deltas,
            episode_lengths={ep: meta.episode_lengths[ep] for ep in episodes},
            tabular=tabular,
            tasks=tasks,
            video=dict(frames),
        )

    @property
    def episodes(self) -> list[int]:
        return sorted(self._ep_len)

    def episode_length(self, episode_index: int) -> int:
        return self._ep_len[episode_index]

    def get_window(self, episode_index: int, step_index: int) -> dict[str, Any]:
        n = self._ep_len[episode_index]  # KeyError for uncached episodes
        if not 0 <= step_index < n:
            raise IndexError(f"step {step_index} out of range for episode {episode_index}")
        item: dict[str, Any] = {}
        for feat, deltas in self._deltas.items():
            idx = np.asarray([step_index + d for d in deltas])
            clamped = np.clip(idx, 0, n - 1)
            is_pad = (idx < 0) | (idx >= n)
            if feat in self._video.get(episode_index, {}):
                hwc = self._video[episode_index][feat][clamped]
                item[feat] = torch.from_numpy(hwc).permute(0, 3, 1, 2)  # uint8 (T,C,H,W)
            else:
                arr = self._tabular[episode_index][feat][clamped]  # (T, dim)
                item[feat] = torch.from_numpy(arr)
            item[f"{feat}_is_pad"] = torch.from_numpy(is_pad)
        item["task"] = self._tasks[episode_index][step_index]
        return item
