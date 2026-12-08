# not used for sharded dataset

from __future__ import annotations

from pathlib import Path

import numpy as np

from z_sight.data.lerobot.backend.base import WindowBackend
from z_sight.data.lerobot.sharded_dataset import to_uint8_hwc  # noqa: F401 — re-export


class OfficialLeRobotBackend(WindowBackend):
    """Stage-1 backend over the official ``lerobot.LeRobotDataset`` (v3)."""

    def __init__(
        self,
        dataset_path: Path | str,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        video_backend: str = "torchcodec",
    ):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        root = Path(dataset_path)
        kwargs = dict(
            # well-formed {owner}/{name} repo_id: local-only display name, but
            # some lerobot versions validate the two-component format
            repo_id=f"local/{root.name}",
            root=str(root),
            delta_timestamps=delta_timestamps or None,
            tolerance_s=tolerance_s,
            video_backend=video_backend,
        )
        try:
            self._ds = LeRobotDataset(**kwargs, return_uint8=True)
        except TypeError as e:  # 0.4.x without return_uint8 — to_uint8_hwc handles floats
            if "return_uint8" not in str(e):
                raise
            self._ds = LeRobotDataset(**kwargs)

        self.fps = float(self._ds.meta.fps)
        # meta.episodes is a datasets.Dataset (HF arrow dataset) in lerobot 0.4.4
        # Columns: episode_index, length, dataset_from_index, dataset_to_index, ...
        eps = self._ds.meta.episodes
        self._ep_len = [int(x) for x in eps["length"]]
        try:
            self._ep_start = [int(x) for x in eps["dataset_from_index"]]
        except (KeyError, TypeError):
            self._ep_start = np.concatenate([[0], np.cumsum(self._ep_len)[:-1]]).astype(int).tolist()
        self.num_episodes = len(self._ep_len)

    def episode_length(self, episode_index: int) -> int:
        return self._ep_len[episode_index]

    def get_window(self, episode_index: int, step_index: int) -> dict:
        if not 0 <= step_index < self._ep_len[episode_index]:
            raise IndexError(
                f"step {step_index} out of range for episode {episode_index} "
                f"(length {self._ep_len[episode_index]})"
            )
        return self._ds[self._ep_start[episode_index] + step_index]
