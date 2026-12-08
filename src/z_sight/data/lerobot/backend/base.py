# not used for sharded dataset
"""WindowBackend protocol

A backend resolves (episode_index, step_index) to one time-windowed sample:
``{feature_key: tensor stacked over the window, f"{feature_key}_is_pad": BoolTensor,
"task": str}``. Stage 1 wraps the official LeRobotDataset; a future native
shard-cached reader implements the same protocol.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class WindowBackend(Protocol):
    fps: float
    num_episodes: int

    def episode_length(self, episode_index: int) -> int: ...

    def get_window(self, episode_index: int, step_index: int) -> dict[str, Any]: ...
