"""Batch collation and device helpers."""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


class NestedCollator:
    """Recursively batch a list of per-step dicts into a single batched dict.

    - ``dict`` -> recurse into each key.
    - leaf -> ``torch.stack([torch.as_tensor(np.asarray(x)) for x in items])``.

    Handles nested ``image`` / ``image_mask`` / ``image_role`` / future dicts as
    well as flat ``state`` / ``actions`` / ``tokenized_prompt`` leaves.
    """

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return self._collate(items)

    def _collate(self, items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, dict):
            # Every sample in a batch must expose the same keys. Cameras are
            # present-only, so a batch mixing embodiments with different camera sets
            # is not yet supported; fail loud instead of corrupting.
            keys = set(first)
            for idx, item in enumerate(items):
                if set(item) != keys:
                    raise ValueError(
                        "NestedCollator: inconsistent dict keys across a batch "
                        f"(sample 0: {sorted(keys)}, sample {idx}: {sorted(item)}). "
                        "Heterogeneous-camera batches are not supported yet — keep each "
                        "batch single-embodiment (lerobot_v3 already does)."
                    )
            return {key: self._collate([item[key] for item in items]) for key in first}
        return torch.stack([torch.as_tensor(np.asarray(x)) for x in items])


def _obs_to_device(obs, device: torch.device):
    """Move every tensor/dict-of-tensors in ``obs`` to ``device``."""
    def _mv(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _mv(v) for k, v in x.items()}
        if hasattr(x, "to"):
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
