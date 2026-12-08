"""``SourceAdapter``: the single seam for dataset-specific raw -> VLAStepData conversion.

An adapter is attached to an embodiment via ``EmbodimentTopology.adapter`` (defined in
``embodiments/builtin.py``). The lerobot_v3 loader uses the
topology's adapter, or ``DefaultSliceAdapter`` (plain modality-spec slicing) when it is ``None``.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
from z_sight.data.gr00t.types import ModalityConfig, VLAStepData
from z_sight.data.lerobot.modality import ModalitySchema


@runtime_checkable
class SourceAdapter(Protocol):
    """Turns one dataset's windowed v3 columns into canonical ``VLAStepData``.

    WHICH columns get windowed comes from the modality spec (``ModalitySchema.feat_window``). 
    The adapter only (1) turns the windowed raw columns into a ``VLAStepData`` and 
    (2) reports the stats for the representation it produces.
    """

    def build(
        self,
        item: dict,
        modality_configs: dict[str, ModalityConfig],
        schema: ModalitySchema,
        embodiment_tag: EmbodimentTag,
        episode_index: int,
        step_index: int,
    ) -> VLAStepData:
        """Windowed column dict (one step) -> canonical ``VLAStepData``."""
        ...

    def statistics(self, dataset_path, schema: ModalitySchema) -> dict:
        """Per-embodiment ``{"state"|"action": {subkey: {stat: [...]}}}`` for normalization."""
        ...
