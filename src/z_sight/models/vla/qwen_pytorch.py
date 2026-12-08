"""Back-compat shim — the Qwen2.5-VL MoT backbone moved to ``backbones/qwen2_5_vl.py``.

z_sight now supports multiple Qwen families through the adapter registry in
``backbones/base.py`` (dispatch on the HF ``config.model_type``); import from there.
"""

from z_sight.models.vla.backbones.qwen2_5_vl import (  # noqa: F401
    QwenWithExpertModel,
    _keep_adarms_float32,
    _swap_expert_norms,
)
