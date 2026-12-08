# Vendored from gr00t.deployment.modes (Isaac-GR00T)
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal


VideoBackend = Literal["decord", "torchvision_av", "torchcodec"]

VIDEO_BACKEND_CANONICAL = (
    "torchcodec",
    "decord",
    "torchvision_av",
    "ffmpeg",
    "opencv",
    "pyav",
)
