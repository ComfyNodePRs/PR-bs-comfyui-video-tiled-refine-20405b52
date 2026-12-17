# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Video model detection utility exposed as a node (see adapters.detect)."""
from __future__ import annotations

from .adapters import VideoModelInfo, detect
from .frame_grid import snap_frames


def describe_info(info: VideoModelInfo, frames: int | None = None) -> str:
    lines = [info.describe()]
    lines.append(f"pixel alignment for tiles: {info.align_px}px; valid frame counts: "
                 f"{info.defaults.frame_base} + k*{info.defaults.frame_step}" if info.family.value != "generic"
                 else f"pixel alignment for tiles: {info.align_px}px; valid frame counts: 1 + k*{info.temporal}")
    if frames:
        lines.append(f"{frames} frames -> next valid count {snap_frames(frames, info.family, 'up', info.temporal)}")
    if info.is_const:
        lines.append("CONST flow model: refine schedules must start below sigma 1.0 (use start_sigma ~0.45-0.55)")
    return "\n".join(lines)
