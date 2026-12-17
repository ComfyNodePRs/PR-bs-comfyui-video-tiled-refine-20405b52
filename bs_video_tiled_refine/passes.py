# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""One pixel refine pass of a Video Refine Phase.

A phase reaches its target size as a chain of `RefinePass` objects: each one is a full Tier 1 run (pixel
upscale, spatial tiles, optional temporal chunks, per-tile colour fix) at its own size and strength.
"""
from __future__ import annotations

from dataclasses import dataclass

from .adapters import COND_MODES
from .colorfix import COLOR_FIX_MODES
from .seam_fix import SEAM_FIX_MODES
from .tier1_refine import UPSCALE_METHODS

PASS_MODES = ["pixel"]


@dataclass
class RefinePass:
    mode: str = "pixel"                  # Tier 1 pixel pass
    upscale_by: float = 1.4              # relative to the CURRENT size; ignored when width and height are set
    width: int = 0                       # exact target size in pixels (snapped to the model alignment)
    height: int = 0
    tile_width: int = 768
    tile_height: int = 768
    tile_overlap: int = 96
    start_sigma: float = 0.5
    refine_steps: int = 6
    cfg: float = 0.0                     # 0 = inherit the phase cfg
    upscale_method: str = "lanczos"
    mask_blur: int = 0                   # feather ramp px, 0 = whole overlap
    tile_padding: int = 32
    seam_fix_mode: str = "none"
    seam_fix_start_sigma: float = 0.35
    temporal_frames: int = 0             # 0 = whole clip
    temporal_overlap: int = 22
    cond_mode: str = "rescale"
    label: str = ""
    denoise: float = 0.0                 # > 0: KSampler-style denoise fraction instead of start_sigma (converted on the model curve)
    color_fix: str = "wavelet"           # per-tile colour / exposure fix (wavelet | mean_std | none)
    color_fix_radius: int = 32

    def validate(self) -> "RefinePass":
        if self.mode not in PASS_MODES:
            raise ValueError(f"pass mode must be one of {PASS_MODES}")
        if self.upscale_method not in UPSCALE_METHODS or self.seam_fix_mode not in SEAM_FIX_MODES:
            raise ValueError("bad upscale_method / seam_fix_mode")
        if self.cond_mode not in COND_MODES:
            raise ValueError(f"cond_mode must be one of {COND_MODES}")
        if self.color_fix not in COLOR_FIX_MODES:
            raise ValueError(f"color_fix must be one of {COLOR_FIX_MODES}")
        if not (0.0 < self.start_sigma < 1.0):
            raise ValueError("start_sigma must be strictly between 0 and 1")
        if self.refine_steps < 1:
            raise ValueError("refine_steps must be >= 1")
        if (self.width > 0) != (self.height > 0):
            raise ValueError("set both width and height, or neither")
        if self.width <= 0 and self.upscale_by <= 0:
            raise ValueError("upscale_by must be > 0")
        return self

    def describe(self, index: int) -> str:
        size = f"{self.width}x{self.height}" if self.width > 0 else f"x{self.upscale_by:g}"
        strength = f"denoise {self.denoise:g}" if self.denoise > 0 else f"start_sigma {self.start_sigma:g}"
        return (f"pass {index + 1} [{self.label or self.mode}] {self.mode} -> {size}, tiles {self.tile_width}x{self.tile_height} "
                f"overlap {self.tile_overlap}, {strength}, {self.refine_steps} steps"
                + (f", cfg {self.cfg:g}" if self.cfg > 0 else "")
                + (f", temporal {self.temporal_frames}/{self.temporal_overlap}" if self.temporal_frames > 0 else ""))


def _p(**kw) -> RefinePass:
    return RefinePass(**kw).validate()

