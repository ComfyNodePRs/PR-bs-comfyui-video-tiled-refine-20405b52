# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Bone-Studio Video Tiled Refine: tiled generative hires-fix for video diffusion models.

Second-pass refinement ("hires-fix") of a video clip at a resolution that would not fit in VRAM as a
single pass. The clip is split into overlapping spatial tiles (and optionally temporal chunks); every
tile is a complete clip that the video model itself re-samples at low denoise, so temporal coherence is
preserved inside each tile, and the tiles are blended back with feathered masks. Supports MiniMax H3
(joint audio-video latent, CONST flow with high sigma shift) and LTX-Video 0.9.x / 2.x.

Installation: ComfyUI-Manager / Comfy Registry, or clone this folder into ComfyUI/custom_nodes/ and restart
ComfyUI. No extra pip packages.
"""
from .bs_video_tiled_refine.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# The quick help of every node: the "?" on its title bar and the pages in web/docs.
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
