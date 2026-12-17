# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Bone-Studio Video Tiled Refine package.

Modules that touch ComfyUI internals import them lazily so the pure-math modules (grid, weights,
composite, frame_grid, sigmas) can be unit-tested with plain torch, without a ComfyUI checkout.
"""
__version__ = "0.25.1"
