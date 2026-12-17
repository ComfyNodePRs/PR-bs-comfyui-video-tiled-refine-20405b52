# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Blending primitives: feathered in-place paste (pixel and latent canvases), accumulate-then-normalise
fusion, and temporal crossfade of overlapping chunks.

Pixel canvases are ComfyUI IMAGE tensors [T, H, W, C]; latent canvases are [B, C, T, H, W].
"""
from __future__ import annotations

import torch

from .weights import crossfade_weights


def paste_feathered_pixels(canvas: torch.Tensor, tile: torch.Tensor, x0: int, y0: int, mask: torch.Tensor) -> None:
    """canvas[:, y0:y1, x0:x1] = canvas*(1-m) + tile*m, in place. mask is [h, w]."""
    h, w = mask.shape
    m = mask.to(dtype=canvas.dtype, device=canvas.device)[None, :, :, None]
    region = canvas[:, y0:y0 + h, x0:x0 + w, :]
    region.mul_(1.0 - m).add_(tile.to(dtype=canvas.dtype, device=canvas.device) * m)


def paste_feathered_latent(canvas: torch.Tensor, tile: torch.Tensor, x0: int, y0: int, mask: torch.Tensor) -> None:
    """Latent version: canvas [B,C,T,H,W], tile [B,C,T,h,w], mask [h,w]."""
    h, w = mask.shape
    m = mask.to(dtype=canvas.dtype, device=canvas.device)[None, None, None, :, :]
    region = canvas[:, :, :, y0:y0 + h, x0:x0 + w]
    region.mul_(1.0 - m).add_(tile.to(dtype=canvas.dtype, device=canvas.device) * m)


def accumulate(acc: torch.Tensor, wsum: torch.Tensor, tile: torch.Tensor, weight: torch.Tensor, slices: tuple) -> None:
    """acc[slices] += tile * weight; wsum[slices] += weight (weight broadcastable to tile)."""
    acc[slices] += tile.to(acc.dtype) * weight.to(acc.dtype)
    wsum[slices] += weight.to(wsum.dtype)


def normalise(acc: torch.Tensor, wsum: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return acc / wsum.clamp(min=eps)


def paste_temporal_pixels(canvas: torch.Tensor, chunk: torch.Tensor, t0: int, overlap_prev: int) -> None:
    """Write `chunk` [n, H, W, C] into canvas [T, H, W, C] at frame t0, crossfading the first
    `overlap_prev` frames with what is already there (linear ramp, F.6 of the spec)."""
    n = chunk.shape[0]
    ov = int(max(0, min(overlap_prev, n)))
    chunk = chunk.to(dtype=canvas.dtype, device=canvas.device)
    if ov > 0:
        w = crossfade_weights(ov, dtype=canvas.dtype).to(canvas.device)[:, None, None, None]
        region = canvas[t0:t0 + ov]
        region.mul_(1.0 - w).add_(chunk[:ov] * w)
    if n > ov:
        canvas[t0 + ov:t0 + n] = chunk[ov:]


def paste_temporal_latent(canvas: torch.Tensor, chunk: torch.Tensor, t0: int, overlap_prev: int) -> None:
    """Latent version along dim 2: canvas [B,C,T,H,W], chunk [B,C,n,H,W]."""
    n = chunk.shape[2]
    ov = int(max(0, min(overlap_prev, n)))
    chunk = chunk.to(dtype=canvas.dtype, device=canvas.device)
    if ov > 0:
        w = crossfade_weights(ov, dtype=canvas.dtype).to(canvas.device)[None, None, :, None, None]
        region = canvas[:, :, t0:t0 + ov]
        region.mul_(1.0 - w).add_(chunk[:, :, :ov] * w)
    if n > ov:
        canvas[:, :, t0 + ov:t0 + n] = chunk[:, :, ov:]
