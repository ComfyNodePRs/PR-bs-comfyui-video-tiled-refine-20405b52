# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Per-tile colour / exposure fix (the cure for tile-to-tile luminance jumps and "burned" refinements).

Every tile is a separate diffusion run: re-noised and re-denoised on its own, so the model is free to move
the exposure, the white balance or the contrast of that tile a little. Two neighbours that drift in
different directions meet at the seam with a visible luminance step that no feather width can hide, and a
model that likes bright, saturated output "burns" the footage. The fix keeps the LOW frequencies (colour,
exposure, large-scale shading) of the source crop and only takes the HIGH frequencies (the re-synthesised
detail) from the refined tile:

    wavelet:   out' = out - lowpass(out) + lowpass(src)       (StableSR / SUPIR style "wavelet colour fix")
    mean_std:  per-channel mean / std of `out` matched to `src` over the whole crop and all frames
    none:      the refined tile as decoded

`radius` is the low-pass radius in pixels (at 2K, 32 px keeps everything below roughly 1/80 of the width
from the source). The blur runs on a downscaled copy, so a 1056x1056 x 93-frame tile costs well under a
second on the CPU.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

COLOR_FIX_MODES = ["wavelet", "mean_std", "none"]


def _gaussian_kernel(sigma: float, dtype=torch.float32) -> torch.Tensor:
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def low_pass(x: torch.Tensor, radius: int, batch: int = 8) -> torch.Tensor:
    """Gaussian low-pass of frames [T,H,W,C] with a radius in pixels, computed on a downscaled copy.
    Returns [T,H,W,C] float32 on the same device."""
    T, H, W, C = x.shape
    radius = max(1, int(radius))
    d = max(1, radius // 4)                       # downscale factor: the blur then needs a small kernel
    sigma = radius / d
    k = _gaussian_kernel(sigma, torch.float32).to(x.device)
    kx = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    pad = k.numel() // 2
    out = torch.empty((T, H, W, C), dtype=torch.float32, device=x.device)
    for t0 in range(0, T, batch):
        f = x[t0:t0 + batch].to(torch.float32).movedim(-1, 1)          # [b,C,H,W]
        if d > 1:
            h2, w2 = max(1, H // d), max(1, W // d)
            f = F.interpolate(f, size=(h2, w2), mode="area")
        f = F.pad(f, (pad, pad, pad, pad), mode="replicate")
        f = F.conv2d(f, kx, groups=C)
        f = F.conv2d(f, ky, groups=C)
        if d > 1:
            f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
        out[t0:t0 + batch] = f.movedim(1, -1)
    return out


def wavelet_color_fix(out: torch.Tensor, src: torch.Tensor, radius: int = 32) -> torch.Tensor:
    """Low frequencies of `src`, high frequencies of `out`. Both [T,H,W,C] with the same shape."""
    if out.shape != src.shape:
        raise ValueError(f"color fix needs matching shapes, got {tuple(out.shape)} vs {tuple(src.shape)}")
    fixed = out.to(torch.float32) - low_pass(out, radius) + low_pass(src, radius)
    return fixed.clamp_(0.0, 1.0)


def mean_std_color_fix(out: torch.Tensor, src: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-channel mean / std of `out` matched to `src` (over all frames and pixels)."""
    if out.shape != src.shape:
        raise ValueError(f"color fix needs matching shapes, got {tuple(out.shape)} vs {tuple(src.shape)}")
    o = out.to(torch.float32)
    s = src.to(torch.float32)
    dims = (0, 1, 2)
    mo, so = o.mean(dim=dims, keepdim=True), o.std(dim=dims, keepdim=True)
    ms, ss = s.mean(dim=dims, keepdim=True), s.std(dim=dims, keepdim=True)
    fixed = (o - mo) / (so + eps) * ss + ms
    return fixed.clamp_(0.0, 1.0)


def color_fix(out: torch.Tensor, src: torch.Tensor, mode: str = "wavelet", radius: int = 32) -> torch.Tensor:
    if mode == "none" or mode is None:
        return out
    if mode == "wavelet":
        return wavelet_color_fix(out, src, radius)
    if mode == "mean_std":
        return mean_std_color_fix(out, src)
    raise ValueError(f"color_fix must be one of {COLOR_FIX_MODES}, got {mode!r}")
