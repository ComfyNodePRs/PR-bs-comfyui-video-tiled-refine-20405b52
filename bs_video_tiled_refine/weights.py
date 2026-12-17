# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Window weights for MultiDiffusion-style fusion (Tier 2) and temporal chunk merging.

`weights_flat`, `weights_pyramid` and `weights_overlap_linear` are exact ports of the functions in
ComfyUI core `comfy/context_windows.py` (FreeNoise pyramid; overlap-linear from Kijai's
WanVideoWrapper). `weights_gaussian` follows Mixture of Diffusers (arXiv:2302.02412). Multi-axis weights
are separable outer products, and the caller normalises by the accumulated weight sum, exactly like the
core "accumulate then divide by counts" fusion.
"""
from __future__ import annotations

import math

import torch

FUSE_METHODS = ["pyramid", "flat", "overlap-linear", "gaussian"]


def weights_flat(length: int, **_) -> list[float]:
    return [1.0] * length


def weights_pyramid(length: int, **_) -> list[float]:
    if length % 2 == 0:
        max_weight = length // 2
        return list(range(1, max_weight + 1, 1)) + list(range(max_weight, 0, -1))
    max_weight = (length + 1) // 2
    return list(range(1, max_weight, 1)) + [max_weight] + list(range(max_weight - 1, 0, -1))


def weights_overlap_linear(length: int, overlap: int = 0, has_prev: bool = True, has_next: bool = True, **_) -> list[float]:
    w = torch.ones(length)
    overlap = int(max(0, min(overlap, length)))
    if overlap > 0:
        if has_prev:
            w[:overlap] = torch.linspace(1e-37, 1, overlap)
        if has_next:
            w[length - overlap:] = torch.linspace(1, 1e-37, overlap)
    return w.tolist()


def weights_gaussian(length: int, sigma_ratio: float = 0.3, **_) -> list[float]:
    if length == 1:
        return [1.0]
    c = (length - 1) / 2.0
    s = max(1e-6, sigma_ratio * length)
    return [math.exp(-((i - c) ** 2) / (2 * s * s)) for i in range(length)]


_METHODS = {
    "flat": weights_flat,
    "pyramid": weights_pyramid,
    "overlap-linear": weights_overlap_linear,
    "gaussian": weights_gaussian,
}


def window_weights_1d(length: int, method: str, overlap: int = 0, has_prev: bool = True, has_next: bool = True) -> torch.Tensor:
    if method not in _METHODS:
        raise ValueError(f"unknown fuse method {method}; choose from {FUSE_METHODS}")
    w = _METHODS[method](length, overlap=overlap, has_prev=has_prev, has_next=has_next)
    return torch.tensor(w, dtype=torch.float32)


def window_weights(shape: tuple[int, ...], method: str, overlaps: tuple[int, ...] | None = None,
                   has_prev: tuple[bool, ...] | None = None, has_next: tuple[bool, ...] | None = None,
                   device=None, dtype=torch.float32) -> torch.Tensor:
    """Separable weight volume for a window of `shape` (e.g. (t, h, w)). Returns shape [1, 1, *shape]."""
    n = len(shape)
    overlaps = overlaps or (0,) * n
    has_prev = has_prev or (True,) * n
    has_next = has_next or (True,) * n
    out = None
    for i, length in enumerate(shape):
        w1 = window_weights_1d(int(length), method, overlaps[i], has_prev[i], has_next[i])
        view = [1] * n
        view[i] = int(length)
        w1 = w1.view(*view)
        out = w1 if out is None else out * w1
    out = out.to(dtype=dtype)
    if device is not None:
        out = out.to(device)
    return out.view(1, 1, *shape)


def crossfade_weights(overlap: int, dtype=torch.float32) -> torch.Tensor:
    """Weights for the NEW chunk over `overlap` shared frames, strictly inside (0, 1): the first shared
    frame stays mostly the old chunk, the last is mostly the new one."""
    if overlap <= 0:
        return torch.zeros(0, dtype=dtype)
    return (torch.arange(overlap, dtype=dtype) + 1.0) / (overlap + 1.0)
