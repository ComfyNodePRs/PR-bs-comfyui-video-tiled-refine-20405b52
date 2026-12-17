# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Composable split / merge nodes: spatial tiles (pixel or latent) and temporal chunks (latent).

Split nodes stack the pieces along the batch dimension and return a plan object; merge nodes composite
the (processed) stack back with feathered masks (accumulate-then-normalise, all neighbouring edges
feathered) or a temporal crossfade. Joint audio-video latents are split on the video stream only; the
audio stream travels inside the plan and is re-joined on merge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

from .adapters import VideoModelInfo
from .composite import accumulate, normalise, paste_temporal_latent
from .families import Family
from .frame_grid import (TemporalChunk, chunk_starts_are_block_aligned, frames_for_latent_t, latent_index_for_frame,
                         latent_overlap_for_frames, latent_t_for_frames, plan_temporal_chunks)
from .grid import TileGrid, compute_grid, feather_edges, feather_mask, snap_up
from .nested import make_nested, split_latent


@dataclass
class TilePlan:
    grid: TileGrid            # in the units of the split tensor (pixels or latent cells)
    kind: str                 # "image" | "latent"
    frames: int               # T of every tile
    orig_w: int               # size before alignment padding
    orig_h: int
    mask_blur: int
    audio: Optional[torch.Tensor] = None
    extra: dict = field(default_factory=dict)

    def summary(self) -> str:
        return f"{self.kind} tiles: {self.grid.summary()}"


@dataclass
class TemporalPlan:
    chunks: list[TemporalChunk]   # in pixel frames
    family: Family
    temporal: int
    total_latent: int
    audio: Optional[torch.Tensor] = None
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- spatial (pixels)
def split_frames(frames: torch.Tensor, tile_w: int, tile_h: int, overlap: int, align: int, mask_blur: int) -> tuple[torch.Tensor, TilePlan]:
    T, H, W, C = frames.shape
    Wp, Hp = snap_up(W, align), snap_up(H, align)
    if (Wp, Hp) != (W, H):
        frames = F.pad(frames.movedim(-1, 1), (0, Wp - W, 0, Hp - H), mode="replicate").movedim(1, -1)
    grid = compute_grid(Wp, Hp, tile_w, tile_h, overlap, 0, align)
    tiles = [frames[:, t.y0:t.y1, t.x0:t.x1, :] for t in grid.tiles]
    return torch.cat(tiles, dim=0).contiguous(), TilePlan(grid, "image", T, W, H, mask_blur)


def merge_frames(stack: torch.Tensor, plan: TilePlan) -> torch.Tensor:
    grid, T = plan.grid, plan.frames
    n = len(grid.tiles)
    if stack.shape[0] != n * T:
        raise ValueError(f"tile stack has {stack.shape[0]} frames, expected {n} tiles x {T} frames")
    acc = torch.zeros((T, grid.height, grid.width, stack.shape[-1]), dtype=torch.float32)
    wsum = torch.zeros((1, grid.height, grid.width, 1), dtype=torch.float32)
    ramp = min(int(plan.mask_blur), grid.overlap)
    for i, t in enumerate(grid.tiles):
        tile = stack[i * T:(i + 1) * T].to(torch.float32)
        mask = feather_mask(t.w, t.h, ramp, feather_edges(grid, t, None))[None, :, :, None]
        accumulate(acc, wsum, tile, mask, (slice(None), slice(t.y0, t.y1), slice(t.x0, t.x1), slice(None)))
    return normalise(acc, wsum)[:, :plan.orig_h, :plan.orig_w, :].contiguous()


# ----------------------------------------------------------------------------- spatial (latent)
def split_video_latent(latent: dict, info: VideoModelInfo, tile_w_px: int, tile_h_px: int, overlap_px: int, mask_blur_px: int) -> tuple[dict, TilePlan]:
    video_l, audio_l = split_latent(latent)
    v = video_l["samples"]
    if v.ndim != 5:
        raise ValueError("expected a 5D video latent [B, C, T, H, W]")
    s, patch = info.spatial, max(1, info.patch_hw)
    B, C, T, H, W = v.shape
    if B != 1:
        raise ValueError("latent tile split expects batch size 1")
    Hp, Wp = snap_up(H, patch), snap_up(W, patch)
    if (Hp, Wp) != (H, W):
        v = F.pad(v, (0, Wp - W, 0, Hp - H, 0, 0), mode="replicate")
    grid = compute_grid(Wp, Hp, max(patch, tile_w_px // s), max(patch, tile_h_px // s), overlap_px // s, 0, patch)
    tiles = [v[:, :, :, t.y0:t.y1, t.x0:t.x1] for t in grid.tiles]
    extra = {k: val for k, val in video_l.items() if k not in ("samples", "noise_mask")}
    plan = TilePlan(grid, "latent", T, W, H, max(1, mask_blur_px // s), audio_l["samples"] if audio_l is not None else None, extra)
    return {"samples": torch.cat(tiles, dim=0).contiguous()}, plan


def merge_video_latent(stack: dict, plan: TilePlan) -> dict:
    v = stack["samples"]
    grid = plan.grid
    n = len(grid.tiles)
    if v.shape[0] != n:
        raise ValueError(f"latent tile stack has batch {v.shape[0]}, expected {n} tiles")
    acc = torch.zeros((1, v.shape[1], v.shape[2], grid.height, grid.width), dtype=torch.float32)
    wsum = torch.zeros((1, 1, 1, grid.height, grid.width), dtype=torch.float32)
    ramp = min(int(plan.mask_blur), grid.overlap)
    for i, t in enumerate(grid.tiles):
        mask = feather_mask(t.w, t.h, ramp, feather_edges(grid, t, None))[None, None, None]
        accumulate(acc, wsum, v[i:i + 1].to(torch.float32), mask, (slice(None), slice(None), slice(None), slice(t.y0, t.y1), slice(t.x0, t.x1)))
    out = normalise(acc, wsum)[:, :, :, :plan.orig_h, :plan.orig_w].contiguous()
    d = dict(plan.extra)
    d["samples"] = make_nested([out, plan.audio]) if plan.audio is not None else out
    return d


# ----------------------------------------------------------------------------- temporal (latent)
def split_temporal_latent(latent: dict, info: VideoModelInfo, chunk_frames: int, overlap_frames: int) -> tuple[dict, TemporalPlan]:
    video_l, audio_l = split_latent(latent)
    v = video_l["samples"]
    B, C, Tl, H, W = v.shape
    if B != 1:
        raise ValueError("temporal chunk split expects batch size 1")
    fam, temporal = info.family, info.temporal
    total_frames = frames_for_latent_t(Tl, fam, temporal)
    base = 5 if fam == Family.H3 else 1
    overlap = max(base, int(overlap_frames))  # latent chunks must start on block boundaries: overlap >= one base clip
    chunks = plan_temporal_chunks(total_frames, chunk_frames, overlap, fam, temporal)
    if len(chunks) > 1 and not chunk_starts_are_block_aligned(chunks, fam, temporal):
        raise ValueError(f"temporal chunks of {chunks[0].length} frames with overlap {chunks[1].overlap_prev} do not start on latent "
                         f"block boundaries; use a chunk length and overlap on the model grid (H3: 17k+5, LTX: 8n+1)")
    pieces = []
    for c in chunks:
        t0 = latent_index_for_frame(c.start, fam, temporal)
        n = latent_t_for_frames(c.length, fam, temporal)
        pieces.append(v[:, :, t0:t0 + n])
    extra = {k: val for k, val in video_l.items() if k not in ("samples", "noise_mask")}
    plan = TemporalPlan(chunks, fam, temporal, Tl, audio_l["samples"] if audio_l is not None else None, extra)
    return {"samples": torch.cat(pieces, dim=0).contiguous()}, plan


def merge_temporal_latent(stack: dict, plan: TemporalPlan) -> dict:
    v = stack["samples"]
    if v.shape[0] != len(plan.chunks):
        raise ValueError(f"chunk stack has batch {v.shape[0]}, expected {len(plan.chunks)} chunks")
    out = torch.zeros((1, v.shape[1], plan.total_latent, v.shape[3], v.shape[4]), dtype=torch.float32)
    for i, c in enumerate(plan.chunks):
        t0 = latent_index_for_frame(c.start, plan.family, plan.temporal)
        ov = latent_overlap_for_frames(c.overlap_prev, plan.family, plan.temporal)
        paste_temporal_latent(out, v[i:i + 1].to(torch.float32), t0, ov)
    d = dict(plan.extra)
    d["samples"] = make_nested([out, plan.audio]) if plan.audio is not None else out
    return d
