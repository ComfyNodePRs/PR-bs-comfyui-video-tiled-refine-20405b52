# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Seam-fix passes after the main tile pass (Ultimate SD Upscale semantics, video-safe).

* half_tile: re-sample tile-sized regions centred on every seam (rows first, then columns) with a
  gradient mask that peaks on the seam and fades to 0 at the region edges.
* half_tile_intersections: half_tile plus a radial-mask region on every 4-tile intersection.
* band_pass: same regions, but only a narrow band (`band_width` px) around the seam is written back.
  (USDU processes a full-width strip per seam; for video that would not fit in VRAM, so bands are
  tile-sized here.)
Every job is a tile-sized box aligned to the grid alignment, sampled with its own start sigma.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .grid import TileGrid, seam_gradient_mask, radial_mask, snap_down

SEAM_FIX_MODES = ["none", "band_pass", "half_tile", "half_tile_intersections"]


@dataclass
class SeamJob:
    index: int
    kind: str  # "row" | "col" | "corner"
    x0: int
    y0: int
    x1: int
    y1: int
    mask: torch.Tensor  # [h, w] paste weight for the box

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


def band_mask(tile_w: int, tile_h: int, axis: str, center: int, band: int, dtype=torch.float32) -> torch.Tensor:
    """Triangular band: 1 on the seam line, 0 at +-band/2 from it, constant along the other axis."""
    half = max(1.0, band / 2.0)
    if axis == "y":
        d = (torch.arange(tile_h, dtype=dtype) - float(center)).abs()
        g = (1.0 - d / half).clamp(0.0, 1.0)
        return g[:, None].expand(tile_h, tile_w).clone()
    d = (torch.arange(tile_w, dtype=dtype) - float(center)).abs()
    g = (1.0 - d / half).clamp(0.0, 1.0)
    return g[None, :].expand(tile_h, tile_w).clone()


def _clamp_pos(p: int, size: int, length: int, align: int) -> int:
    p = max(0, min(int(p), length - size))
    return snap_down(p, align)


def seam_fix_jobs(grid: TileGrid, mode: str, band_width: int = 64) -> list[SeamJob]:
    if mode not in SEAM_FIX_MODES:
        raise ValueError(f"seam_fix_mode must be one of {SEAM_FIX_MODES}")
    if mode == "none" or grid.rows * grid.cols <= 1:
        return []
    tw, th = grid.tile_w, grid.tile_h
    jobs: list[SeamJob] = []

    def add(kind: str, x0: int, y0: int, mask: torch.Tensor) -> None:
        jobs.append(SeamJob(len(jobs), kind, x0, y0, x0 + tw, y0 + th, mask))

    row_seams = [(grid.at(r, 0).y1 + grid.at(r + 1, 0).y0) // 2 for r in range(grid.rows - 1)]
    col_seams = [(grid.at(0, c).x1 + grid.at(0, c + 1).x0) // 2 for c in range(grid.cols - 1)]
    band = mode == "band_pass"

    for r, sy in enumerate(row_seams):
        y0 = _clamp_pos(sy - th // 2, th, grid.height, grid.align)
        for c in range(grid.cols):
            x0 = grid.at(r, c).x0
            add("row", x0, y0, band_mask(tw, th, "y", sy - y0, band_width) if band else seam_gradient_mask(tw, th, "y"))
    for c, sx in enumerate(col_seams):
        x0 = _clamp_pos(sx - tw // 2, tw, grid.width, grid.align)
        for r in range(grid.rows):
            y0 = grid.at(r, c).y0
            add("col", x0, y0, band_mask(tw, th, "x", sx - x0, band_width) if band else seam_gradient_mask(tw, th, "x"))
    if mode == "half_tile_intersections":
        for sy in row_seams:
            y0 = _clamp_pos(sy - th // 2, th, grid.height, grid.align)
            for sx in col_seams:
                x0 = _clamp_pos(sx - tw // 2, tw, grid.width, grid.align)
                add("corner", x0, y0, radial_mask(tw, th))
    return jobs


def seam_job_count(rows: int, cols: int, mode: str) -> int:
    if mode == "none" or rows * cols <= 1:
        return 0
    n = (rows - 1) * cols + (cols - 1) * rows
    if mode == "half_tile_intersections":
        n += (rows - 1) * (cols - 1)
    return n
