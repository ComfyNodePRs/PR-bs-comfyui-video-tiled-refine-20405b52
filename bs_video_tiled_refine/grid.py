# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Spatial tile grid with overlap, context padding, alignment and feather masks.

All sizes are in pixels unless stated otherwise. `align` is the pixel multiple every tile edge must
respect (latent stride x DiT patch, e.g. 32 for H3 / LTX). Because the canvas,
the tile size, the overlap and the padding are all multiples of `align`, every crop box is aligned too,
which keeps latent tiles even-sized for (1,2,2)-patch DiTs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


def snap_down(v: int, m: int) -> int:
    return (int(v) // m) * m if m > 1 else int(v)


def snap_up(v: int, m: int) -> int:
    return -((-int(v)) // m) * m if m > 1 else int(v)


def snap_round(v: int, m: int) -> int:
    return int(round(int(v) / m)) * m if m > 1 else int(v)


@dataclass(frozen=True)
class TileBox:
    index: int
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    cx0: int  # crop box = tile box grown by the context padding, clamped to the canvas
    cy0: int
    cx1: int
    cy1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cw(self) -> int:
        return self.cx1 - self.cx0

    @property
    def ch(self) -> int:
        return self.cy1 - self.cy0

    # offsets of the tile inside its crop
    @property
    def ox(self) -> int:
        return self.x0 - self.cx0

    @property
    def oy(self) -> int:
        return self.y0 - self.cy0

    def scaled(self, s: int) -> "TileBox":
        """Same box in latent units (all coordinates are multiples of the stride by construction)."""
        return TileBox(self.index, self.row, self.col, self.x0 // s, self.y0 // s, self.x1 // s, self.y1 // s,
                       self.cx0 // s, self.cy0 // s, self.cx1 // s, self.cy1 // s)


@dataclass
class TileGrid:
    width: int
    height: int
    tile_w: int
    tile_h: int
    overlap: int
    padding: int
    align: int
    rows: int
    cols: int
    tiles: list[TileBox] = field(default_factory=list)

    def at(self, row: int, col: int) -> TileBox:
        return self.tiles[row * self.cols + col]

    def summary(self) -> str:
        return (f"{self.cols}x{self.rows} tiles of {self.tile_w}x{self.tile_h}px, overlap {self.overlap}px, "
                f"padding {self.padding}px, align {self.align}px over a {self.width}x{self.height} canvas")


def _positions(length: int, tile: int, overlap: int) -> list[int]:
    if tile >= length:
        return [0]
    stride = tile - overlap
    n = math.ceil((length - overlap) / stride)
    pos = []
    for i in range(n):
        p = i * stride
        if p + tile > length:
            p = length - tile
        if not pos or p != pos[-1]:
            pos.append(p)
    return pos


def compute_grid(width: int, height: int, tile_w: int, tile_h: int, overlap: int, padding: int, align: int) -> TileGrid:
    """Lay out overlapping tiles over an aligned canvas.

    `width`/`height` must already be multiples of `align`. Tile sizes are snapped DOWN to `align` (and
    clamped to the canvas), overlap and padding are snapped to the nearest multiple. The last tile of a
    row/column is shifted back so it ends exactly at the canvas edge (uniform tile sizes, like LTXV
    tiled sampler and core context windows), so every sampled tile has the same shape.
    """
    align = max(1, int(align))
    if width % align or height % align:
        raise ValueError(f"canvas {width}x{height} is not a multiple of the alignment {align}")
    tile_w = max(align, min(snap_down(tile_w, align), width))
    tile_h = max(align, min(snap_down(tile_h, align), height))
    overlap = max(0, snap_round(overlap, align))
    overlap = min(overlap, tile_w - align, tile_h - align)
    overlap = max(0, overlap)
    padding = max(0, snap_round(padding, align))

    xs = _positions(width, tile_w, overlap)
    ys = _positions(height, tile_h, overlap)
    tiles: list[TileBox] = []
    for r, y0 in enumerate(ys):
        for c, x0 in enumerate(xs):
            x1, y1 = x0 + tile_w, y0 + tile_h
            tiles.append(TileBox(len(tiles), r, c, x0, y0, x1, y1,
                                 max(0, x0 - padding), max(0, y0 - padding),
                                 min(width, x1 + padding), min(height, y1 + padding)))
    return TileGrid(width, height, tile_w, tile_h, overlap, padding, align, len(ys), len(xs), tiles)


def processing_order(grid: TileGrid, mode: str = "linear") -> list[int]:
    """Tile indices in processing order. "chess" runs the even parity first so the odd tiles see
    refined neighbours in their context padding (USDU chess mode)."""
    if mode == "chess":
        first = [t.index for t in grid.tiles if (t.row + t.col) % 2 == 0]
        second = [t.index for t in grid.tiles if (t.row + t.col) % 2 == 1]
        return first + second
    return [t.index for t in grid.tiles]


def feather_edges(grid: TileGrid, tile: TileBox, done: set[int] | None = None) -> set[str]:
    """Which sides of `tile` should be feathered.

    With `done` (indices already pasted) only sides whose neighbour is already on the canvas are
    feathered, which is what makes sequential in-place compositing order-consistent: the overlap
    between A (pasted first, hard edge) and B (pasted second, ramped edge) becomes a clean linear
    crossfade A*(1-m) + B*m with no source leakage. Without `done`, every side that has a neighbour is
    feathered (accumulate-then-normalise compositing).
    """
    edges: set[str] = set()
    if grid.overlap <= 0:
        return edges

    def has(r: int, c: int) -> bool:
        if r < 0 or c < 0 or r >= grid.rows or c >= grid.cols:
            return False
        return done is None or grid.at(r, c).index in done

    if has(tile.row, tile.col - 1):
        edges.add("L")
    if has(tile.row, tile.col + 1):
        edges.add("R")
    if has(tile.row - 1, tile.col):
        edges.add("T")
    if has(tile.row + 1, tile.col):
        edges.add("B")
    return edges


def feather_mask(tile_w: int, tile_h: int, ramp: int, edges: set[str], dtype=torch.float32) -> torch.Tensor:
    """[tile_h, tile_w] weight in [0,1]: 1 inside, linear ramp 0 -> 1 over `ramp` pixels inward from each
    edge listed in `edges` (subset of L, R, T, B). Separable, so corners are the product of both ramps."""
    m = torch.ones((tile_h, tile_w), dtype=dtype)
    ramp = int(max(0, min(ramp, tile_w, tile_h)))
    if ramp <= 0 or not edges:
        return m
    # first pixel at the edge gets weight 0 (neighbour keeps it), the ramp-th pixel gets weight ~1
    r = torch.linspace(0.0, 1.0, ramp + 1, dtype=dtype)[:-1] if ramp > 1 else torch.tensor([0.5], dtype=dtype)
    if "L" in edges:
        m[:, :ramp] *= r[None, :]
    if "R" in edges:
        m[:, tile_w - ramp:] *= r.flip(0)[None, :]
    if "T" in edges:
        m[:ramp, :] *= r[:, None]
    if "B" in edges:
        m[tile_h - ramp:, :] *= r.flip(0)[:, None]
    return m


def seam_gradient_mask(tile_w: int, tile_h: int, axis: str, dtype=torch.float32) -> torch.Tensor:
    """USDU half-tile seam-fix mask: 0 at the two edges, 1 in the middle, along `axis` ("y" for a
    horizontal seam band, "x" for a vertical seam band). Constant along the other axis."""
    if axis == "y":
        g = torch.cat([torch.linspace(0, 1, tile_h // 2, dtype=dtype), torch.linspace(1, 0, tile_h - tile_h // 2, dtype=dtype)])
        return g[:, None].expand(tile_h, tile_w).clone()
    g = torch.cat([torch.linspace(0, 1, tile_w // 2, dtype=dtype), torch.linspace(1, 0, tile_w - tile_w // 2, dtype=dtype)])
    return g[None, :].expand(tile_h, tile_w).clone()


def radial_mask(tile_w: int, tile_h: int, dtype=torch.float32) -> torch.Tensor:
    """USDU intersection mask: 1 at the centre falling linearly to 0 at the inscribed ellipse."""
    yy = torch.linspace(-1, 1, tile_h, dtype=dtype)[:, None]
    xx = torch.linspace(-1, 1, tile_w, dtype=dtype)[None, :]
    return (1.0 - torch.sqrt(xx * xx + yy * yy)).clamp(0.0, 1.0)
