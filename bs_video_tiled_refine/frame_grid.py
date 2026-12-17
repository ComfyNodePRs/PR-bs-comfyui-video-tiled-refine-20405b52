# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Pixel-frame <-> latent-step arithmetic per model family and temporal chunk planning.

MiniMax H3 (verified against ComfyUI master `comfy_extras/nodes_minimax_h3.py` and `comfy/sd.py`):
    frames 17k+5  <->  latent steps 5k+2, block structured: every 5 latent steps cover (1,4,4,4,4) frames.
    align_frame_count(n): n += 1 until n % 17 == 5.
    video_latent_t(n): 2 if n <= 5 else ((n-5)//17)*5 + 2.
    audio latent length = round(frames / 24 * 40)  (24 fps video, 40 audio latents per second).
LTX-Video: frames 8n+1 <-> latent steps n+1.
Other video models (generic): frames t*n+1 <-> latent steps n+1, t = the VAE temporal compression.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .families import Family, DEFAULTS

H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
H3_FPS = 24
H3_AUDIO_LATENT_FPS = 40


# ----------------------------------------------------------------------------- MiniMax H3
def h3_align_frame_count(n: int) -> int:
    """Snap a frame count UP to the 17k+5 grid (exact port of the core helper)."""
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def h3_video_latent_t(frame_count: int) -> int:
    """Latent temporal steps for a (grid-aligned) frame count (exact port of the core helper)."""
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def h3_frames_for_latent_t(latent_t: int) -> int:
    """Frames decoded from `latent_t` steps (core VAE upscale_ratio: max(1, (t-2)//5*17+5))."""
    if latent_t <= 1:
        return 1
    return max(1, (latent_t - 2) // 5 * 17 + 5)


def h3_frames_covered_by_tokens(latent_t: int) -> int:
    """Frames covered by the first `latent_t` tokens of the block structure (1,4,4,4,4)."""
    return sum(H3_FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def h3_audio_t(frame_count: int) -> int:
    """Audio latent frames for a clip of `frame_count` video frames (core: round(duration * 40))."""
    return int(round(frame_count / H3_FPS * H3_AUDIO_LATENT_FPS))


def h3_audio_range(f0: int, f1: int) -> tuple[int, int]:
    """Audio latent index range covering pixel frames [f0, f1)."""
    return int(round(f0 / H3_FPS * H3_AUDIO_LATENT_FPS)), int(round(f1 / H3_FPS * H3_AUDIO_LATENT_FPS))


def h3_native_canvas(width: int, height: int) -> tuple[int, int]:
    """H3 native canvas for an aspect ratio: 768 px short edge, 768x1344 area cap, per-axis round to 32
    (exact port of `adapt_canvas` in comfy_extras/nodes_minimax_h3.py). 864x480 -> 1376x768."""
    ratio = width / max(1, height)
    if ratio >= 1.0:
        nom_w, nom_h = 768 * ratio, 768.0
    else:
        nom_w, nom_h = 768.0, 768 / ratio
    cap = 768 * 1344
    if nom_w * nom_h > cap:
        s = math.sqrt(cap / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return max(32, round(nom_w / 32) * 32), max(32, round(nom_h / 32) * 32)


# ----------------------------------------------------------------------------- generic grid helpers
def _grid(family: Family, temporal: int | None = None) -> tuple[int, int]:
    """(step, base) of the valid frame-count grid: valid n = base + k*step."""
    if family == Family.H3:
        return 17, 5
    if family == Family.LTX:
        return 8, 1
    t = int(temporal) if temporal else DEFAULTS[Family.GENERIC].temporal
    return max(1, t), 1


def snap_frames(n: int, family: Family, mode: str = "up", temporal: int | None = None) -> int:
    """Snap a frame count onto the family grid. mode: "up" (pad), "down" (crop) or "nearest"."""
    step, base = _grid(family, temporal)
    n = int(n)
    if n <= base:
        return base
    k = (n - base) / step
    if mode == "up":
        k = math.ceil(k - 1e-9)
    elif mode == "down":
        k = math.floor(k + 1e-9)
    elif mode == "nearest":
        k = int(round(k))
    else:
        raise ValueError(f"bad snap mode {mode}")
    return base + max(0, k) * step


def is_on_grid(n: int, family: Family, temporal: int | None = None) -> bool:
    step, base = _grid(family, temporal)
    return n >= base and (n - base) % step == 0


def latent_t_for_frames(n: int, family: Family, temporal: int | None = None) -> int:
    """Latent temporal length produced by encoding `n` (grid-aligned) frames."""
    if family == Family.H3:
        return 1 if n <= 1 else h3_video_latent_t(n)
    step, _ = _grid(family, temporal)
    return (max(1, n) - 1) // step + 1


def frames_for_latent_t(t: int, family: Family, temporal: int | None = None) -> int:
    """Pixel frames decoded from `t` latent steps."""
    if family == Family.H3:
        return h3_frames_for_latent_t(t)
    step, _ = _grid(family, temporal)
    return (max(1, t) - 1) * step + 1


# ----------------------------------------------------------------------------- temporal chunk planning
@dataclass(frozen=True)
class TemporalChunk:
    index: int
    start: int          # first pixel frame (inclusive)
    end: int            # last pixel frame (exclusive)
    overlap_prev: int   # frames shared with the previous chunk (crossfaded on merge)

    @property
    def length(self) -> int:
        return self.end - self.start


def latent_index_for_frame(frame: int, family: Family, temporal: int | None = None) -> int:
    """Latent step index at which a block-aligned pixel frame starts (H3: 5 tokens per 17 frames)."""
    if family == Family.H3:
        return (frame // 17) * 5
    step, _ = _grid(family, temporal)
    return frame // step


def latent_overlap_for_frames(overlap_frames: int, family: Family, temporal: int | None = None) -> int:
    """Latent steps shared by two chunks that share `overlap_frames` (a grid-valid count) frames."""
    if overlap_frames <= 0:
        return 0
    if family == Family.H3:
        return h3_video_latent_t(overlap_frames)
    step, _ = _grid(family, temporal)
    return (overlap_frames - 1) // step + 1


def chunk_starts_are_block_aligned(chunks: list["TemporalChunk"], family: Family, temporal: int | None = None) -> bool:
    step = 17 if family == Family.H3 else _grid(family, temporal)[0]
    return all(c.start % step == 0 for c in chunks)


def plan_temporal_chunks(total_frames: int, chunk_frames: int, overlap_frames: int, family: Family,
                         temporal: int | None = None) -> list[TemporalChunk]:
    """Split [0, total_frames) into chunks of a grid-valid length with a fixed overlap.

    * `chunk_frames` is snapped DOWN to the family grid (never longer than requested), and to
      `total_frames` when the clip is shorter.
    * `overlap_frames` (> 0) is snapped to the NEAREST grid-valid count too (H3: 5, 22, 39...; LTX: 1, 9,
      17...) and clamped below the chunk length. With both values on the grid the stride
      is a whole number of latent blocks, so every chunk starts on a latent block boundary and chunks can
      be merged in latent space as well as in pixel space.
    * The last chunk is shifted back so it ends exactly at total_frames (static-standard schedule,
      same policy as ComfyUI core context windows), so every chunk has the same valid length.
    `total_frames` itself must be grid-valid (pad the clip first with `snap_frames(..., "up")`).
    """
    total_frames = int(total_frames)
    if chunk_frames <= 0 or chunk_frames >= total_frames:
        return [TemporalChunk(0, 0, total_frames, 0)]
    chunk = snap_frames(chunk_frames, family, "down", temporal)
    chunk = min(chunk, total_frames)
    if chunk >= total_frames:
        return [TemporalChunk(0, 0, total_frames, 0)]
    overlap = 0 if overlap_frames <= 0 else snap_frames(overlap_frames, family, "nearest", temporal)
    while overlap >= chunk:
        overlap = snap_frames(overlap - 1, family, "down", temporal) if overlap > _grid(family, temporal)[1] else 0
        if overlap <= 0:
            overlap = 0
            break
    stride = chunk - overlap
    chunks: list[TemporalChunk] = []
    start = 0
    while True:
        end = start + chunk
        if end >= total_frames:
            start = total_frames - chunk
            end = total_frames
        prev_end = chunks[-1].end if chunks else 0
        ov = max(0, prev_end - start) if chunks else 0
        if chunks and chunks[-1].start == start:
            break  # stride landed exactly on the end: the previous chunk already covers it
        chunks.append(TemporalChunk(len(chunks), start, end, ov))
        if end >= total_frames:
            break
        start += stride
    return chunks
