# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Dry-run planning and cost model for refine passes (no model, no sampling).

Work unit: one **megapixel x frame x step** of DiT sampling. Measured on an RTX 4090 with MiniMax H3
(1080p pixel pass: 6 tiles of 832x832 x 124 frames x 6 steps in ~1200 s), one unit is ~0.3 s, and a VAE
decode or encode of the same area costs about one step-equivalent (2560x1472 x 124 frames decoded in ~174 s).
So the model charges:
  * pixel tile job:  crop_MP x frames x (steps + 2)          (encode + steps + decode per tile)
  * source decode:   src_MP x frames
Every real run prints its measured seconds per unit so the estimate can be recalibrated per machine / model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .adapters import VideoModelInfo
from .families import Family
from .frame_grid import latent_t_for_frames, plan_temporal_chunks, snap_frames
from .grid import compute_grid, snap_round
from .latent_upscale import target_size
from .seam_fix import seam_job_count

DEFAULT_SECONDS_PER_UNIT = 0.3
ATTENTION_REF_TOKENS = 16_000      # a 768x768 tile x 90 frames on H3: where seconds_per_unit is calibrated


def attention_factor(tokens: int) -> float:
    """Cost multiplier of one DiT forward vs the calibration point: attention is quadratic in tokens, so long or large
    windows cost more per unit. Fitted on two RTX 4090 / H3 measurements (0.147 s/unit at 15.5k tokens, 0.261 at 108k):
    s/unit = 0.128 + 1.23e-6 x tokens, normalised to 1.0 at 16k tokens."""
    return (0.128 + 1.23e-6 * float(max(0, tokens))) / (0.128 + 1.23e-6 * ATTENTION_REF_TOKENS)


def dit_tokens(win_w_px: int, win_h_px: int, lat_frames: int, info) -> int:
    import math
    unit = max(1, info.spatial) * max(1, info.patch_hw)
    return int(lat_frames) * int(math.ceil(win_w_px / unit)) * int(math.ceil(win_h_px / unit))


def fmt_seconds(s: float) -> str:
    s = max(0.0, float(s))
    if s < 60:
        return f"{s:.0f}s"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


@dataclass
class PassPlan:
    index: int
    label: str
    mode: str
    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    frames: int
    steps: int
    start_sigma: float
    chunks: int = 1
    chunk_frames: int = 0
    cols: int = 0
    rows: int = 0
    tiles_per_chunk: int = 0
    seam_jobs_per_chunk: int = 0
    jobs: int = 0               # tile samplings (per chunk x chunks)
    dit_forwards: int = 0       # jobs x steps
    vae_calls: int = 0
    units: float = 0.0
    attn_factor: float = 1.0    # cost multiplier of the sampling units (attention grows with tokens per forward)
    tokens: int = 0             # tokens per DiT forward
    notes: list[str] = field(default_factory=list)

    def seconds(self, seconds_per_unit: float) -> float:
        return self.units * self.attn_factor * seconds_per_unit

    def describe(self, seconds_per_unit: float) -> str:
        size = f"{self.src_w}x{self.src_h} -> {self.dst_w}x{self.dst_h}"
        if self.mode == "pixel":
            grid = f"{self.cols}x{self.rows} tiles" + (f" + {self.seam_jobs_per_chunk} seam regions" if self.seam_jobs_per_chunk else "")
            span = f"{self.chunks} chunk(s) of {self.chunk_frames} frames"
            body = f"{grid} per chunk, {span} -> {self.jobs} tile samplings x {self.steps} steps = {self.dit_forwards} DiT forwards, {self.vae_calls} VAE calls"
        else:
            body = f"{self.dit_forwards} DiT forwards, {self.vae_calls} VAE calls"
        est = fmt_seconds(self.seconds(seconds_per_unit))
        if self.tokens:
            body += f", {self.tokens:,} tokens per forward (x{self.attn_factor:.2f})"
        return f"pass {self.index} [{self.label}] {self.mode}: {size}, {self.frames} frames, start_sigma {self.start_sigma:g}: {body}; ~{est}" + \
               ("".join(f"\n    note: {n}" for n in self.notes))


@dataclass
class RefinePlan:
    passes: list[PassPlan]
    frames_in: int
    frames_valid: int
    seconds_per_unit: float
    final_w: int = 0
    final_h: int = 0

    @property
    def total_jobs(self) -> int:
        return sum(p.jobs for p in self.passes)

    @property
    def total_units(self) -> float:
        return sum(p.units for p in self.passes)

    @property
    def total_seconds(self) -> float:
        return sum(p.seconds(self.seconds_per_unit) for p in self.passes)

    def text(self) -> str:
        lines = [f"{self.frames_in} frames" + (f" (padded to {self.frames_valid} on the model grid)" if self.frames_valid != self.frames_in else "")]
        lines += [p.describe(self.seconds_per_unit) for p in self.passes]
        lines.append(f"TOTAL: {self.total_jobs} samplings, {sum(p.dit_forwards for p in self.passes)} DiT forwards, "
                     f"{sum(p.vae_calls for p in self.passes)} VAE calls, {self.total_units:,.0f} units -> ~{fmt_seconds(self.total_seconds)} "
                     f"at {self.seconds_per_unit:g} s/unit at 16k tokens per forward, attention-corrected (calibrate with the 'measured' line of a real run)")
        if self.final_w:
            lines.append(f"output: {self.final_w}x{self.final_h}")
        return "\n".join(lines)


def _mp(w: int, h: int) -> float:
    return w * h / 1e6


def plan_refine(width: int, height: int, frames: int, passes, info: VideoModelInfo,
                seconds_per_unit: float = DEFAULT_SECONDS_PER_UNIT, model_sampling=None) -> RefinePlan:
    """Dry run of a chain of pixel passes over a clip of `width` x `height` x `frames` (pixels). `passes` are RefinePass
    objects. `model_sampling`: the model's sampling object, used to convert a pass `denoise` into the printed start sigma."""
    fam, align = info.family, info.align_px
    T = snap_frames(int(frames), fam, "up", info.temporal)
    cw, ch = max(align, snap_round(int(width), align)), max(align, snap_round(int(height), align))
    plans: list[PassPlan] = []
    for idx, rp in enumerate(passes, start=1):
        steps = rp.refine_steps
        sigma = rp.start_sigma
        if getattr(rp, "denoise", 0.0) > 0 and model_sampling is not None:
            from .sigmas import start_sigma_from_denoise
            sigma = start_sigma_from_denoise(model_sampling, rp.denoise)
        _, _, dh, dw = target_size(ch // info.spatial, cw // info.spatial, info, rp.upscale_by, rp.width, rp.height)
        pp = PassPlan(idx, rp.label or rp.mode, rp.mode, cw, ch, dw, dh, T, steps, sigma)
        grid = compute_grid(dw, dh, rp.tile_width, rp.tile_height, rp.tile_overlap, rp.tile_padding, align)
        chunks = plan_temporal_chunks(T, rp.temporal_frames, rp.temporal_overlap, fam, info.temporal)
        seams = seam_job_count(grid.rows, grid.cols, rp.seam_fix_mode)
        pp.cols, pp.rows, pp.tiles_per_chunk, pp.seam_jobs_per_chunk = grid.cols, grid.rows, len(grid.tiles), seams
        pp.chunks, pp.chunk_frames = len(chunks), chunks[0].length
        per_chunk = len(grid.tiles) + seams
        pp.jobs = per_chunk * len(chunks)
        pp.dit_forwards = pp.jobs * steps
        pp.vae_calls = 1 + 2 * pp.jobs  # source decode + encode/decode per job
        units = _mp(cw, ch) * T  # decode of the source clip
        for c in chunks:
            for t in grid.tiles:
                units += _mp(t.cw, t.ch) * c.length * (steps + 2)
            seam_mp = _mp(min(dw, grid.tile_w + 2 * grid.padding), min(dh, grid.tile_h + 2 * grid.padding))
            units += seams * seam_mp * c.length * (steps + 2)
        pp.units = units
        if grid.tiles:
            t0_ = grid.tiles[0]
            pp.tokens = dit_tokens(t0_.cw, t0_.ch, latent_t_for_frames(chunks[0].length, fam, info.temporal), info)
            pp.attn_factor = attention_factor(pp.tokens)
        if len(chunks) > 1 and fam == Family.H3 and rp.temporal_overlap < 5:
            pp.notes.append("temporal_overlap < 5 on H3: chunks are not block aligned, the latent output is re-encoded")
        plans.append(pp)
        cw, ch = dw, dh
    return RefinePlan(plans, int(frames), T, float(seconds_per_unit), cw, ch)


def tier1_units(crop_w: int, crop_h: int, frames: int, steps: int) -> float:
    """Units of one Tier 1 tile job, used by the runtime to measure the real seconds per unit."""
    return _mp(crop_w, crop_h) * frames * (steps + 2)
