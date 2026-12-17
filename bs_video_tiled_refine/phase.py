# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""One refine PHASE: frames in, frames out, on ONE model, to an explicit target size.

A phase is what you run as one prompt: "take these frames to 2560x1440 with H3 in jumps of at most x1.5",
or "polish these 2K frames at the same size at denoise 0.15". It chains Tier 1 pixel passes (temporal chunks,
feathered tiles, colour fix) and hands frames over, so no latent is kept between passes and nothing is
encoded twice. Phases are meant to be chained through Video Refine Stage Save / Load in separate prompts,
so that each model is loaded alone (RAM and VRAM) and every intermediate result can be inspected.

The target size is explicit: a preset by long edge (1080p / 2K / 3.5K / 4K, aspect kept), the model's
native canvas, the same size (refine only), or custom width / height.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .adapters import VideoModelInfo
from .colorfix import COLOR_FIX_MODES
from .families import Family
from .frame_grid import h3_native_canvas
from .grid import snap_round
from .passes import RefinePass, _p
from .planning import DEFAULT_SECONDS_PER_UNIT, fmt_seconds, plan_refine
from .sampling import flush_vram
from .stages import debug_dir as _debug_dir
from .tier1_refine import RefineParams, VideoTiledRefiner

TARGET_CUSTOM = "custom (target_width / target_height)"
TARGET_SAME = "same size (refine / clean-up only)"
TARGET_NATIVE = "model native canvas (H3: 768p)"
TARGET_PRESETS: dict[str, Optional[int]] = {
    TARGET_CUSTOM: None,
    TARGET_SAME: 0,
    TARGET_NATIVE: -1,
    "1080p (1920 long edge)": 1920,
    "2K (2560 long edge)": 2560,
    "3.5K (3456 long edge)": 3456,
    "4K UHD (3840 long edge)": 3840,
}
TARGET_CHOICES = list(TARGET_PRESETS)
TILE_SHAPES = ["square", "native canvas (H3: 768p canvas of the target aspect)"]

# per-family defaults for a pixel pass: tile, overlap, chunk frames, chunk overlap
FAMILY_TILING = {
    Family.H3: (768, 96, 124, 22),
    Family.LTX: (1024, 128, 121, 24),
}


def family_tiling(info: VideoModelInfo) -> tuple[int, int, int, int]:
    return FAMILY_TILING.get(info.family, (768, 96, 124, 22))


def resolve_target(preset: str, src_w: int, src_h: int, target_w: int, target_h: int, info: VideoModelInfo) -> tuple[int, int]:
    """Final size in pixels for a phase (snapped to the model alignment)."""
    align = info.align_px
    if preset not in TARGET_PRESETS:
        raise ValueError(f"unknown target {preset!r}")
    long_edge = TARGET_PRESETS[preset]
    if long_edge is None:
        if target_w <= 0 and target_h <= 0:
            raise ValueError("custom target: set target_width and / or target_height")
        w, h = target_w, target_h
        if w <= 0:
            w = h * src_w / max(1, src_h)
        if h <= 0:
            h = w * src_h / max(1, src_w)
    elif long_edge == 0:
        w, h = src_w, src_h
    elif long_edge == -1:
        if info.family == Family.H3:
            w, h = h3_native_canvas(src_w, src_h)
        else:
            w, h = src_w, src_h
    else:
        if src_w >= src_h:
            w, h = long_edge, long_edge * src_h / max(1, src_w)
        else:
            w, h = long_edge * src_w / max(1, src_h), long_edge
    return max(align, snap_round(int(round(w)), align)), max(align, snap_round(int(round(h)), align))


def phase_passes(src_w: int, src_h: int, tgt_w: int, tgt_h: int, info: VideoModelInfo, max_jump: float = 1.5,
                 start_sigma: float = 0.0, denoise: float = 0.0, steps: int = 6, tile: int = 0, overlap: int = 0,
                 temporal_frames: int = 0, temporal_overlap: int = 0, color_fix: str = "wavelet", color_fix_radius: int = 32,
                 native_first: bool = True, native_sigma: float = 0.65, native_steps: int = 8, tile_shape: str = "square",
                 upscale_method: str = "lanczos") -> list[RefinePass]:
    """Pixel passes from the source size to the target: an optional native-canvas regeneration first (H3, sub-768p
    sources), then geometric jumps of at most `max_jump`. start_sigma 0 = auto ramp 0.55 -> 0.35 across the jumps
    (0.45 for a single same-size pass); denoise > 0 = KSampler-style on the model curve, same value on every pass."""
    import math
    d_tile, d_overlap, d_tf, d_to = family_tiling(info)
    tile = int(tile) if tile > 0 else d_tile
    overlap = int(overlap) if overlap > 0 else (d_overlap if tile == d_tile else max(16, tile // 8))
    temporal_frames = int(temporal_frames) if temporal_frames > 0 else d_tf
    temporal_overlap = int(temporal_overlap) if temporal_overlap > 0 else d_to
    align = info.align_px
    passes: list[RefinePass] = []
    cw, ch = src_w, src_h
    if native_first and info.family == Family.H3:
        nw, nh = h3_native_canvas(src_w, src_h)
        if src_w * src_h < nw * nh * 0.9 and nw * nh <= tgt_w * tgt_h * 1.05:
            to_native = (nw, nh) == (tgt_w, tgt_h)
            sigma_n = float(start_sigma) if (start_sigma > 0 and to_native) else float(native_sigma)
            passes.append(_p(mode="pixel", width=nw, height=nh, tile_width=max(256, min(2048, nw)), tile_height=max(256, min(2048, nh)),
                             tile_overlap=0, mask_blur=0, tile_padding=0, start_sigma=sigma_n, denoise=float(denoise) if to_native else 0.0,
                             refine_steps=int(steps) if to_native else int(native_steps), temporal_frames=temporal_frames,
                             temporal_overlap=temporal_overlap, color_fix=color_fix, color_fix_radius=color_fix_radius,
                             upscale_method=upscale_method, label=f"native regen to {nw}x{nh}"))
            cw, ch = nw, nh
            if to_native:
                return passes
    factor = max(tgt_w / max(1, cw), tgt_h / max(1, ch))
    if factor <= 1.0 + 1e-6:
        n = 1
    else:
        n = 1 if factor <= max_jump else int(math.ceil(math.log(factor) / math.log(max_jump) - 1e-9))
        n = max(1, n)
    same = (tgt_w, tgt_h) == (cw, ch)
    for k in range(1, n + 1):
        if k == n:
            w, h = tgt_w, tgt_h
        else:
            f = factor ** (k / n)
            w = max(align, snap_round(round(cw * f), align))
            h = max(align, snap_round(round(ch * f), align))
        if start_sigma > 0:
            sigma = float(start_sigma)
        elif same:
            sigma = 0.45
        else:
            sigma = 0.55 if n == 1 else 0.55 + (0.35 - 0.55) * (k - 1) / (n - 1)
        if tile_shape != "square" and info.family == Family.H3:
            # every tile is a full native H3 canvas (1376x768 for 16:9): the shape the model was trained on, big overlaps
            nw_, nh_ = h3_native_canvas(w, h)
            tw, th = max(256, min(nw_, w)), max(256, min(nh_, h))
        else:
            tw = max(256, min(tile, w))
            th = max(256, min(tile, h))
        ov = overlap if (tw < w or th < h) else 0
        label = f"clean-up at {w}x{h}" if same else f"pixel {k}/{n} to {w}x{h}"
        pad = 0 if ov == 0 else min(32, max(0, (w - tw) // 2), max(0, (h - th) // 2))   # context ring, discarded on paste
        passes.append(_p(mode="pixel", width=w, height=h, tile_width=tw, tile_height=th, tile_overlap=ov, mask_blur=0, tile_padding=pad,
                         start_sigma=round(sigma, 3), denoise=float(denoise), refine_steps=int(steps), temporal_frames=temporal_frames,
                         temporal_overlap=temporal_overlap, color_fix=color_fix, color_fix_radius=color_fix_radius,
                         upscale_method=upscale_method, label=label))
    return passes


@dataclass
class PhaseParams:
    seed: int = 0
    cfg: float = 1.0
    scheduler: str = "model_curve"
    model_family: str = "auto"
    tiled_vae: bool = True
    upscale_method: str = "lanczos"
    mode_type: str = "chess"
    flush_first: bool = True
    dry_run: bool = False
    debug_tiles: bool = False
    debug_name: str = "phase"
    seconds_per_unit: float = DEFAULT_SECONDS_PER_UNIT
    progress_text: object = None
    preview: bool = True


@dataclass
class PhaseResult:
    frames: torch.Tensor
    report: str
    passes: list = field(default_factory=list)
    width: int = 0
    height: int = 0


def run_phase(model, vae, positive, negative, sampler, frames: torch.Tensor, passes: list[RefinePass], info: VideoModelInfo,
              params: PhaseParams, upscale_model=None, sigmas=None) -> PhaseResult:
    """Chain pixel passes on frames [T,H,W,3]. Each pass is a full Tier 1 run (upscale, tiles, chunks, colour fix)."""
    report: list[str] = []

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS Video Refine Phase] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    frames = frames.to("cpu", torch.float32)[..., :3]
    T, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    say(info.describe())
    say(f"source {W}x{H}, {T} frames; {len(passes)} pass(es):")
    for i, rp in enumerate(passes):
        say("  " + rp.describe(i))
    try:
        ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    plan = plan_refine(W, H, T, passes, info, params.seconds_per_unit, model_sampling=ms)
    say("plan:\n" + "\n".join("  " + line for line in plan.text().splitlines()))
    if params.dry_run:
        say("dry run: nothing sampled, the input frames are returned unchanged")
        show("dry run: " + fmt_seconds(plan.total_seconds) + " planned")
        return PhaseResult(frames, "\n".join(report), passes, W, H)
    if params.flush_first:
        before, after = flush_vram()
        say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
    t_start = time.perf_counter()
    done_units = 0.0
    planned = [p.units for p in plan.passes]
    cur = frames
    for i, rp in enumerate(passes):
        t_pass = time.perf_counter()
        prefix = f"pass {i + 1}/{len(passes)} "
        say(f"pass {i + 1}/{len(passes)} [{rp.label}] starting; elapsed {fmt_seconds(time.perf_counter() - t_start)}")
        rparams = RefineParams(upscale_by=rp.upscale_by, width=rp.width, height=rp.height, tile_width=rp.tile_width, tile_height=rp.tile_height,
                               tile_overlap=rp.tile_overlap, mask_blur=rp.mask_blur, tile_padding=rp.tile_padding, start_sigma=rp.start_sigma,
                               refine_steps=rp.refine_steps, cfg=rp.cfg if rp.cfg > 0 else params.cfg, seam_fix_mode=rp.seam_fix_mode,
                               seam_fix_start_sigma=rp.seam_fix_start_sigma, mode_type=params.mode_type, seed=int(params.seed) + (i + 1) * 100000,
                               temporal_frames=rp.temporal_frames, temporal_overlap=rp.temporal_overlap, cond_mode=rp.cond_mode,
                               audio_denoise=0.0, tiled_vae=params.tiled_vae, decode_tiles=True, latent_output="none",
                               upscale_method=rp.upscale_method or params.upscale_method, preview=params.preview,
                               progress_text=params.progress_text, progress_prefix=prefix, scheduler=params.scheduler, denoise=rp.denoise,
                               color_fix=rp.color_fix, color_fix_radius=rp.color_fix_radius,
                               debug_dir=_debug_dir(f"{params.debug_name}_pass{i + 1}") if params.debug_tiles else "")
        refiner = VideoTiledRefiner(model, vae, positive, negative, sampler, sigmas, rparams, image=cur, upscale_model=upscale_model,
                                    model_family=params.model_family)
        cur, _, sub = refiner.run()
        report.extend("  " + line for line in sub.splitlines())
        done_units += planned[i] if i < len(planned) else 0.0
        say(f"  pass {i + 1} done in {fmt_seconds(time.perf_counter() - t_pass)}: now {cur.shape[2]}x{cur.shape[1]} px")
        del refiner
    elapsed = time.perf_counter() - t_start
    measured = elapsed / plan.total_units if plan.total_units > 0 else float("nan")
    say(f"phase done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(plan.total_seconds)}); measured {measured:.3f} s per unit")
    show(f"phase done in {fmt_seconds(elapsed)}")
    return PhaseResult(cur, "\n".join(report), passes, int(cur.shape[2]), int(cur.shape[1]))
