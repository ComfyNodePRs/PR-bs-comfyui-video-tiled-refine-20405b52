# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""SeedVR2 (ByteDance, ComfyUI native since 0.28) as a same-resolution clean-up: pre-blur, one step, tiles + sections.

SeedVR2 is a one-step restoration DiT: it takes the (degraded) clip as a conditioning latent and produces the clean
clip from pure noise in a single Euler step (the official template: KSampler, 1 step, cfg 1, denoise 1). Run at the
input's own resolution it is a restorer / sharpener, not an upscaler, which is what a final clean-up wants.

Two things this node adds to the core nodes:
* a **Gaussian pre-blur** of the frames the model sees (the model then rebuilds detail on a clean base; the amount is
  per-clip, the user's best knob), while the colour fix and the final blend use the UNBLURRED source;
* **spatial windows + temporal sections** chosen by a VRAM budget, exactly like the H3 sectioned node, so a 4K clip
  runs on 24 GB: core's own cost model (0.55 GiB per megapixel x latent frame + a reserve) decides how many windows,
  the fewest that fit. Windows are single-step restorations blended over the whole overlap with the per-window colour
  fix; sections (4n+1 frames, ~30 frames = the model's temporal window) overlap by a few frames and are crossfaded,
  the overlap frames of a section being the previous section's output so both agree.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

from .adapters import VideoModelInfo
from .colorfix import _gaussian_kernel, color_fix
from .composite import paste_feathered_pixels, paste_temporal_pixels
from .diagnostics import continuity_scan, seam_scan
from .families import Family
from .frame_grid import latent_t_for_frames, plan_temporal_chunks, snap_frames
from .grid import compute_grid, feather_edges, feather_mask, processing_order
from .planning import DEFAULT_SECONDS_PER_UNIT, fmt_seconds
from .sampling import build_guider, flush_vram, free_vram_between_tiles, sample_latent
from .sections import WINDOW_MODES, WindowPlan, choose_windows, trim_last_section
from .stages import save_stage
from .vae_io import VaeTiling, decode_latent, encode_frames, pad_frames_to

SEEDVR2_LATENT_CHANNELS = 16
SEEDVR2_SPATIAL = 8
SEEDVR2_TEMPORAL = 4
SEEDVR2_ALIGN = 16
GIB_PER_MPX_LATENT_FRAME = 0.55          # core: SEEDVR2_CHUNK_GIB_PER_MPX_FRAME
COLOR_MODES = ["wavelet", "lab", "adain", "none"]


def seedvr2_info() -> VideoModelInfo:
    """Geometry of SeedVR2 for the shared helpers: 16-channel latent, 8x spatial, 4n+1 frames (generic 4x temporal grid), 16 px align."""
    return VideoModelInfo(Family.GENERIC, "SeedVR2", "SeedVR2", SEEDVR2_LATENT_CHANNELS, SEEDVR2_SPATIAL, SEEDVR2_TEMPORAL, 2, False, True,
                          "ModelSamplingDiscreteFlow", 1.0, None, "seedvr2")


def resolve_diffusion_model(model):
    """The NaDiT module that carries the fixed text embeddings (positive_conditioning / negative_conditioning buffers)."""
    try:
        dm = model.get_model_object("diffusion_model")
        if dm is not None and hasattr(dm, "positive_conditioning"):
            return dm
    except Exception:
        pass
    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None or not hasattr(dm, "positive_conditioning"):
        raise ValueError("this MODEL is not a SeedVR2 checkpoint (no positive_conditioning buffer): load seedvr2_*.safetensors with UNETLoader")
    return dm


def seedvr2_conditioning(model, latent: torch.Tensor) -> tuple[list, list]:
    """Same construction as core SeedVR2Conditioning: the conditioning latent plus a ones mask (17 channels) under
    the 'condition' key, with the model's fixed positive / negative text embeddings."""
    if latent.ndim != 5 or latent.shape[1] != SEEDVR2_LATENT_CHANNELS:
        raise ValueError(f"SeedVR2 conditioning expects a [B,{SEEDVR2_LATENT_CHANNELS},T,H,W] latent, got {tuple(latent.shape)}")
    dm = resolve_diffusion_model(model)
    v = latent.movedim(1, -1).contiguous()
    mask = v.new_ones(v.shape[:-1] + (1,))
    condition = torch.cat((v, mask), dim=-1).movedim(-1, 1)
    pos = dm.positive_conditioning.unsqueeze(0)
    neg = dm.negative_conditioning.unsqueeze(0)
    return [[pos, {"condition": condition}]], [[neg, {"condition": condition}]]


def gaussian_blur_frames(frames: torch.Tensor, sigma_px: float, batch: int = 8) -> torch.Tensor:
    """Separable Gaussian blur of frames [T,H,W,C] (sigma in pixels, replicate borders). sigma <= 0 returns the input."""
    if sigma_px <= 0:
        return frames
    T, H, W, C = frames.shape
    k = _gaussian_kernel(float(sigma_px), torch.float32).to(frames.device)
    kx = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    pad = k.numel() // 2
    out = torch.empty_like(frames, dtype=torch.float32)
    for t0 in range(0, T, batch):
        f = frames[t0:t0 + batch].to(torch.float32).movedim(-1, 1)
        f = F.pad(f, (pad, pad, pad, pad), mode="replicate")
        f = F.conv2d(f, kx, groups=C)
        f = F.conv2d(f, ky, groups=C)
        out[t0:t0 + batch] = f.movedim(1, -1)
    return out


def pad_to_seedvr2_grid(frames: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Frames [T,H,W,3] -> padded to multiples of 16 px (replicate) and 4n+1 frames (last frame repeated).
    Returns (padded, T, H, W) of the original."""
    T, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    ph = (SEEDVR2_ALIGN - H % SEEDVR2_ALIGN) % SEEDVR2_ALIGN
    pw = (SEEDVR2_ALIGN - W % SEEDVR2_ALIGN) % SEEDVR2_ALIGN
    out = frames.to(torch.float32).clamp(0.0, 1.0)
    if ph or pw:
        out = F.pad(out.movedim(-1, 1), (0, pw, 0, ph), mode="replicate").movedim(1, -1)
    T_valid = snap_frames(T, Family.GENERIC, "up", SEEDVR2_TEMPORAL)
    if T_valid != T:
        out = pad_frames_to(out, T_valid)
    return out.contiguous(), T, H, W


def _core_color_transfer(mode: str, out: torch.Tensor, src: torch.Tensor) -> Optional[torch.Tensor]:
    """lab / adain through core's comfy.ldm.seedvr.color_fix (BCHW, per frame batch). None when core is not available."""
    try:
        from comfy.ldm.seedvr.color_fix import adain_color_transfer, lab_color_transfer  # lazy: ComfyUI >= 0.28
    except Exception:
        return None
    fn = lab_color_transfer if mode == "lab" else adain_color_transfer
    res = torch.empty_like(out, dtype=torch.float32)
    for t0 in range(0, out.shape[0], 4):
        o = out[t0:t0 + 4].to(torch.float32).movedim(-1, 1)
        s = src[t0:t0 + 4].to(torch.float32).movedim(-1, 1)
        try:
            r = fn(o, s, 1.0) if mode == "lab" else fn(o, s)
        except TypeError:
            r = fn(o, s)
        res[t0:t0 + 4] = r.movedim(1, -1)
    return res.clamp_(0.0, 1.0)


def apply_color_correction(mode: str, out: torch.Tensor, src: torch.Tensor, radius: int) -> tuple[torch.Tensor, str]:
    if mode == "none":
        return out, "none"
    if mode in ("lab", "adain"):
        r = _core_color_transfer(mode, out, src)
        if r is not None:
            return r, mode
        mode_used = "wavelet (core colour transfer unavailable)"
    else:
        mode_used = "wavelet"
    return color_fix(out, src, "wavelet", radius), mode_used


def tokens_budget_from_gib(usable_gib: float) -> int:
    """core: 0.55 GiB per megapixel x latent frame. One 16x16 px token of one latent frame = 0.000256 MP."""
    per_token = GIB_PER_MPX_LATENT_FRAME * (SEEDVR2_ALIGN * SEEDVR2_ALIGN) / 1e6
    return max(1, int(max(0.0, usable_gib) / per_token))


@dataclass
class SeedVR2Params:
    pre_blur: float = 1.0                 # Gaussian sigma in px applied to what the model sees (0 = off)
    strength: float = 1.0                 # blend of the restored frames over the source (1 = full SeedVR2)
    denoise: float = 1.0                  # 1.0 = the trained one-step regime (pure noise + condition); lower keeps more of the source
    color_correction: str = "wavelet"
    color_fix_radius: int = 32
    section_frames: int = 33              # 4n+1; ~30 frames is the model's temporal window
    section_overlap: int = 4
    vram_budget_gb: float = 22.0
    reserved_gb: float = 10.0             # weights + staging + torch overhead (core reserves 8.5 for the 3B)
    min_overlap: int = 128
    window_mode: str = WINDOW_MODES[0]
    seed: int = 0
    cfg: float = 1.0
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True
    dry_run: bool = False
    stage_prefix: str = ""
    preview_frames: int = 1               # how many leading frames the blur_preview output shows (blurred as the model sees them)
    preview_only: bool = False            # True: return the blur preview and the untouched frames, run nothing else
    seconds_per_unit: float = 0.05        # s per megapixel x frame of one SeedVR2 step (measured in the report)
    progress_text: object = None
    preview: bool = False


@dataclass
class SeedVR2Result:
    frames: torch.Tensor
    report: str
    sections: int = 0
    windows: int = 0
    window_plan: Optional[WindowPlan] = None
    planned_seconds: float = 0.0
    section_ranges: list = field(default_factory=list)
    blur_preview: Optional[torch.Tensor] = None   # the first preview_frames frames blurred with pre_blur (what the model sees)


def refine_padded_section(model, vae, sampler, padded: torch.Tensor, params, grid, order, seed_base: int, tiling: VaeTiling, show, label: str, eta):
    """One section already on the 16 px / 4n+1 grid: every spatial window is encoded (pre-blurred as the model sees it), restored in one
    Euler step, colour matched to the unblurred crop, blended at `strength` and feather-pasted over the unblurred frames.
    -> (canvas [T,Hp,Wp,3], the colour mode actually used, the units of work done)."""
    model_in = gaussian_blur_frames(padded, params.pre_blur) if params.pre_blur > 0 else padded
    canvas = padded.clone()                                        # unblurred reference, pasted over
    sigmas = torch.tensor([float(params.denoise), 0.0], dtype=torch.float32)
    done: set[int] = set()
    color_used = params.color_correction
    units = 0.0
    n_frames = int(padded.shape[0])
    for wi, ti in enumerate(order):
        tile = grid.tiles[ti]
        show(f"{label} window {wi + 1}/{len(order)} encoding · {eta(units)}")
        crop_in = model_in[:, tile.y0:tile.y1, tile.x0:tile.x1, :].contiguous()
        crop_ref = padded[:, tile.y0:tile.y1, tile.x0:tile.x1, :]
        if params.free_vram_before_vae:
            flush_vram()
        lat = encode_frames(vae, crop_in, tiling).to("cpu", torch.float32)
        pos, neg = seedvr2_conditioning(model, lat)
        guider = build_guider(model, pos, neg, float(params.cfg))
        show(f"{label} window {wi + 1}/{len(order)} SeedVR2 step · {eta(units)}")
        outl = sample_latent(guider, {"samples": lat}, sampler, sigmas, int(seed_base) + tile.index, preview=params.preview)
        del guider
        show(f"{label} window {wi + 1}/{len(order)} decoding · {eta(units)}")
        if params.free_vram_before_vae:
            flush_vram()
        dec = decode_latent(vae, outl, tiling)
        if dec.shape[0] != crop_in.shape[0]:
            dec = pad_frames_to(dec, crop_in.shape[0])[:crop_in.shape[0]]
        dec = dec[:, :crop_in.shape[1], :crop_in.shape[2], :]
        dec, color_used = apply_color_correction(params.color_correction, dec, crop_ref, int(params.color_fix_radius))
        if params.strength < 1.0:
            dec = crop_ref + float(params.strength) * (dec - crop_ref)
        mask = feather_mask(tile.w, tile.h, grid.overlap, feather_edges(grid, tile, done))
        paste_feathered_pixels(canvas, dec, tile.x0, tile.y0, mask)
        done.add(tile.index)
        units += n_frames * (tile.w * tile.h / 1e6)
        del lat, outl, dec
        free_vram_between_tiles()
    return canvas, color_used, units


def run_seedvr2(model, vae, sampler, frames: torch.Tensor, params: SeedVR2Params) -> SeedVR2Result:
    if params.color_correction not in COLOR_MODES:
        raise ValueError(f"color_correction must be one of {COLOR_MODES}")
    if not (0.0 < params.denoise <= 1.0):
        raise ValueError("denoise must be in (0, 1]")
    report: list[str] = []
    t_start = time.perf_counter()
    info = seedvr2_info()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS SeedVR2 Refine] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    frames = frames.to("cpu", torch.float32)[..., :3]
    T, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    n_prev = max(1, min(int(params.preview_frames), T))
    preview = gaussian_blur_frames(frames[:n_prev], params.pre_blur) if params.pre_blur > 0 else frames[:n_prev].clone()
    if params.preview_only:
        say(f"blur preview only: {n_prev} frame(s) of {W}x{H} blurred with sigma {params.pre_blur:g} px (what SeedVR2 would see); nothing else ran")
        show("blur preview only")
        return SeedVR2Result(frames, "\n".join(report), 0, 0, None, 0.0, [], preview)
    resolve_diffusion_model(model)  # fail early with a clear message
    T_valid = snap_frames(T, Family.GENERIC, "up", SEEDVR2_TEMPORAL)
    chunks = plan_temporal_chunks(T_valid, max(5, int(params.section_frames)), int(params.section_overlap), Family.GENERIC, SEEDVR2_TEMPORAL)
    ov_req = chunks[1].overlap_prev if len(chunks) > 1 else 0
    chunks = trim_last_section(chunks, T_valid, ov_req, Family.GENERIC, SEEDVR2_TEMPORAL)
    sec_len = chunks[0].length
    lat_frames = latent_t_for_frames(sec_len, Family.GENERIC, SEEDVR2_TEMPORAL)
    usable = float(params.vram_budget_gb) - float(params.reserved_gb)
    if usable <= 0.0:
        raise ValueError(f"vram_budget_gb {params.vram_budget_gb:g} minus reserved_gb {params.reserved_gb:g} leaves nothing for the activations")
    budget_tokens = tokens_budget_from_gib(usable)
    # windows are laid out on the 16-px padded frame
    Wp = W + (SEEDVR2_ALIGN - W % SEEDVR2_ALIGN) % SEEDVR2_ALIGN
    Hp = H + (SEEDVR2_ALIGN - H % SEEDVR2_ALIGN) % SEEDVR2_ALIGN
    wp = choose_windows(Wp, Hp, info, lat_frames, budget_tokens, int(params.min_overlap), params.window_mode)
    win_gib = wp.tokens * GIB_PER_MPX_LATENT_FRAME * (SEEDVR2_ALIGN * SEEDVR2_ALIGN) / 1e6
    say(f"SeedVR2 same-resolution refine: {W}x{H}, {T} frames" + (f" (padded to {T_valid} on the 4n+1 grid)" if T_valid != T else "") +
        (f", frame padded to {Wp}x{Hp} for the 16 px grid" if (Wp, Hp) != (W, H) else ""))
    say(f"{len(chunks)} section(s) of {sec_len} frames" + (f" (last one {chunks[-1].length})" if len(chunks) > 1 and chunks[-1].length != sec_len else "") +
        (f", overlap {ov_req} frames (previous output primes the overlap, then crossfade)" if len(chunks) > 1 else ""))
    say(f"windows: {wp.describe()} -> ~{win_gib:.1f} GiB of activations per step + {params.reserved_gb:g} GiB reserved, budget {params.vram_budget_gb:g} GiB")
    say(f"pre-blur sigma {params.pre_blur:g} px on the model input" + (" (off)" if params.pre_blur <= 0 else "") +
        f"; one Euler step from sigma {params.denoise:g}" + ("" if params.denoise >= 1.0 else " (below the trained one-step regime: keeps more of the source)") +
        f"; colour correction {params.color_correction}; strength {params.strength:g}")
    fwd = wp.count * len(chunks)
    units = sum(ch.length for ch in chunks) * (wp.win_w * wp.win_h / 1e6) * wp.count
    planned = units * params.seconds_per_unit + 2.0 * (W * H / 1e6) * sum(ch.length for ch in chunks) * params.seconds_per_unit
    say(f"plan: {fwd} one-step forwards ({len(chunks)} sections x {wp.count} windows), {2 * fwd} VAE calls -> ~{fmt_seconds(planned)} at {params.seconds_per_unit:g} s/unit")
    if params.dry_run:
        say("dry run: nothing sampled, the input frames are returned unchanged")
        return SeedVR2Result(frames, "\n".join(report), len(chunks), wp.count, wp, planned, [(c.start, c.end) for c in chunks], preview)
    if params.flush_first:
        before, after = flush_vram()
        say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))

    tiling = VaeTiling(params.tiled_vae)
    out = frames.clone()
    grid = compute_grid(Wp, Hp, wp.win_w, wp.win_h, wp.overlap, 0, SEEDVR2_ALIGN)
    order = processing_order(grid, "chess")
    done_units = 0.0
    color_used = params.color_correction

    def eta(extra: float = 0.0) -> str:
        elapsed = time.perf_counter() - t_start
        done = done_units + extra
        if done <= 0:
            return f"elapsed {fmt_seconds(elapsed)}, ETA ~{fmt_seconds(planned)}"
        return f"elapsed {fmt_seconds(elapsed)}, ETA {fmt_seconds(elapsed / done * max(0.0, units - done))}"

    for k, ch in enumerate(chunks):
        t_sec = time.perf_counter()
        ov = ch.overlap_prev if k > 0 else 0
        src = frames[ch.start:min(ch.end, T)]
        if src.shape[0] < ch.length:
            src = pad_frames_to(src, ch.length)                       # clip end: repeat the last frame
        sec_in = src.clone()
        if ov > 0:
            sec_in[:ov] = out[ch.start:ch.start + ov]                   # prime with the previous output
        padded, _, _, _ = pad_to_seedvr2_grid(sec_in)
        say(f"section {k + 1}/{len(chunks)}: frames {ch.start}-{ch.end}" + (f", {ov} overlap frames primed with the previous output" if ov else ""))
        canvas, color_used, units = refine_padded_section(model, vae, sampler, padded, params, grid, order, int(params.seed) + k * 100000, tiling, show,
                                                          f"section {k + 1}/{len(chunks)}", eta)
        done_units += units
        result = canvas[:ch.length, :H, :W, :]
        n_valid = min(ch.end, T) - ch.start
        if k == 0 or ov == 0:
            out[ch.start:ch.start + n_valid] = result[:n_valid]
        else:
            paste_temporal_pixels(out[:min(ch.end, T)], result[:n_valid], ch.start, ov)
        if params.stage_prefix:
            _, summary = save_stage(f"{params.stage_prefix}_sec{k + 1:02d}", out[ch.start:min(ch.end, T)], None, None, 24.0,
                                    f"SeedVR2 section {k + 1}/{len(chunks)} frames {ch.start}-{min(ch.end, T)}", "fp16")
            say(f"  saved {summary}")
        say(f"  section {k + 1} done in {fmt_seconds(time.perf_counter() - t_sec)} [{eta()}]")
    if color_used != params.color_correction:
        say(f"colour correction actually used: {color_used}")
    _, ctext = continuity_scan(out, frames, 3, [c.start for c in chunks[1:]])
    say(ctext)
    if wp.count > 1:
        mid = int(out.shape[0]) // 2
        say(seam_scan(out[mid], frames[mid]))
    elapsed = time.perf_counter() - t_start
    say(f"done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(planned)}); measured {elapsed / max(1e-9, units):.3f} s per unit (feed this into seconds_per_unit)")
    show(f"done in {fmt_seconds(elapsed)}")
    return SeedVR2Result(out, "\n".join(report), len(chunks), wp.count, wp, planned, [(c.start, c.end) for c in chunks], preview)
