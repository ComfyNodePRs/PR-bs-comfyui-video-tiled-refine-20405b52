# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Tier 1: "Video Tiled Refine (pixel)" - USDU-style per-tile re-sampling of a whole video clip.

Pipeline
  1. source clip -> pixels (VAE decode, tiled) or IMAGE input; pad the frame count to the model grid
  2. pixel upscale to the target canvas (Lanczos or an UPSCALE_MODEL), snapped to the alignment
  3. spatial tile grid with overlap + context padding; optional temporal chunks (grid-valid lengths)
  4. per tile: crop the CURRENT canvas (already-refined neighbours give context) -> VAE encode ->
     sample with the video model at start_sigma (audio stream locked for H3) -> VAE decode ->
     feathered in-place paste (only against already pasted neighbours, so the blend is order-consistent)
  5. optional seam-fix pass (half-tile / intersections / band-pass) at its own start sigma
  6. temporal chunks are crossfaded over their overlap; audio is re-joined (H3)
The refined latent is composited in latent space with the same feathers when it can be (single
chunk, or LTX chunks whose latent grids line up); otherwise the final pixels are re-encoded.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .adapters import COND_MODES, CondTiler, TileRegion, VideoModelInfo, audio_slice_for_frames, detect
from .colorfix import COLOR_FIX_MODES, color_fix
from .composite import paste_feathered_latent, paste_feathered_pixels, paste_temporal_latent, paste_temporal_pixels
from .families import Family
from .frame_grid import (chunk_starts_are_block_aligned, h3_audio_t, latent_index_for_frame, latent_overlap_for_frames,
                         latent_t_for_frames, plan_temporal_chunks, snap_frames)
from .grid import TileGrid, compute_grid, feather_edges, feather_mask, processing_order, snap_round
from .nested import audio_of, av_noise_mask, is_nested, make_nested, split_latent, video_of
from .planning import fmt_seconds, tier1_units
from .sampling import (build_guider, free_vram_between_tiles, guider_with_conds, has_lora, is_compiled, sample_latent, vram_budget_note,
                       weights_placement)
from .seam_fix import SEAM_FIX_MODES, seam_fix_jobs
from .sigmas import describe_schedule, resolve_refine_sigmas, start_sigma_from_denoise
from .vae_io import VaeTiling, decode_latent, encode_frames, pad_frames_to, resize_frames, upscale_frames

log = logging.getLogger("BS_Video_Tiled_Refine")

LATENT_OUTPUT_MODES = ["auto", "encode", "none"]
MODE_TYPES = ["linear", "chess"]
UPSCALE_METHODS = ["lanczos", "bicubic", "bilinear", "bislerp", "nearest-exact"]


@dataclass
class RefineParams:
    upscale_by: float = 1.9
    width: int = 0                      # exact target size in pixels (both > 0 override upscale_by)
    height: int = 0
    tile_width: int = 768
    tile_height: int = 768
    tile_overlap: int = 96
    mask_blur: int = 0                  # feather ramp in px; 0 = the whole overlap (recommended)
    tile_padding: int = 32
    start_sigma: float = 0.5
    refine_steps: int = 0               # 0 = truncate the incoming sigmas; > 0 = build this many steps from start_sigma
    cfg: float = 1.0
    seam_fix_mode: str = "none"
    seam_fix_start_sigma: float = 0.0   # 0 = same as start_sigma
    seam_fix_band_width: int = 64
    mode_type: str = "linear"
    seed: int = 0
    temporal_frames: int = 0            # 0 = whole clip
    temporal_overlap: int = 0
    cond_mode: str = "rescale"
    audio_denoise: float = 0.0
    tiled_vae: bool = True
    vae_tile_size: int = 512
    vae_overlap: int = 64
    vae_temporal_size: int = 64
    vae_temporal_overlap: int = 8
    decode_tiles: bool = True
    latent_output: str = "auto"
    upscale_method: str = "lanczos"
    preview: bool = True
    progress_text: object = None        # optional callable(str) shown on the node while running
    progress_prefix: str = ""           # e.g. "pass 2/3 " when driven by a Video Refine Phase
    scheduler: str = "model_curve"      # schedule shape for refine_steps (model_curve or a ComfyUI scheduler name)
    denoise: float = 0.0                # > 0: KSampler-style denoise fraction, converted to start_sigma on the model curve
    color_fix: str = "wavelet"          # per-tile colour / exposure fix against the source crop: wavelet | mean_std | none
    color_fix_radius: int = 32          # low-pass radius (px) of the wavelet fix
    debug_dir: str = ""                 # when set: PNG of the middle frame of every tile of chunk 1 (crop / raw / fixed) goes there


class _Progress:
    def __init__(self, total: int):
        self.total = max(1, int(total))
        self.value = 0
        try:
            import comfy.utils  # lazy
            self.bar = comfy.utils.ProgressBar(self.total)
        except Exception:
            self.bar = None

    def step(self, n: int = 1) -> None:
        self.value = min(self.total, self.value + n)
        if self.bar is not None:
            self.bar.update_absolute(self.value, self.total)


class VideoTiledRefiner:
    def __init__(self, model, vae, positive, negative, sampler, sigmas, params: RefineParams,
                 image=None, latent=None, upscale_model=None, custom_guider=None, model_family: str = "auto"):
        if image is None and latent is None:
            raise ValueError("connect either an image (frames) or a latent (source clip)")
        self.model, self.vae = model, vae
        self.positive, self.negative = positive, negative
        self.sampler, self.sigmas_in = sampler, sigmas
        self.p = params
        self.image, self.latent = image, latent
        self.upscale_model, self.custom_guider = upscale_model, custom_guider
        self.info: VideoModelInfo = detect(model, vae, latent, model_family)
        self.tiling = VaeTiling(params.tiled_vae, params.vae_tile_size, params.vae_overlap, params.vae_temporal_size, params.vae_temporal_overlap)
        if params.cond_mode not in COND_MODES:
            raise ValueError(f"cond_mode must be one of {COND_MODES}")
        if params.seam_fix_mode not in SEAM_FIX_MODES:
            raise ValueError(f"seam_fix_mode must be one of {SEAM_FIX_MODES}")
        if params.color_fix not in COLOR_FIX_MODES:
            raise ValueError(f"color_fix must be one of {COLOR_FIX_MODES}")
        self.report: list[str] = []
        self.show = None            # progress-text callback, set by run()
        self._dbg_tile: Optional[int] = None   # tile index for the debug dump (None = seam job / disabled)
        self.compiled = False
        self.phase = {"t": 0.0, "first_done": False, "step_t": 0.0, "last_step": ""}

    # ------------------------------------------------------------------ helpers
    def _model_sampling(self):
        patcher = self.custom_guider.model_patcher if (self.custom_guider is not None and hasattr(self.custom_guider, "model_patcher")) else self.model
        try:
            return patcher.get_model_object("model_sampling")
        except Exception:
            return getattr(getattr(patcher, "model", None), "model_sampling", None)

    def _log(self, msg: str) -> None:
        log.info("[BS Video Tiled Refine] %s", msg)
        self.report.append(msg)

    def _source_frames(self) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """-> (frames [T,H,W,3] cpu float32, source video latent or None, source audio latent or None)."""
        if self.latent is not None:
            video_l, audio_l = split_latent(self.latent)
            samples = video_l["samples"]
            samples = self._strip_ltx_guides(samples)
            audio = audio_l["samples"] if audio_l is not None else None
            frames = decode_latent(self.vae, samples, self.tiling)
            self._log(f"decoded source latent {tuple(samples.shape)} -> {tuple(frames.shape)} frames")
            return frames, samples, audio
        # own copy: the canvas is composited IN PLACE, and at x1.0 the upscale returns its input, which would otherwise
        # overwrite the IMAGE tensor ComfyUI keeps cached for the upstream node (the next run would start from refined frames)
        frames = self.image.to(device="cpu", dtype=torch.float32)[..., :3].clone()
        return frames, None, None

    def _strip_ltx_guides(self, samples: torch.Tensor) -> torch.Tensor:
        """LTX guide frames are appended along T with `keyframe_idxs` in the conditioning; drop them."""
        if self.info.family != Family.LTX:
            return samples
        kf = None
        for item in self.positive:
            d = item if isinstance(item, dict) else item[1]
            if d.get("keyframe_idxs", None) is not None:
                kf = d["keyframe_idxs"]
                break
        if kf is None:
            return samples
        try:
            n = int(torch.unique(kf[:, 0, :, 0]).shape[0])
        except Exception:
            return samples
        if 0 < n < samples.shape[2]:
            self._log(f"LTX: stripped {n} guide latent frames from the source before decoding")
            return samples[:, :, :-n]
        return samples

    def _audio_for(self, audio: Optional[torch.Tensor], f0: int, f1: int, total: int) -> Optional[torch.Tensor]:
        if audio is None:
            return None
        if self.info.family != Family.H3:
            if f0 == 0 and f1 == total:
                return audio
            # LTX-2 style audio latent [B, C, T_a, F]: slice the time axis in proportion to the frame window
            ta = audio.shape[2]
            a0, a1 = int(round(f0 / total * ta)), int(round(f1 / total * ta))
            return audio[:, :, a0:max(a0 + 1, a1)]
        if f0 == 0 and f1 == total:
            want = h3_audio_t(total)
        else:
            want = h3_audio_t(f1 - f0)
            audio = audio_slice_for_frames(audio, f0, f1, total)
        cur = audio.shape[-1]
        if cur < want:
            audio = F.pad(audio, (0, want - cur))
        elif cur > want:
            audio = audio[..., :want]
        return audio

    def _make_rebuild_fn(self, canvas_w: int, canvas_h: int):
        vae, tiling, method = self.vae, self.tiling, self.p.upscale_method

        def rebuild(kf_latent: torch.Tensor, region: TileRegion) -> torch.Tensor:
            frames = decode_latent(vae, kf_latent, tiling)
            frames = resize_frames(frames, canvas_w, canvas_h, method)
            crop = frames[:, region.y0:region.y1, region.x0:region.x1, :].contiguous()
            return encode_frames(vae, crop, tiling)
        return rebuild

    def _debug_dump(self, tile_index: int, crop, raw, fixed) -> None:
        """PNG of the middle frame of one tile: what went in (crop), what the model + VAE gave (raw), what was pasted (fixed)."""
        import os
        try:
            import numpy as np
            from PIL import Image
            os.makedirs(self.p.debug_dir, exist_ok=True)
            for name, t in (("1_crop_in", crop), ("2_raw_out", raw), ("3_fixed_out", fixed)):
                if t is None:
                    continue
                f = t[int(t.shape[0]) // 2].detach().to("cpu", torch.float32).clamp(0.0, 1.0)
                arr = (f.numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(self.p.debug_dir, f"tile{tile_index + 1:02d}_{name}.png"))
            if raw is not None and crop is not None:
                d = (raw[int(raw.shape[0]) // 2].float() - crop[int(crop.shape[0]) // 2].float()).abs().mean(dim=-1)
                arr = (d.clamp(0.0, 0.25).numpy() * 4.0 * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(self.p.debug_dir, f"tile{tile_index + 1:02d}_4_diff_x4.png"))
        except Exception as e:  # never break a run for a debug picture
            log.warning("[BS Video Tiled Refine] debug dump failed: %s", e)

    # ------------------------------------------------------------------ core per-region sampling
    def _sample_region(self, chunk_canvas: torch.Tensor, x0: int, y0: int, x1: int, y1: int, frames_window,
                       audio: Optional[torch.Tensor], sigmas: torch.Tensor, seed: int, on_step):
        """Encode the crop of the current canvas, sample it, decode. -> (pixels|None, video latent, audio latent|None)."""
        crop = chunk_canvas[:, y0:y1, x0:x1, :].contiguous()
        if self.show is not None:
            self.show(phase=f"encoding tile {crop.shape[2]}x{crop.shape[1]} x{crop.shape[0]} frames")
        lat = encode_frames(self.vae, crop, self.tiling)
        if self.info.is_av and audio is not None:
            samples = make_nested([lat, audio])
            latent = {"samples": samples, "noise_mask": av_noise_mask(lat, audio, None, self.p.audio_denoise)}
        else:
            latent = {"samples": lat}
        region = TileRegion(x0, y0, x1, y1, frames_window)
        guider = guider_with_conds(self.guider, lambda c: self.tiler.tile_cond(c, region, self.p.cond_mode))
        if self.show is not None:
            self.phase["step_t"] = time.perf_counter()
            if self.compiled and not self.phase["first_done"]:
                waiting = "loading weights + compiling, step 1 can take minutes"
            elif not self.phase["first_done"]:
                waiting = "loading weights, step 1"
            else:
                waiting = "step 1"
            self.show(phase=f"sampling: {waiting}")
        out = sample_latent(guider, latent, self.sampler, sigmas, seed, preview=self.p.preview, on_step=on_step)
        out_v, out_a = video_of(out), audio_of(out)
        del guider, latent
        if self.show is not None and self.p.decode_tiles:
            self.show(phase="decoding tile")
        pixels = decode_latent(self.vae, out_v, self.tiling) if self.p.decode_tiles else None
        raw = pixels
        if pixels is not None and self.p.color_fix != "none":
            if self.show is not None:
                self.show(phase=f"colour fix ({self.p.color_fix})")
            pixels = color_fix(pixels, crop, self.p.color_fix, self.p.color_fix_radius)
        if self.p.debug_dir and self._dbg_tile is not None:
            self._debug_dump(self._dbg_tile, crop, raw, pixels if pixels is not raw else None)
        if self.show is not None:
            self.show(phase="pasting tile")
        if pixels is not None and pixels.shape[0] != crop.shape[0]:
            # a VAE that decodes a different frame count (should not happen on grid-valid clips): fit it
            pixels = pad_frames_to(pixels, crop.shape[0])[:crop.shape[0]]
        free_vram_between_tiles()
        return pixels, out_v.to("cpu", torch.float32), (out_a.to("cpu", torch.float32) if out_a is not None else None)

    # ------------------------------------------------------------------ run
    def run(self) -> tuple[torch.Tensor, dict, str]:
        p, info = self.p, self.info
        self._log(info.describe())
        fam, s, align = info.family, info.spatial, info.align_px

        frames, src_video_latent, src_audio = self._source_frames()
        T, H0, W0 = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        T_valid = snap_frames(T, fam, "up", info.temporal)
        if T_valid != T:
            self._log(f"padding {T} frames to the model grid: {T_valid} (last frame repeated; output is trimmed back)")
            frames = pad_frames_to(frames, T_valid)
        if info.is_av and src_audio is None and fam == Family.H3:
            self._log("no audio latent in the source (IMAGE input): sampling with a silent locked audio track")
            src_audio = torch.zeros((1, 32, 2, h3_audio_t(T_valid)), dtype=torch.float32)

        if p.width > 0 and p.height > 0:
            W2 = max(align, snap_round(p.width, align))
            H2 = max(align, snap_round(p.height, align))
            self._log(f"canvas {W0}x{H0} -> {W2}x{H2} (requested {p.width}x{p.height}, aligned to {align}px), {T_valid} frames")
        else:
            W2 = max(align, snap_round(W0 * p.upscale_by, align))
            H2 = max(align, snap_round(H0 * p.upscale_by, align))
            self._log(f"canvas {W0}x{H0} x{p.upscale_by:.3f} -> {W2}x{H2} (aligned to {align}px), {T_valid} frames")
        canvas = upscale_frames(frames, W2, H2, self.upscale_model, p.upscale_method)
        del frames

        grid = compute_grid(W2, H2, p.tile_width, p.tile_height, p.tile_overlap, p.tile_padding, align)
        self._log(grid.summary())
        order = processing_order(grid, p.mode_type)
        seam_mode = p.seam_fix_mode if p.decode_tiles else "none"
        if seam_mode != p.seam_fix_mode:
            self._log("decode_tiles is off: seam-fix disabled (it needs refined pixels on the canvas)")
        seam_jobs = seam_fix_jobs(grid, seam_mode, p.seam_fix_band_width)
        chunks = plan_temporal_chunks(T_valid, p.temporal_frames, p.temporal_overlap, fam, info.temporal)
        if len(chunks) > 1:
            self._log(f"{len(chunks)} temporal chunks of {chunks[0].length} frames, overlap {chunks[1].overlap_prev} frames")

        self.guider = self.custom_guider if self.custom_guider is not None else build_guider(self.model, self.positive, self.negative, p.cfg)
        ms = self._model_sampling()
        start_sigma = p.start_sigma
        if p.denoise > 0:
            start_sigma = start_sigma_from_denoise(ms, p.denoise)
            self._log(f"denoise {p.denoise:g} on this model's curve = start_sigma {start_sigma:.4f}")
        main_sigmas = resolve_refine_sigmas(self.sigmas_in, start_sigma, info.is_const, model_sampling=ms, refine_steps=p.refine_steps, scheduler=p.scheduler,
                                            from_denoise=p.denoise > 0)
        seam_sigmas = resolve_refine_sigmas(self.sigmas_in, p.seam_fix_start_sigma if p.seam_fix_start_sigma > 0 else start_sigma, info.is_const,
                                            model_sampling=ms, refine_steps=p.refine_steps, scheduler=p.scheduler, from_denoise=p.denoise > 0) if seam_jobs else main_sigmas
        how = f"{p.refine_steps} steps built on the {p.scheduler} schedule" if p.refine_steps > 0 else "incoming schedule cut at start_sigma"
        self._log(f"refine schedule ({how}): {describe_schedule(main_sigmas)}" + (f"; seam-fix schedule: {describe_schedule(seam_sigmas)}" if seam_jobs else ""))
        if p.refine_steps > 0 and not p.scheduler.startswith("distilled") and has_lora(self.model):
            evals = [float(x) for x in main_sigmas[:-1]]
            try:
                grid_low = float(ms.percent_to_sigma(1.0 - 1.0 / 8))
            except Exception:
                grid_low = 0.0
            low = [x for x in evals if x < grid_low - 1e-6]
            if low:
                msg = (f"a LoRA is applied and {len(low)} of {len(evals)} model evaluations fall below sigma {grid_low:.3f}, the lowest point of an "
                       f"8-step distillation grid on this model. A few-step (turbo / lightning) LoRA is never trained there and answers with "
                       f"structured garbage that the VAE decodes as a fine woven / grainy texture. Use scheduler distilled_8 (steps = grid "
                       f"points from the end: 2 = [{float(ms.percent_to_sigma(0.75)):.3f}, {grid_low:.3f}, 0]) or a plain (non-distilled) model")
                log.warning("[BS Video Tiled Refine] %s", msg)
                self.report.append("WARNING: " + msg)

        self.tiler = CondTiler(info, W2, H2, rebuild_fn=self._make_rebuild_fn(W2, H2))

        n_main_steps = int(main_sigmas.numel() - 1)
        n_seam_steps = int(seam_sigmas.numel() - 1)
        progress = _Progress(len(chunks) * (len(order) * n_main_steps + len(seam_jobs) * n_seam_steps))
        total_jobs = len(chunks) * (len(order) + len(seam_jobs))
        t_start = time.perf_counter()
        state = {"done": 0, "units": 0.0, "label": ""}

        def eta_text() -> str:
            elapsed = time.perf_counter() - t_start
            if state["done"] == 0:
                return f"elapsed {fmt_seconds(elapsed)}"
            per_job = elapsed / state["done"]
            return f"elapsed {fmt_seconds(elapsed)}, ETA {fmt_seconds(per_job * (total_jobs - state['done']))}"

        def show(step: int | None = None, total: int | None = None, phase: str = "") -> None:
            if p.progress_text is None:
                return
            txt = f"{p.progress_prefix}{state['label']} (job {state['done'] + 1}/{total_jobs})"
            if step is not None:
                txt += f" step {step + 1}/{total}"
            elif phase:
                txt += f" {phase}"
            if self.phase["last_step"]:
                txt += f" [{self.phase['last_step']}]"
            try:
                p.progress_text(txt + " · " + eta_text())
            except Exception:
                pass

        def on_step(step, total):
            progress.step(1)
            now = time.perf_counter()
            took = now - self.phase["step_t"]
            self.phase["step_t"] = now
            if step == 0 and not self.phase["first_done"]:
                self.phase["first_done"] = True
                extra = " incl. torch.compile" if self.compiled else ""
                self.phase["last_step"] = f"first step {fmt_seconds(took)}{extra}"
                self._log(f"first step took {fmt_seconds(took)}{extra}; " + (weights_placement(patcher) or "weights placement unknown"))
            else:
                self.phase["last_step"] = f"step {fmt_seconds(took)}"
            if step + 1 < total:
                show(step + 1, total)   # the step that is now running
            else:
                show(phase="decoding tile")
        self.show = show
        self._log(f"{len(order)} tiles + {len(seam_jobs)} seam-fix regions per chunk, {len(chunks)} chunk(s): {total_jobs} samplings in total")
        patcher = self.custom_guider.model_patcher if (self.custom_guider is not None and hasattr(self.custom_guider, "model_patcher")) else self.model
        self.compiled = is_compiled(patcher)
        if grid.tiles:
            t0_ = grid.tiles[order[0]]
            note = vram_budget_note(patcher, [1, info.latent_channels, latent_t_for_frames(chunks[0].length, fam, info.temporal), t0_.ch // s, t0_.cw // s],
                                    label=info.model_class or info.family.value)
            if note:
                (log.warning if ("streams from" in note or "0 MB left" in note) else log.info)("[BS Video Tiled Refine] %s", note)
                self.report.append(note)
        if p.debug_dir:
            self._log(f"debug: the middle frame of every tile of chunk 1 is written to {p.debug_dir} (crop in / raw out / fixed out / diff)")
        if self.compiled:
            self._log("torch.compile is active on this model: the FIRST step of the first tile compiles the graph (several minutes, GPU busy, "
                      "no progress); every later tile of the same size reuses it. A different tile / chunk size recompiles")
        self.phase = {"t": time.perf_counter(), "first_done": False, "step_t": 0.0, "last_step": ""}

        ramp = grid.overlap if int(p.mask_blur) <= 0 else min(int(p.mask_blur), grid.overlap)
        self._log(f"tile blend: feather ramp {ramp} px over a {grid.overlap} px overlap ({'whole overlap' if ramp == grid.overlap else 'mask_blur'}), "
                  f"colour fix {p.color_fix}" + (f" radius {p.color_fix_radius} px" if p.color_fix == 'wavelet' else "") +
                  " (low frequencies of every tile come from the source crop: no exposure steps at the seams)" if p.color_fix != "none" else
                  f"tile blend: feather ramp {ramp} px over a {grid.overlap} px overlap, colour fix off")
        latent_canvas: Optional[torch.Tensor] = None
        latent_ok = p.latent_output != "none" and (len(chunks) == 1 or chunk_starts_are_block_aligned(chunks, fam, info.temporal))
        if p.latent_output != "none" and not latent_ok:
            self._log("temporal chunks are not block aligned (temporal_overlap 0): the latent output will be re-encoded from pixels")
        audio_out = src_audio
        job_no = 0

        for chunk in chunks:
            f0, f1 = chunk.start, chunk.end
            frames_window = (f0, f1) if len(chunks) > 1 else None
            chunk_canvas = canvas[f0:f1].clone()
            audio = self._audio_for(src_audio, f0, f1, T_valid)
            chunk_latent: Optional[torch.Tensor] = None
            done: set[int] = set()

            for ti in order:
                tile = grid.tiles[ti]
                seed = int(p.seed) + chunk.index * 10000 + tile.index
                state["label"] = f"chunk {chunk.index + 1}/{len(chunks)} tile {tile.index + 1}/{len(order)}"
                self._log(f"chunk {chunk.index + 1}/{len(chunks)} tile {tile.index + 1}/{len(order)} (row {tile.row}, col {tile.col}) "
                          f"crop {tile.cw}x{tile.ch} at ({tile.cx0},{tile.cy0}) seed {seed} [job {state['done'] + 1}/{total_jobs}, {eta_text()}]")
                show()
                self._dbg_tile = tile.index if chunk.index == 0 else None
                pixels, lat, a_out = self._sample_region(chunk_canvas, tile.cx0, tile.cy0, tile.cx1, tile.cy1, frames_window, audio,
                                                         main_sigmas, seed, on_step)
                self._dbg_tile = None
                state["done"] += 1
                state["units"] += tier1_units(tile.cw, tile.ch, chunk.length, n_main_steps)
                edges = feather_edges(grid, tile, done)
                mask = feather_mask(tile.w, tile.h, ramp, edges)
                if pixels is not None:
                    paste_feathered_pixels(chunk_canvas, pixels[:, tile.oy:tile.oy + tile.h, tile.ox:tile.ox + tile.w, :], tile.x0, tile.y0, mask)
                if latent_ok:
                    if chunk_latent is None:
                        chunk_latent = torch.zeros((1, lat.shape[1], lat.shape[2], H2 // s, W2 // s), dtype=torch.float32)
                    lat_tile = lat[:, :, :, tile.oy // s:(tile.oy + tile.h) // s, tile.ox // s:(tile.ox + tile.w) // s]
                    mask_l = F.interpolate(mask[None, None], size=(tile.h // s, tile.w // s), mode="area")[0, 0]
                    paste_feathered_latent(chunk_latent, lat_tile, tile.x0 // s, tile.y0 // s, mask_l)
                if a_out is not None and p.audio_denoise > 0:
                    audio_out = a_out
                done.add(tile.index)
                job_no += 1

            for job in seam_jobs:
                seed = int(p.seed) + chunk.index * 10000 + 5000 + job.index
                cx0, cy0 = max(0, job.x0 - grid.padding), max(0, job.y0 - grid.padding)
                cx1, cy1 = min(W2, job.x1 + grid.padding), min(H2, job.y1 + grid.padding)
                state["label"] = f"chunk {chunk.index + 1}/{len(chunks)} seam {job.index + 1}/{len(seam_jobs)}"
                self._log(f"chunk {chunk.index + 1}/{len(chunks)} seam-fix {job.kind} {job.index + 1}/{len(seam_jobs)} at ({job.x0},{job.y0}) seed {seed} "
                          f"[job {state['done'] + 1}/{total_jobs}, {eta_text()}]")
                show()
                pixels, lat, _ = self._sample_region(chunk_canvas, cx0, cy0, cx1, cy1, frames_window, audio, seam_sigmas, seed, on_step)
                state["done"] += 1
                state["units"] += tier1_units(cx1 - cx0, cy1 - cy0, chunk.length, n_seam_steps)
                ox, oy = job.x0 - cx0, job.y0 - cy0
                paste_feathered_pixels(chunk_canvas, pixels[:, oy:oy + job.h, ox:ox + job.w, :], job.x0, job.y0, job.mask)
                if latent_ok and chunk_latent is not None:
                    lat_tile = lat[:, :, :, oy // s:(oy + job.h) // s, ox // s:(ox + job.w) // s]
                    mask_l = F.interpolate(job.mask[None, None], size=(job.h // s, job.w // s), mode="area")[0, 0]
                    paste_feathered_latent(chunk_latent, lat_tile, job.x0 // s, job.y0 // s, mask_l)

            paste_temporal_pixels(canvas, chunk_canvas, f0, chunk.overlap_prev)
            if latent_ok and chunk_latent is not None:
                if latent_canvas is None:
                    if len(chunks) == 1:
                        latent_canvas = chunk_latent
                    else:
                        total_lat = latent_t_for_frames(T_valid, fam, info.temporal)
                        latent_canvas = torch.zeros((1, chunk_latent.shape[1], total_lat, H2 // s, W2 // s), dtype=torch.float32)
                if len(chunks) > 1:
                    t0 = latent_index_for_frame(f0, fam, info.temporal)
                    ov_l = latent_overlap_for_frames(chunk.overlap_prev, fam, info.temporal)
                    paste_temporal_latent(latent_canvas, chunk_latent, t0, ov_l)
            del chunk_canvas

        out_frames = canvas[:T].contiguous()
        latent_dict = self._latent_output(latent_canvas, canvas, T_valid, audio_out, W2, H2, s)
        elapsed = time.perf_counter() - t_start
        self.seconds_per_unit = (elapsed / state["units"]) if state["units"] > 0 else float("nan")
        self._log(f"done: {total_jobs} samplings in {fmt_seconds(elapsed)}; measured {self.seconds_per_unit:.3f} s per unit "
                  f"(feed this into seconds_per_unit for a calibrated ETA)")
        if p.progress_text is not None:
            try:
                p.progress_text(f"{p.progress_prefix}done in {fmt_seconds(elapsed)}")
            except Exception:
                pass
        summary = "\n".join(self.report)
        return out_frames, latent_dict, summary

    def _latent_output(self, latent_canvas, canvas, T_valid, audio_out, W2, H2, s) -> dict:
        p, info = self.p, self.info
        mode = p.latent_output
        if mode == "none" or (mode == "auto" and latent_canvas is None and not p.decode_tiles):
            t_lat = 1
            video = torch.zeros((1, info.latent_channels, t_lat, H2 // s, W2 // s), dtype=torch.float32)
            self._log("latent output: none (placeholder zeros)")
        elif mode == "auto" and latent_canvas is not None:
            video = latent_canvas
            self._log(f"latent output: composited in latent space {tuple(video.shape)}")
        else:
            self._log("latent output: re-encoding the final frames (temporal chunks on H3 cannot be merged in latent space)")
            video = encode_frames(self.vae, canvas[:T_valid], self.tiling).to("cpu", torch.float32)
        if info.is_av and audio_out is not None:
            return {"samples": make_nested([video, audio_out])}
        return {"samples": video}
