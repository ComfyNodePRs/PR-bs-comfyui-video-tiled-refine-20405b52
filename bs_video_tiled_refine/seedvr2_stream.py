# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""SeedVR2 Refine from a FILE: the same-resolution clean-up of a video of ANY length in streaming, section by section.

The in-memory SeedVR2 node keeps the whole clip (and its result) as float32 IMAGE tensors: a minute of 2K is more RAM
than a workstation has. Here the source is decoded from its file (or handed over as frames) one 4n+1 section at a
time, every section is restored by the one-step SeedVR2 recipe of `seedvr2.py` (pre-blur, spatial windows by the
VRAM budget, colour match, strength blend) and the result is encoded into the output file as it comes. Consecutive
sections share `section_overlap` frames: the previous section's OUTPUT primes them in the next section's input and
the two outputs are crossfaded over them, exactly as the in-memory node does; only the overlap is held back between
sections. The source's soundtrack is copied in (a file) or encoded from the AUDIO input (frames).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import torch

from .bridge import _mad, _motion
from .composite import crossfade_weights
from .families import Family
from .frame_grid import H3_FPS, latent_t_for_frames, snap_frames
from .grid import compute_grid, processing_order
from .planning import fmt_seconds
from .preview import PREVIEW_MODES, PREVIEW_OFF
from .sampling import flush_vram, free_vram_between_tiles
from .sections import WINDOW_MODES, WindowPlan, choose_windows
from .seedvr2 import (COLOR_MODES, GIB_PER_MPX_LATENT_FRAME, SEEDVR2_ALIGN, SEEDVR2_TEMPORAL, pad_to_seedvr2_grid, refine_padded_section,
                      resolve_diffusion_model, seedvr2_info, tokens_budget_from_gib)
from .stream import CODEC_CHOICES, CODECS, FrameReader, FrameWriter, StreamResult, TensorFrameReader
from .vae_io import VaeTiling


@dataclass
class SeedVR2StreamParams:
    pre_blur: float = 1.0
    strength: float = 1.0
    denoise: float = 1.0
    color_correction: str = "wavelet"
    color_fix_radius: int = 32
    section_frames: int = 33              # 4n+1; ~30 frames is the model's temporal window
    section_overlap: int = 4
    vram_budget_gb: float = 22.0
    reserved_gb: float = 10.0
    min_overlap: int = 128
    window_mode: str = WINDOW_MODES[0]
    seed: int = 0
    cfg: float = 1.0
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True
    dry_run: bool = False
    output_path: str = ""
    codec: str = "h264"
    crf: int = 16
    keep_audio: bool = True
    live_preview: str = PREVIEW_MODES[0]
    max_sections: int = 0
    seconds_per_unit: float = 0.05
    progress_text: object = None
    preview_sink: object = None
    preview: bool = False


def run_seedvr2_stream(model, vae, sampler, source: str, params: SeedVR2StreamParams, start_time: float = 0.0, duration: float = 0.0,
                       frames: Optional[torch.Tensor] = None, audio: Optional[dict] = None) -> StreamResult:
    if params.color_correction not in COLOR_MODES:
        raise ValueError(f"color_correction must be one of {COLOR_MODES}")
    if not (0.0 < params.denoise <= 1.0):
        raise ValueError("denoise must be in (0, 1]")
    if params.codec not in CODECS:
        raise ValueError(f"codec must be one of {CODEC_CHOICES}")
    if params.live_preview not in PREVIEW_MODES:
        raise ValueError(f"live_preview must be one of {PREVIEW_MODES}")
    if frames is None and not os.path.isfile(source):
        raise ValueError(f"video file not found: {source}")
    if not params.output_path:
        raise ValueError("output_path is empty")
    resolve_diffusion_model(model)  # fail early with a clear message
    report: list[str] = []
    t_start = time.perf_counter()
    info = seedvr2_info()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS SeedVR2 Refine (file)] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    reader = TensorFrameReader(frames, H3_FPS) if frames is not None else FrameReader(source, start_time, duration)
    try:
        fps, W, H = reader.fps, reader.width, reader.height
        say(f"source: {'the frames input' if frames is not None else os.path.basename(source)}, {W}x{H} at {fps:g} fps" +
            (f", {'' if frames is not None else '~'}{reader.total_estimate} frames ({reader.total_estimate / fps:.1f} s)" if reader.total_estimate else ", length unknown until the end") +
            (f", trimmed from {start_time:g} s" + (f" for {duration:g} s" if duration else "") if (start_time or duration) else "") +
            "; SeedVR2 keeps the resolution")
        sec = snap_frames(max(5, int(params.section_frames)), Family.GENERIC, "up", SEEDVR2_TEMPORAL)
        ov = int(max(0, min(int(params.section_overlap), sec - 1)))
        new_per = sec - ov
        lat_frames = latent_t_for_frames(sec, Family.GENERIC, SEEDVR2_TEMPORAL)
        n_est = (1 + max(0, math.ceil((reader.total_estimate - sec) / new_per))) if reader.total_estimate else None
        usable = float(params.vram_budget_gb) - float(params.reserved_gb)
        if usable <= 0.0:
            raise ValueError(f"vram_budget_gb {params.vram_budget_gb:g} minus reserved_gb {params.reserved_gb:g} leaves nothing for the activations")
        budget_tokens = tokens_budget_from_gib(usable)
        Wp = W + (SEEDVR2_ALIGN - W % SEEDVR2_ALIGN) % SEEDVR2_ALIGN
        Hp = H + (SEEDVR2_ALIGN - H % SEEDVR2_ALIGN) % SEEDVR2_ALIGN
        wp: WindowPlan = choose_windows(Wp, Hp, info, lat_frames, budget_tokens, int(params.min_overlap), params.window_mode)
        win_gib = wp.tokens * GIB_PER_MPX_LATENT_FRAME * (SEEDVR2_ALIGN * SEEDVR2_ALIGN) / 1e6
        say(f"sections of {sec} frames ({lat_frames} latent frames): the first one whole, then {ov} overlap frames primed with the previous section's "
            f"OUTPUT and crossfaded + {new_per} new frames each" + (f"; ~{n_est} section(s) for this source" if n_est else "") +
            (f"; stopping after {int(params.max_sections)} section(s) (max_sections)" if params.max_sections else "") +
            (f"; frame padded to {Wp}x{Hp} for the 16 px grid" if (Wp, Hp) != (W, H) else ""))
        say(f"windows: {wp.describe()} -> ~{win_gib:.1f} GiB of activations per step + {params.reserved_gb:g} GiB reserved, budget {params.vram_budget_gb:g} GiB")
        say(f"pre-blur sigma {params.pre_blur:g} px on the model input" + (" (off)" if params.pre_blur <= 0 else "") +
            f"; one Euler step from sigma {params.denoise:g}" + ("" if params.denoise >= 1.0 else " (below the trained one-step regime: keeps more of the source)") +
            f"; colour correction {params.color_correction}; strength {params.strength:g}")
        per_section = sec * (wp.win_w * wp.win_h / 1e6) * wp.count + 2.0 * (W * H / 1e6) * sec
        planned = per_section * (n_est or 1) * params.seconds_per_unit
        say(f"plan per section: {wp.count} one-step forward(s) + {2 * wp.count} VAE calls -> ~{fmt_seconds(per_section * params.seconds_per_unit)}" +
            (f"; ~{fmt_seconds(planned)} for ~{n_est} sections" if n_est else "") + f" at {params.seconds_per_unit:g} s/unit")
        say(f"output: {params.output_path} ({params.codec}, crf {int(params.crf)})" +
            ("; the AUDIO input is encoded in" if (params.keep_audio and frames is not None and audio is not None) else
             "; the source's audio is copied in" if (params.keep_audio and frames is None) else ""))
        if params.dry_run:
            say("dry run: nothing decoded, restored or written")
            show(f"dry run: ~{fmt_seconds(planned)} planned")
            return StreamResult(params.output_path, "\n".join(report), n_est or 0, 0, wp.count, planned)

        if params.flush_first:
            before, after = flush_vram()
            say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
        os.makedirs(os.path.dirname(os.path.abspath(params.output_path)), exist_ok=True)
        writer = FrameWriter(params.output_path, W, H, fps, params.codec, int(params.crf), audio=(audio if (params.keep_audio and frames is not None) else None))
        tiling = VaeTiling(params.tiled_vae)
        grid = compute_grid(Wp, Hp, wp.win_w, wp.win_h, wp.overlap, 0, SEEDVR2_ALIGN)
        order = processing_order(grid, "chess")
        preview_on = params.preview_sink is not None and params.live_preview != PREVIEW_OFF
        try:
            import comfy.model_management as _mm  # lazy
            Interrupted = getattr(_mm, "InterruptProcessingException", None) or type("_NoInterrupt", (Exception,), {})
        except Exception:
            Interrupted = type("_NoInterrupt", (Exception,), {})
        held: Optional[torch.Tensor] = None      # the last `ov` output frames: primed into the next section and crossfaded with its output
        k = 0
        done_units = 0.0
        joins: list[str] = []
        color_used = params.color_correction
        finished = False

        def eta(extra: float = 0.0) -> str:
            elapsed = time.perf_counter() - t_start
            done = done_units + extra
            if done <= 0:
                return f"elapsed {fmt_seconds(elapsed)}, ETA ~{fmt_seconds(planned)}"
            return f"elapsed {fmt_seconds(elapsed)}, ETA {fmt_seconds(elapsed / done * max(0.0, per_section * (n_est or (k + 1)) - done))}"

        try:
            while True:
                want = sec if k == 0 else new_per
                new = reader.read(want)
                if new is None:
                    if held is not None:
                        writer.write(held)
                        held = None
                    finished = True
                    break
                got = int(new.shape[0])
                last = got < want or reader.eof
                if params.max_sections and k + 1 >= int(params.max_sections):
                    last = True
                t_sec = time.perf_counter()
                c = ov if (k > 0 and held is not None) else 0
                sec_in = torch.cat([held, new], dim=0) if c else new
                n_work = int(sec_in.shape[0])
                say(f"section {k + 1}" + (f"/{n_est}" if n_est else "") + f": {got} source frames" + (f" + {c} overlap primed with the previous output" if c else "") +
                    f" (source frames {reader.read_count - got}-{reader.read_count - 1})")
                padded, _, _, _ = pad_to_seedvr2_grid(sec_in)
                canvas, color_used, units = refine_padded_section(model, vae, sampler, padded, params, grid, order, int(params.seed) + k * 100000, tiling,
                                                                  show, f"section {k + 1}" + (f"/{n_est}" if n_est else ""), eta)
                result = canvas[:n_work, :H, :W, :]
                if c:
                    w = crossfade_weights(c, dtype=result.dtype)[:, None, None, None]
                    blended = held * (1.0 - w) + result[:c] * w
                    joins.append(f"section {k + 1}: join step {_mad(blended[-1], result[c]) if c < n_work else 0.0:.3f} vs a normal frame step of "
                                 f"{_motion(result[c:]):.3f}" + (f" ({_mad(blended[-1], result[c]) / max(1e-6, _motion(result[c:])):.1f}x)" if c < n_work else ""))
                    result = torch.cat([blended, result[c:]], dim=0)
                if last or ov == 0:
                    writer.write(result)
                    held = None
                else:
                    writer.write(result[:n_work - ov])
                    held = result[n_work - ov:].contiguous()
                if preview_on:
                    try:
                        entry = params.preview_sink(result, None, f"sec{k + 1:02d}", fps)
                        if entry:
                            say(f"  preview: {entry.get('path', entry.get('filename'))}")
                    except Exception as exc:
                        say(f"  preview not written: {exc}")
                done_units += per_section
                say(f"  section {k + 1} done in {fmt_seconds(time.perf_counter() - t_sec)}; {writer.frames_written} frames written" +
                    (f", {ov} held for the next section" if held is not None else "") + f" [{eta()}]")
                del new, sec_in, padded, canvas, result
                free_vram_between_tiles()
                k += 1
                if last:
                    finished = True
                    break
        except Interrupted:
            if held is not None:
                writer.write(held)
            say(f"INTERRUPTED after {k} section(s): the output file holds the {writer.frames_written} frames restored so far")
            raise
        finally:
            try:
                if params.keep_audio and finished and frames is None and not (start_time or duration):
                    say(writer.copy_audio_from(source))
                elif params.keep_audio and finished and frames is None:
                    say("audio: not copied (the input is a trimmed VIDEO; mux the soundtrack yourself)")
                elif params.keep_audio and finished and frames is not None:
                    say(writer.audio_note())
            finally:
                writer.close()
        if color_used != params.color_correction:
            say(f"colour correction actually used: {color_used}")
        for line in joins:
            say(line)
        elapsed = time.perf_counter() - t_start
        say(f"done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(planned)}): {k} section(s), {writer.frames_written} frames written to {params.output_path}; "
            f"measured {elapsed / max(1e-9, done_units):.3f} s per unit (feed this into seconds_per_unit)")
        show(f"done in {fmt_seconds(elapsed)}")
        return StreamResult(params.output_path, "\n".join(report), k, writer.frames_written, wp.count, planned)
    finally:
        reader.close()
