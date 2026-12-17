# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Video Sectioned Refine from a FILE: upscale + refine a video of ANY length in streaming, section by section.

ComfyUI carries frames as float32 IMAGE tensors, so a minute of 2K is ~250 GB of RAM across the copies a graph makes:
the length limit of the in-memory refine nodes is the RAM, not the model. Here the source is DECODED from the file
section by section (PyAV, one sequential pass, no seeking), each section is upscaled to the target size, refined as
ONE latent with its spatial windows fused at every step, and the result is ENCODED into the output file as it comes;
never more than one section (plus its context) lives in memory.

The sections are chained the way the bridge and Video Continue learned to: the first `context` frames of every
section (whole 17-frame VAE clips, 17 by default) are the previous section's REFINED output, locked with a noise
mask; the rest is the upscaled source at `denoise`. The section's decode replaces the previous tail, so every join
lives inside one decode; the last `context` frames of every section are held back and written only once the next
section has decoded them. The original soundtrack is copied into the output untouched (an upscale keeps its audio).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

import numpy as np
import torch

from .adapters import VideoModelInfo
from .bridge import GUIDE_AUTO, GUIDE_MODES, GUIDE_OFF, GUIDE_ON, _mad, _motion, core_inpaint_injects_clean, guide_length, head_context_frames
from .extend import EXTEND_CONTEXT_CHOICES, EXTEND_CONTEXT_PRESETS
from .families import Family
from .frame_grid import H3_FPS, h3_align_frame_count, h3_audio_t, h3_native_canvas, h3_video_latent_t
from .nested import av_noise_mask, is_nested, make_nested, streams
from .planning import DEFAULT_SECONDS_PER_UNIT, attention_factor, fmt_seconds
from .preview import PREVIEW_MODES, PREVIEW_OFF
from .sampling import build_guider, flush_vram, free_vram_between_tiles, has_lora, sample_latent
from .sections import VRAM_BUDGETS, VRAM_BUDGET_CHOICES, WINDOW_MODES, WindowPlan, _cond_set, choose_windows
from .sigmas import SCHEDULER_CHOICES, describe_schedule, resolve_refine_sigmas, start_sigma_from_denoise
from .tier1_refine import UPSCALE_METHODS
from .tier2_sampler import latent_tile_units, patch_model_with_tiling
from .vae_io import VaeTiling, decode_latent, encode_frames, pad_frames_to, upscale_frames
from .weights import FUSE_METHODS

H3_CLIP = 17
H3_CLIP_TOKENS = 5
CODECS = {"h264": ("libx264", "mp4", "yuv420p"), "hevc": ("libx265", "mp4", "yuv420p"), "rawvideo": ("rawvideo", "avi", "bgr24")}   # rawvideo: exact, for tests
CODEC_CHOICES = ["h264", "hevc"]


# ----------------------------------------------------------------------------- file io (PyAV)
class FrameReader:
    """Sequential frame decoder: `read(n)` hands the next n frames as [n,H,W,3] float32 in [0, 1] (fewer at the end, None after).
    `start_time` / `duration` honour a trimmed VIDEO input."""

    def __init__(self, path: str, start_time: float = 0.0, duration: float = 0.0):
        import av  # lazy: a ComfyUI dependency
        self.path = path
        self.container = av.open(path, mode="r")
        self.stream = next(s for s in self.container.streams if s.type == "video")
        self.stream.thread_type = "AUTO"
        self.fps = float(self.stream.average_rate) if self.stream.average_rate else float(H3_FPS)
        self.width, self.height = int(self.stream.codec_context.width), int(self.stream.codec_context.height)
        self.start_time = float(max(0.0, start_time))
        self.end_time = self.start_time + float(duration) if duration and duration > 0 else None
        total = int(self.stream.frames or 0)
        if total <= 0 and self.container.duration:
            total = int(round(float(self.container.duration / av.time_base) * self.fps))
        if self.end_time is not None:
            total = min(total, int(round(float(duration) * self.fps))) if total > 0 else int(round(float(duration) * self.fps))
        elif self.start_time > 0 and total > 0:
            total = max(0, total - int(round(self.start_time * self.fps)))
        self.total_estimate = total if total > 0 else None
        if self.start_time > 0:
            self.container.seek(int(self.start_time / self.stream.time_base), stream=self.stream)
        self._frames = self._iter()
        self.read_count = 0
        self.eof = False

    def _iter(self):
        for frame in self.container.decode(self.stream):
            t = float(frame.pts * self.stream.time_base) if frame.pts is not None else None
            if t is not None and t < self.start_time - 1e-6:
                continue
            if self.end_time is not None and t is not None and t >= self.end_time - 1e-6:
                return
            yield torch.from_numpy(frame.to_ndarray(format="rgb24")).float().div_(255.0)

    def read(self, n: int) -> Optional[torch.Tensor]:
        out = []
        for _ in range(int(n)):
            try:
                out.append(next(self._frames))
            except StopIteration:
                self.eof = True
                break
        if not out:
            return None
        self.read_count += len(out)
        return torch.stack(out, dim=0)

    def close(self) -> None:
        try:
            self.container.close()
        except Exception:
            pass


class TensorFrameReader:
    """The FrameReader interface over frames already in memory (an IMAGE tensor, e.g. the output of Video Continue): the clip is
    handed over section by section, so the result still goes to disk one section at a time."""

    def __init__(self, frames: torch.Tensor, fps: float = H3_FPS):
        if frames is None or frames.ndim != 4 or int(frames.shape[0]) == 0:
            raise ValueError("images must be a [T,H,W,C] batch with at least one frame")
        self.frames = frames
        self.path = "<images>"
        self.fps = float(fps)
        self.height, self.width = int(frames.shape[1]), int(frames.shape[2])
        self.total_estimate = int(frames.shape[0])
        self.start_time, self.end_time = 0.0, None
        self.read_count = 0
        self.eof = False

    def read(self, n: int) -> Optional[torch.Tensor]:
        if self.read_count >= self.total_estimate:
            self.eof = True
            return None
        out = self.frames[self.read_count:self.read_count + int(n)].to("cpu", torch.float32)[..., :3].contiguous()
        self.read_count += int(out.shape[0])
        if self.read_count >= self.total_estimate:
            self.eof = True
        return out

    def close(self) -> None:
        pass


class FrameWriter:
    """Progressive encoder: `write(frames)` appends [n,H,W,3] float frames; `close()` flushes. The source's audio can be copied in
    (`copy_audio_from`), or an AUDIO dict given here is encoded next to the frames as they are written (aac in MP4, pcm in AVI)."""

    def __init__(self, path: str, width: int, height: int, fps: float, codec: str = "h264", crf: int = 16, audio: Optional[dict] = None):
        import av  # lazy
        lib, ext, pix = CODECS.get(codec, CODECS["h264"])
        self.path = path
        self.fps = float(fps)
        self.container = av.open(path, mode="w")
        self.stream = self.container.add_stream(lib, rate=Fraction(round(float(fps) * 1000), 1000))
        self.stream.width, self.stream.height, self.stream.pix_fmt = int(width), int(height), pix
        if lib in ("libx264", "libx265"):
            self.stream.options = {"crf": str(int(crf)), "preset": "medium"}
        self.frames_written = 0
        self.audio_stream = None
        self.audio_samples = 0
        self._audio_codec = ""
        wav = audio.get("waveform") if isinstance(audio, dict) else None
        if wav is not None and wav.numel() > 0:
            from av.audio.resampler import AudioResampler  # lazy
            wav = wav.detach().to("cpu", torch.float32)
            wav = wav[0] if wav.ndim == 3 else (wav[None] if wav.ndim == 1 else wav)     # [C, N]
            self.audio_wave = wav[:2].contiguous()
            self.audio_rate = int(audio.get("sample_rate", 48000))
            self._audio_codec = "pcm_s16le" if ext == "avi" else "aac"
            self._layout = "stereo" if int(self.audio_wave.shape[0]) == 2 else "mono"
            self.audio_stream = self.container.add_stream(self._audio_codec, rate=self.audio_rate)
            self.audio_stream.layout = self._layout
            cc = self.audio_stream.codec_context
            fmt = cc.format.name if getattr(cc, "format", None) is not None else "fltp"
            self._resampler = AudioResampler(format=fmt, layout=self._layout, rate=self.audio_rate)

    def write(self, frames: torch.Tensor) -> None:
        import av  # lazy
        arr = (frames.detach().to("cpu", torch.float32).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        n0 = self.frames_written
        for i in range(arr.shape[0]):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr[i]), format="rgb24")
            for packet in self.stream.encode(vf):
                self.container.mux(packet)
            self.frames_written += 1
        if self.audio_stream is not None:
            self._write_audio(n0, self.frames_written)

    def _write_audio(self, n0: int, n1: int) -> None:
        """The samples that belong to the frames [n0, n1), encoded and muxed next to them."""
        import av  # lazy
        sr, total = self.audio_rate, int(self.audio_wave.shape[1])
        s0 = min(total, int(round(n0 / self.fps * sr)))
        s1 = min(total, int(round(n1 / self.fps * sr)))
        if s1 <= s0:
            return
        chunk = np.ascontiguousarray(self.audio_wave[:, s0:s1].numpy())
        af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=self._layout)
        af.sample_rate = sr
        af.pts = s0
        af.time_base = Fraction(1, sr)
        for rf in self._resampler.resample(af):
            for packet in self.audio_stream.encode(rf):
                self.container.mux(packet)
        self.audio_samples = s1

    def audio_note(self) -> str:
        if self.audio_stream is None:
            return "audio: no AUDIO input: the output is silent"
        return (f"audio: the AUDIO input encoded into the output ({self._audio_codec}, {self.audio_rate} Hz, "
                f"{self.audio_samples / max(1, self.audio_rate):.1f} s for {self.frames_written} frames)")

    def copy_audio_from(self, source_path: str) -> str:
        """Remux the source's audio packets into the output (no re-encode). -> a note for the report."""
        import av  # lazy
        try:
            src = av.open(source_path, mode="r")
            a_in = next((s for s in src.streams if s.type == "audio"), None)
            if a_in is None:
                src.close()
                return "audio: the source has no audio track"
            a_out = self.container.add_stream(template=a_in)
            n = 0
            for packet in src.demux(a_in):
                if packet.dts is None:
                    continue
                packet.stream = a_out
                self.container.mux(packet)
                n += 1
            src.close()
            return f"audio: the source's soundtrack copied into the output untouched ({n} packets, {a_in.codec_context.name})"
        except Exception as exc:
            return f"audio: could not copy the source's soundtrack ({exc}); mux it yourself"

    def close(self) -> None:
        try:
            if self.audio_stream is not None:
                for rf in self._resampler.resample(None):
                    for packet in self.audio_stream.encode(rf):
                        self.container.mux(packet)
                for packet in self.audio_stream.encode(None):
                    self.container.mux(packet)
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


def count_frames(path: str) -> int:
    import av  # lazy
    with av.open(path, mode="r") as c:
        s = next(x for x in c.streams if x.type == "video")
        return sum(1 for _ in c.decode(s))


def video_source_path(video) -> tuple[str, float, float]:
    """(path, start_time, duration) of a core VIDEO input; a plain string is a path."""
    if isinstance(video, str):
        return video, 0.0, 0.0
    src = video.get_stream_source() if hasattr(video, "get_stream_source") else None
    if not isinstance(src, str):
        raise ValueError("the streaming refine needs a video FILE (LoadVideo): this VIDEO input is not backed by a file on disk")
    start, dur = (0.0, 0.0)
    if hasattr(video, "get_active_trim_window"):
        try:
            start, dur = video.get_active_trim_window()
        except Exception:
            pass
    return src, float(start), float(dur)


# ----------------------------------------------------------------------------- parameters / result
@dataclass
class StreamParams:
    width: int = 2560
    height: int = 1440
    upscale_method: str = "lanczos"
    section_frames: int = 124
    context: str = EXTEND_CONTEXT_CHOICES[0]
    context_frames: int = 17
    denoise: float = 0.6
    start_sigma: float = 0.0
    steps: int = 5
    scheduler: str = "model_curve"
    cfg: float = 1.0
    seed: int = 0
    vram_budget: str = VRAM_BUDGET_CHOICES[2]
    window_mode: str = WINDOW_MODES[0]
    min_overlap: int = 128
    fuse_method: str = "pyramid"
    h3_guide: str = GUIDE_OFF
    context_flex: float = 0.0
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True
    dry_run: bool = False
    output_path: str = ""              # full path of the output file (the node derives it from a prefix in the output folder)
    codec: str = "h264"
    crf: int = 16
    keep_audio: bool = True
    live_preview: str = PREVIEW_MODES[0]
    max_sections: int = 0              # 0 = the whole video; n = stop after n sections (a test run)
    seconds_per_unit: float = DEFAULT_SECONDS_PER_UNIT
    progress_text: object = None
    preview_sink: object = None
    preview: bool = True


@dataclass
class StreamResult:
    path: str
    report: str
    sections: int = 0
    frames_written: int = 0
    windows: int = 1
    planned_seconds: float = 0.0


def resolve_stream_context(params: StreamParams) -> int:
    word = str(params.context).split(":")[0].strip().lower()
    for key, preset in EXTEND_CONTEXT_PRESETS.items():
        if key == params.context or key.split(":")[0].strip().lower() == word:
            return int(params.context_frames) if preset is None else preset
    raise ValueError(f"context must be one of {EXTEND_CONTEXT_CHOICES}")


def run_stream(model, vae, positive, negative, sampler, source: str, info: VideoModelInfo, params: StreamParams, start_time: float = 0.0,
               duration: float = 0.0, upscale_model=None, sigmas=None, frames: Optional[torch.Tensor] = None, audio: Optional[dict] = None) -> StreamResult:
    """`source` is the video file; or `frames` (an IMAGE batch, e.g. Video Continue's output) is handed over section by section and
    `audio` (an AUDIO dict) is encoded into the output."""
    if info.family != Family.H3:
        raise ValueError("the streaming refine is a MiniMax H3 node: the loaded model is " + info.family.value)
    if params.vram_budget not in VRAM_BUDGETS:
        raise ValueError(f"vram_budget must be one of {VRAM_BUDGET_CHOICES}")
    if params.fuse_method not in FUSE_METHODS:
        raise ValueError(f"fuse_method must be one of {FUSE_METHODS}")
    if params.h3_guide not in GUIDE_MODES:
        raise ValueError(f"h3_guide must be one of {GUIDE_MODES}")
    if params.upscale_method not in UPSCALE_METHODS:
        raise ValueError(f"upscale_method must be one of {UPSCALE_METHODS}")
    if params.codec not in CODECS:
        raise ValueError(f"codec must be one of {CODEC_CHOICES}")
    if params.live_preview not in PREVIEW_MODES:
        raise ValueError(f"live_preview must be one of {PREVIEW_MODES}")
    if frames is None and not os.path.isfile(source):
        raise ValueError(f"video file not found: {source}")
    if not params.output_path:
        raise ValueError("output_path is empty")
    report: list[str] = []
    t_start = time.perf_counter()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS Video Sectioned Refine (file)] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    W, H = int(params.width), int(params.height)
    if W % info.align_px or H % info.align_px or W < 32 or H < 32:
        raise ValueError(f"width / height must be multiples of {info.align_px} px (got {W}x{H})")
    say(info.describe())
    reader = TensorFrameReader(frames, H3_FPS) if frames is not None else FrameReader(source, start_time, duration)
    try:
        fps = reader.fps
        say(f"source: {'the images input' if frames is not None else os.path.basename(source)}, {reader.width}x{reader.height} at {fps:g} fps" +
            (f", {'' if frames is not None else '~'}{reader.total_estimate} frames ({reader.total_estimate / fps:.1f} s)" if reader.total_estimate else ", length unknown until the end") +
            (f", trimmed from {start_time:g} s" + (f" for {duration:g} s" if duration else "") if (start_time or duration) else "") +
            f" -> {W}x{H} ({params.upscale_method}{', ' + type(upscale_model).__name__ if upscale_model is not None else ''})")
        if abs(fps - H3_FPS) > 0.05:
            say(f"WARNING: the source is {fps:g} fps; H3 works at 24 fps and the frames are refined as 24 fps material (the output keeps {fps:g} fps)")
        ctx = resolve_stream_context(params)
        sec = h3_align_frame_count(int(params.section_frames))
        if sec < ctx + H3_CLIP:
            raise ValueError(f"section_frames {sec} leaves nothing after a {ctx}-frame context: set it to at least {h3_align_frame_count(ctx + H3_CLIP)}")
        new_per = sec - ctx
        tok_ctx = H3_CLIP_TOKENS * (ctx // H3_CLIP)
        lat_sec = h3_video_latent_t(sec)
        n_est = None
        if reader.total_estimate:
            n_est = 1 + max(0, math.ceil((reader.total_estimate - sec) / new_per))
        say(f"sections of {sec} frames: the first one whole, then {ctx} frames of the previous section's REFINED output (locked, {tok_ctx} tokens, "
            f"whole 17-frame VAE clips) + {new_per} new source frames each" + (f"; ~{n_est} section(s) for this source" if n_est else "") +
            (f"; stopping after {int(params.max_sections)} section(s) (max_sections)" if params.max_sections else ""))
        injects_clean = core_inpaint_injects_clean(model)
        guide_on = (params.h3_guide == GUIDE_ON) or (params.h3_guide == GUIDE_AUTO and not injects_clean)
        g_len = guide_length(ctx) if guide_on else 0
        say("anchor: the context tokens are locked with a noise mask (" +
            ("this ComfyUI injects the locked rows at cond strength" if injects_clean else "this ComfyUI re-noises locked rows at each step's sigma") +
            ")" + (f" AND fed as a {g_len}-frame keyframe guide clip at frame 0" if g_len else "") +
            "; every section's decode replaces the previous tail, so the joins live inside one decode; the last context frames of a section are "
            "written only after the next section has decoded them")
        budget = VRAM_BUDGETS[params.vram_budget]
        wp: WindowPlan = choose_windows(W, H, info, lat_sec, budget, int(params.min_overlap), params.window_mode)
        say(f"windows: {wp.describe()}; vram_budget '{params.vram_budget}'")
        ms = model.get_model_object("model_sampling")
        start = start_sigma_from_denoise(ms, params.denoise) if params.denoise > 0 else params.start_sigma
        if params.denoise > 0:
            say(f"denoise {params.denoise:g} on this model's curve = start_sigma {start:.4f}")
        if start <= 0:
            raise ValueError("set denoise (> 0) or start_sigma (> 0)")
        sig = resolve_refine_sigmas(sigmas, start, info.is_const, model_sampling=ms, refine_steps=int(params.steps), scheduler=params.scheduler,
                                    from_denoise=params.denoise > 0)
        n_steps = int(sig.numel()) - 1
        say(f"schedule ({n_steps} steps, {params.scheduler}): {describe_schedule(sig)}")
        if not params.scheduler.startswith("distilled") and has_lora(model):
            say("NOTE: a LoRA is applied: a turbo LoRA wants scheduler distilled_8 (its own grid)")
        af = attention_factor(wp.tokens)
        per_section = wp.count * n_steps * (wp.win_w * wp.win_h / 1e6) * sec * af + 2.0 * (W * H / 1e6) * sec
        planned = per_section * (n_est or 1) * params.seconds_per_unit
        say(f"plan per section: {wp.count} window(s) x {n_steps} steps = {wp.count * n_steps} DiT forwards of {wp.tokens:,} tokens (attention factor "
            f"x{af:.2f}) + 1 VAE encode / decode -> ~{fmt_seconds(per_section * params.seconds_per_unit)}" +
            (f"; ~{fmt_seconds(planned)} for ~{n_est} sections" if n_est else ""))
        say(f"output: {params.output_path} ({params.codec}, crf {int(params.crf)})" +
            ("; the AUDIO input is encoded in" if (params.keep_audio and frames is not None and audio is not None) else
             "; the source's audio is copied in" if (params.keep_audio and frames is None) else ""))
        if params.dry_run:
            say("dry run: nothing decoded, refined or written")
            show(f"dry run: ~{fmt_seconds(planned)} planned")
            return StreamResult(params.output_path, "\n".join(report), n_est or 0, 0, wp.count, planned)

        # ---- go
        if params.flush_first:
            before, after = flush_vram()
            say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
        os.makedirs(os.path.dirname(os.path.abspath(params.output_path)), exist_ok=True)
        writer = FrameWriter(params.output_path, W, H, fps, params.codec, int(params.crf), audio=(audio if (params.keep_audio and frames is not None) else None))
        tiling = VaeTiling(params.tiled_vae)
        flex = float(max(0.0, min(0.9, params.context_flex)))
        m = model
        if wp.count > 1:
            tw, th = latent_tile_units(wp.win_w, info), latent_tile_units(wp.win_h, info)
            ov_cells = max(0, int(round(wp.overlap / max(1, info.spatial))))
            m, _ = patch_model_with_tiling(model, info, tw, th, ov_cells, 0, 0, params.fuse_method)
        neg = negative if negative is not None else positive
        preview_on = params.preview_sink is not None and params.live_preview != PREVIEW_OFF
        step_preview = bool(params.preview) and not preview_on     # the frontend shows the sampler's step still INSTEAD of the node's videos
        try:
            import comfy.model_management as _mm  # lazy
            Interrupted = getattr(_mm, "InterruptProcessingException", None) or type("_NoInterrupt", (Exception,), {})
        except Exception:
            Interrupted = type("_NoInterrupt", (Exception,), {})
        held: Optional[torch.Tensor] = None      # the last `ctx` refined frames: the next section's context, written after it decodes them
        k = 0
        done_units = 0.0
        joins: list[str] = []
        finished = False
        try:
            while True:
                want = sec if k == 0 else new_per
                src_frames = reader.read(want)
                if src_frames is None:
                    if held is not None:                       # the source ended exactly on a section: the held tail is final
                        writer.write(held)
                        held = None
                    finished = True
                    break
                got = int(src_frames.shape[0])
                last = got < want or reader.eof
                if params.max_sections and k + 1 >= int(params.max_sections):
                    last = True
                t_sec = time.perf_counter()
                elapsed = time.perf_counter() - t_start
                eta = fmt_seconds((elapsed / done_units) * per_section * max(0, (n_est or (k + 1)) - k)) if done_units > 0 else "?"
                say(f"section {k + 1}" + (f"/{n_est}" if n_est else "") + f": {got} source frames" + (f" + {ctx} context" if k else "") +
                    f" (source frames {reader.read_count - got}-{reader.read_count - 1}) [ETA {eta}]")
                show(f"section {k + 1} upscaling · ETA {eta}")
                up = upscale_frames(src_frames, W, H, upscale_model, params.upscale_method)
                del src_frames
                c = ctx if (k > 0 and held is not None) else 0
                work = torch.cat([held, up], dim=0) if c else up
                n_work = int(work.shape[0])
                T_valid = h3_align_frame_count(n_work)
                padded = pad_frames_to(work, T_valid) if T_valid != n_work else work
                show(f"section {k + 1} encoding")
                if params.free_vram_before_vae:
                    flush_vram()
                video = encode_frames(vae, padded, tiling).to("cpu", torch.float32)
                vm = torch.ones_like(video)
                if c:
                    vm[:, :, :tok_ctx] = flex
                audio = torch.zeros((1, 32, 2, h3_audio_t(T_valid)), dtype=torch.float32)
                mask = av_noise_mask(video, audio, vm, 0.0)            # the audio stream silent and locked: the original soundtrack is copied
                pos_k, neg_k = positive, neg
                if c and g_len:
                    kf = {"resolved_frame_index": 0, "latent": encode_frames(vae, padded[:g_len], tiling).to("cpu", torch.float32)}

                    def with_guide(cond):
                        out = []
                        for item in cond:
                            emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
                            d["minimax_keyframes"] = [x for x in (d.get("minimax_keyframes") or []) if 0 <= int(x.get("resolved_frame_index", 0)) < T_valid] + [kf]
                            out.append([emb, d])
                        return out
                    pos_k, neg_k = with_guide(positive), with_guide(neg)
                else:
                    pos_k, neg_k = _cond_set(positive, {}), _cond_set(neg, {})
                guider = build_guider(m, pos_k, neg_k, float(params.cfg))
                piece = {"samples": make_nested([video, audio]), "noise_mask": mask}

                def on_step(st, tot, _k=k):
                    show(f"section {_k + 1} step {st + 1}/{tot} ({wp.count} window(s)) · elapsed {fmt_seconds(time.perf_counter() - t_start)}")

                show(f"section {k + 1} step 1/{n_steps}")
                outl = sample_latent(guider, piece, sampler, sig, int(params.seed) + k * 100000, preview=step_preview, on_step=on_step)
                out_video = streams(outl)[0] if is_nested(outl) else outl
                del guider, piece, outl
                show(f"section {k + 1} decoding")
                if params.free_vram_before_vae:
                    flush_vram()
                dec = decode_latent(vae, out_video, tiling)[:n_work]
                del out_video, video
                if c:
                    step_join = _mad(dec[c - 1], dec[c])
                    joins.append(f"section {k + 1}: join step {step_join:.3f} vs a normal frame step of {_motion(dec[c:]):.3f} ({step_join / max(1e-6, _motion(dec[c:])):.1f}x)")
                if last:
                    writer.write(dec)
                    held = None
                else:
                    writer.write(dec[:n_work - ctx])
                    held = dec[n_work - ctx:].contiguous()
                if preview_on:
                    try:
                        entry = params.preview_sink(dec, None, f"sec{k + 1:02d}", fps)
                        if entry:
                            say(f"  preview: {entry.get('path', entry.get('filename'))}")
                    except Exception as exc:
                        say(f"  preview not written: {exc}")
                done_units += per_section
                say(f"  section {k + 1} done in {fmt_seconds(time.perf_counter() - t_sec)}; {writer.frames_written} frames written" +
                    (f", {ctx} held for the next section" if held is not None else ""))
                del dec, up, work, padded
                free_vram_between_tiles()
                k += 1
                if last:
                    finished = True
                    break
        except Interrupted:
            if held is not None:
                writer.write(held)
            say(f"INTERRUPTED after {k} section(s): the output file holds the {writer.frames_written} frames refined so far")
            raise
        finally:
            try:
                if params.keep_audio and finished and frames is None and not (start_time or duration):
                    say(writer.copy_audio_from(source))
                elif params.keep_audio and finished and frames is None:
                    say("audio: not copied (the input is a trimmed VIDEO; mux the soundtrack yourself)")
                elif params.keep_audio and finished:
                    say(writer.audio_note())
            finally:
                writer.close()
        del m
        for line in joins:
            say(line)
        elapsed = time.perf_counter() - t_start
        say(f"done in {fmt_seconds(elapsed)}: {k} section(s), {writer.frames_written} frames written to {params.output_path}")
        show(f"done in {fmt_seconds(elapsed)}")
        return StreamResult(params.output_path, "\n".join(report), k, writer.frames_written, wp.count, planned)
    finally:
        reader.close()
