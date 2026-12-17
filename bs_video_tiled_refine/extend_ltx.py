# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Video Continue for LTX-2.x / 2.5: a long clip in chained passes, with the camera move of a previz (motion init).

The H3 node (`extend.py`) is built around H3's reference machinery (ref2va pictures / videos, 17-frame VAE clips, the audio-video
nested latent). LTX has none of that and needs its own construction, so this runner is LTX-only:

* the LTX video VAE encodes frame 0 alone and then 8-frame groups (frames 8k+1 <-> latent frames k+1, 32x spatial, 128 channels);
  a pass is `generation_frames` (8n+1) whose first `context` frames (8m+1: whole latent frames) are the tail of the clip so far;
* the context is LOCKED the way LTX's own image-to-video / guide nodes lock frames: the encoded tail sits at the first latent
  frames and the noise mask is 0 there (`strength` 1). Core injects the clean latent at every step (`LTXV.scale_latent_inpaint`
  returns it) and the model gives those tokens timestep 0 (`process_timestep` multiplies the timestep by the mask), so they are
  conditioning, not something to denoise; the pass's decode replaces the clip's tail, so every join lives inside one decode;
* the look comes from the prompt (and an optional first frame for the first pass, image-to-video style); the camera move comes
  from the motion reference through the SAME motion init as the H3 node: the new frames of every pass start from the previz's own
  frames (resized, timeline-synced, optionally blurred / gray) noised to `motion_init_sigma`, the schedule (a SIGMAS input, or the
  LTXV scheduler formula) cut at that sigma.

Video only: the audio stream is not generated (LTX-2's audio is a second latent; connect the clip to the usual audio nodes later).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .adapters import VideoModelInfo
from .bridge import _mad, _motion
from .diagnostics import continuity_scan
from .extend import motion_segment
from .families import Family
from .frame_grid import snap_frames
from .planning import fmt_seconds
from .preview import PREVIEW_MODES, PREVIEW_OFF, PREVIEW_PASS
from .sampling import build_guider, flush_vram, free_vram_between_tiles, sample_latent
from .sections import _cond_set
from .seedvr2 import gaussian_blur_frames
from .sigmas import describe_schedule
from .stages import save_stage
from .vae_io import VaeTiling, decode_latent, encode_frames, resize_frames

LTX_STEP = 8
LTX_CONTEXT_PRESETS = {
    "short: 9 frames (2 latent frames)": 9,
    "normal: 17 frames (3 latent frames)": 17,
    "long: 25 frames (4 latent frames)": 25,
    "longer: 33 frames (5 latent frames)": 33,
    "custom: context_frames": None,
}
LTX_CONTEXT_CHOICES = list(LTX_CONTEXT_PRESETS)


def ltx_align(n: int) -> int:
    """The smallest 8k+1 >= n."""
    return snap_frames(int(n), Family.LTX, "up")


def ltx_context_frames(n: int) -> int:
    """The largest 8m+1 <= n (at least 1)."""
    n = max(1, int(n))
    return ((n - 1) // LTX_STEP) * LTX_STEP + 1


def ltx_latent_t(frames: int) -> int:
    return (int(frames) - 1) // LTX_STEP + 1


def resolve_ltx_context(context: str, context_frames: int) -> int:
    word = str(context).split(":")[0].strip().lower()
    for key, preset in LTX_CONTEXT_PRESETS.items():
        if key == context or key.split(":")[0].strip().lower() == word:
            return ltx_context_frames(int(context_frames)) if preset is None else preset
    raise ValueError(f"context must be one of {LTX_CONTEXT_CHOICES}")


@dataclass
class LTXPass:
    index: int
    start: int          # first frame of the working clip in the OUTPUT (= where the context begins)
    context: int
    total: int          # 8n+1
    tokens: int         # latent frames

    @property
    def new(self) -> int:
        return self.total - self.context

    @property
    def junction(self) -> int:
        return self.start + self.context


@dataclass
class LTXPlan:
    source_frames: int
    target_frames: int
    context: int
    passes: list = field(default_factory=list)

    def describe(self) -> str:
        if not self.passes:
            return f"nothing to generate: the source already has {self.source_frames} frames (target {self.target_frames})"
        p0 = self.passes[0]
        gens = sorted({p.total for p in self.passes}, reverse=True)
        news = sorted({p.new for p in self.passes if p.context}, reverse=True)
        head = (f"pass 1 generates {p0.total} frames FROM SCRATCH (no source: no context), then each one " if p0.context == 0 else "each one ")
        return (f"{len(self.passes)} pass(es): {head}an LTX generation of {'/'.join(str(g) for g in gens)} frames = {self.context} frames of the "
                f"clip so far (locked, {ltx_latent_t(self.context)} latent frames) + {'/'.join(str(n) for n in news) or p0.new} new; {self.source_frames} "
                f"source frames -> {self.source_frames + sum(p.new for p in self.passes)} generated frames, cropped to the target {self.target_frames}")


def plan_extend_ltx(source_frames: int, target_frames: int, context_frames: int, generation_frames: int) -> LTXPlan:
    """Passes needed to grow `source_frames` to `target_frames` on the LTX grid: every pass generates `generation_frames` (8n+1) of which
    the first `context` (8m+1) are the tail of the clip so far; the last pass is the smallest generation that reaches the target."""
    ctx = ltx_context_frames(context_frames)
    gen = ltx_align(generation_frames)
    if gen < ctx + LTX_STEP:
        raise ValueError(f"generation_frames {gen} leaves nothing to generate after a {ctx}-frame context: set it to at least {ltx_align(ctx + LTX_STEP)}")
    if 0 < source_frames < ctx:
        raise ValueError(f"the source has {source_frames} frames, the context needs {ctx}")
    plan = LTXPlan(int(source_frames), int(target_frames), ctx)
    cur, k = int(source_frames), 0
    while cur < plan.target_frames:
        c = ctx if cur > 0 else 0
        remaining = plan.target_frames - cur
        total = gen if gen - c <= remaining else ltx_align(c + remaining)
        if total - c < 1:
            total = ltx_align(c + 1)
        plan.passes.append(LTXPass(k, cur - c, c, total, ltx_latent_t(total)))
        cur += total - c
        k += 1
        if k > 512:
            raise ValueError("too many passes: raise generation_frames or lower total_seconds")
    return plan


def ltxv_sigmas(steps: int, tokens: int, max_shift: float = 2.05, base_shift: float = 0.95, stretch: bool = True, terminal: float = 0.1) -> torch.Tensor:
    """Port of core LTXVScheduler: a resolution-aware shifted schedule 1 -> 0 (stretched so it ends at `terminal` before the final 0)."""
    steps = max(1, int(steps))
    sigmas = torch.linspace(1.0, 0.0, steps + 1)
    x1, x2 = 1024, 4096
    mm = (max_shift - base_shift) / (x2 - x1)
    b = base_shift - mm * x1
    sigma_shift = tokens * mm + b
    sigmas = torch.where(sigmas != 0, math.exp(sigma_shift) / (math.exp(sigma_shift) + (1 / sigmas.clamp(min=1e-9) - 1)), torch.zeros_like(sigmas))
    if stretch:
        nz = sigmas != 0
        one_minus = 1.0 - sigmas[nz]
        scale = one_minus[-1] / (1.0 - terminal)
        sigmas[nz] = 1.0 - (one_minus / scale)
    return sigmas.float()


def cut_sigmas(sig: torch.Tensor, start: float) -> torch.Tensor:
    """The schedule from `start` down: `start` followed by the sigmas below it (a motion init starts from a partly known latent)."""
    s = torch.as_tensor(sig).detach().float().flatten().cpu()
    keep = s[s < float(start) - 1e-6]
    if keep.numel() < 1:
        raise ValueError(f"the schedule has no steps below the init sigma {start:.5f} (it spans {s[0].item():.4f} -> {s[-1].item():.4f})")
    return torch.cat([torch.tensor([float(start)]), keep])


@dataclass
class ExtendLTXParams:
    width: int = 1280
    height: int = 704
    fps: float = 24.0
    context: str = LTX_CONTEXT_CHOICES[1]
    context_frames: int = 17
    generation_frames: int = 121
    total_seconds: float = 30.0
    cfg: float = 1.0
    seed: int = 0
    steps: int = 20                        # the built-in LTXV scheduler when no sigmas are connected
    max_shift: float = 2.05
    base_shift: float = 0.95
    terminal: float = 0.1
    first_frame_strength: float = 1.0      # image-to-video lock of the first frame (first pass from scratch only)
    decoded_edge: int = 0                  # context frames replaced by the pass's decode (0 = all of them)
    context_flex: float = 0.0
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True
    dry_run: bool = False
    stage_prefix: str = ""
    live_preview: str = PREVIEW_PASS
    seconds_per_unit: float = 0.05         # s per megapixel x frame x step, measured by the report
    motion_sync: bool = True
    motion_start: int = 0
    motion_init: bool = True
    motion_init_sigma: float = 0.995
    motion_init_blur: float = 0.0
    motion_init_gray: bool = False
    progress_text: object = None
    preview_sink: object = None
    preview: bool = True


@dataclass
class ExtendLTXResult:
    frames: torch.Tensor
    new_frames: torch.Tensor
    report: str
    plan: LTXPlan
    passes: int = 0
    planned_seconds: float = 0.0


def run_extend_ltx(model, vae, positive, negative, sampler, video: Optional[torch.Tensor], info: VideoModelInfo, params: ExtendLTXParams,
                   sigmas=None, first_frame: Optional[torch.Tensor] = None, motion_video: Optional[torch.Tensor] = None) -> ExtendLTXResult:
    if info.family != Family.LTX:
        raise ValueError("Video Continue LTX is an LTX-Video node (LTX-2.x / 2.5 checkpoints): the loaded model is " + info.family.value)
    if params.live_preview not in PREVIEW_MODES:
        raise ValueError(f"live_preview must be one of {PREVIEW_MODES}")
    if not (0.0 < float(params.motion_init_sigma) < 1.0):
        raise ValueError("motion_init_sigma must be between 0 and 1 (exclusive)")
    report: list[str] = []
    t_start = time.perf_counter()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS Video Continue LTX] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    W, H = int(params.width), int(params.height)
    align = int(info.align_px) if info.align_px else 32
    if W % align or H % align or W < align or H < align:
        raise ValueError(f"width / height must be multiples of {align} px (got {W}x{H})")
    sp = int(info.spatial) if info.spatial else 32
    fps = float(params.fps)
    say(info.describe())
    src = video.to("cpu", torch.float32)[..., :3] if video is not None else torch.zeros((0, H, W, 3), dtype=torch.float32)
    if src.shape[0] > 0 and (int(src.shape[2]), int(src.shape[1])) != (W, H):
        say(f"the source is {int(src.shape[2])}x{int(src.shape[1])}: resized to the generation size {W}x{H}")
        src = resize_frames(src, W, H, "lanczos")
    T0 = int(src.shape[0])
    if T0 == 0:
        say("no video connected: the first pass generates the shot FROM SCRATCH (prompt" + (" + the first frame, image-to-video" if first_frame is not None else "") +
            (" + the motion init" if (params.motion_init and motion_video is not None) else "") + "), the passes after it continue it")
    elif first_frame is not None:
        say("NOTE: first_frame is ignored when a video is connected (the passes continue the video)")

    # ---- plan
    target = max(T0, int(round(float(params.total_seconds) * fps)))
    ctx0 = resolve_ltx_context(params.context, int(params.context_frames))
    plan = plan_extend_ltx(T0, target, ctx0, int(params.generation_frames))
    say(plan.describe())
    if not plan.passes:
        return ExtendLTXResult(src, src[:0], "\n".join(report), plan, 0, 0.0)
    flex = float(max(0.0, min(0.9, params.context_flex)))
    say(f"anchor: the {ctx0} context frames of every pass ({ltx_latent_t(ctx0)} whole latent frames) sit at the start of the working clip with noise "
        f"mask {flex:g} (LTX's own image-to-video lock: core injects the clean latent at every step and the model gives those tokens timestep 0); "
        f"the pass's decode replaces the clip's tail, so every join lives inside one decode")
    init_on = bool(params.motion_init) and motion_video is not None and int(motion_video.shape[0]) > 0
    if bool(params.motion_init) and motion_video is None:
        say("motion init: no motion_video connected: the new frames start from noise")
    motion_sync = bool(params.motion_sync)
    if motion_video is not None and int(motion_video.shape[0]) > 0:
        L = int(motion_video.shape[0])
        say(f"motion reference video: {L} frames ({L / fps:.1f} s)" +
            (f", SLICED to the timeline: every pass gets its own output frames' reference frames, starting at reference frame {int(params.motion_start)} "
             f"for output frame 0" + (f", looping (shorter than the {target} frames to cover)" if L < target + int(params.motion_start) else "")
             if motion_sync else f", repeated: every pass gets it from frame {int(params.motion_start)}"))

    def init_frames(start: int, n: int) -> torch.Tensor:
        seg = motion_segment(motion_video, int(start), int(n), True, int(params.motion_start))
        out = resize_frames(seg.to(torch.float32)[..., :3], W, H, "lanczos").contiguous()
        b = float(params.motion_init_blur)
        if b > 8.0:
            f = b / 8.0
            small = gaussian_blur_frames(resize_frames(out, max(8, int(round(W / f))), max(8, int(round(H / f))), "bicubic"), 8.0)
            out = resize_frames(small, W, H, "bicubic").contiguous()
        elif b > 0:
            out = gaussian_blur_frames(out, b).contiguous()
        if bool(params.motion_init_gray):
            lum = 0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
            out = lum.expand(-1, -1, -1, 3).contiguous()
        return out

    # ---- schedule
    h_lat, w_lat = H // sp, W // sp
    tok_max = max(p.tokens for p in plan.passes) * h_lat * w_lat
    if sigmas is not None:
        base_sig = torch.as_tensor(sigmas).detach().float().flatten().cpu()
        sched_name = "sigmas input"
    else:
        base_sig = ltxv_sigmas(int(params.steps), tok_max, float(params.max_shift), float(params.base_shift), True, float(params.terminal))
        sched_name = f"LTXV scheduler ({int(params.steps)} steps, max_shift {params.max_shift:g}, base_shift {params.base_shift:g}, terminal {params.terminal:g}, {tok_max:,} tokens)"
    if init_on:
        s0 = float(params.motion_init_sigma)
        sig = cut_sigmas(base_sig, s0)
        say(f"motion init: ON: the NEW frames of every pass start from the motion reference's own frames (resized to {W}x{H}, synced to the timeline) "
            f"noised to sigma {s0:.5f} ({100.0 * (1.0 - s0):.3f} % of the init in the first step's input, the rest noise); the camera move comes from "
            f"the reference's latent, the look from the prompt" + (" and the first frame" if (first_frame is not None and T0 == 0) else "") +
            (f"; the init frames are BLURRED with sigma {float(params.motion_init_blur):g} px" if float(params.motion_init_blur) > 0 else "") +
            ("; the init frames are GRAY" if bool(params.motion_init_gray) else "") +
            ". Too much of the reference's look showing through: raise motion_init_sigma or the blur; the move drifting away from it: lower the sigma")
    else:
        sig = base_sig
        if sig[0].item() < 0.999:
            say(f"WARNING: the schedule starts at sigma {sig[0].item():.3f}: a continuation without a motion init generates from pure noise, the first sigma should be 1.0")
    n_steps = int(sig.numel()) - 1
    say(f"schedule ({sched_name}): {describe_schedule(sig)}")
    units_per = [n_steps * (W * H / 1e6) * p.total for p in plan.passes]
    planned = sum(units_per) * float(params.seconds_per_unit)
    say(f"plan: {len(plan.passes)} pass(es) x {n_steps} steps, up to {tok_max:,} tokens per forward ({h_lat}x{w_lat} per latent frame, whole frame), "
        f"{len(plan.passes)} VAE encode + decode pairs -> ~{fmt_seconds(planned)} at {params.seconds_per_unit:g} s/unit")
    for p in plan.passes[:3] + ([plan.passes[-1]] if len(plan.passes) > 3 else []):
        say(f"  pass {p.index + 1}: output frames {p.start}-{p.start + p.total - 1} ({p.context} context + {p.new} new), join at frame {p.junction}")
    if len(plan.passes) > 4:
        say(f"  ... {len(plan.passes) - 4} more passes like these")
    if params.dry_run:
        say("dry run: nothing sampled; the output is the source (or a few black frames)")
        show(f"dry run: ~{fmt_seconds(planned)} planned")
        out = src if T0 else torch.zeros((1, H, W, 3), dtype=torch.float32)
        return ExtendLTXResult(out, out[:0], "\n".join(report), plan, len(plan.passes), planned)

    # ---- go
    if params.flush_first:
        before, after = flush_vram()
        say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
    tiling = VaeTiling(params.tiled_vae)
    pos = _cond_set(positive, {"frame_rate": fps, "keyframe_idxs": None, "guide_attention_entries": None})
    neg = _cond_set(negative if negative is not None else positive, {"frame_rate": fps, "keyframe_idxs": None, "guide_attention_entries": None})
    preview_on = params.preview_sink is not None and params.live_preview != PREVIEW_OFF
    step_preview = bool(params.preview) and not preview_on
    if preview_on:
        say("live preview: after every pass this pass is written as an MP4 to ComfyUI's temp folder and shown on the node (the sampler's step preview is off meanwhile)")
    try:
        import comfy.model_management as _mm  # lazy
        Interrupted = getattr(_mm, "InterruptProcessingException", None) or type("_NoInterrupt", (Exception,), {})
    except Exception:
        Interrupted = type("_NoInterrupt", (Exception,), {})
    ff = resize_frames(first_frame.to("cpu", torch.float32)[..., :3][:1], W, H, "lanczos") if first_frame is not None else None
    cur = src.clone()
    joins: list[str] = []
    speeds: list[float] = []
    junctions: list[int] = []
    done_units = 0.0
    k_last = 0
    try:
        for k, p in enumerate(plan.passes):
            k_last = k
            t_pass = time.perf_counter()
            elapsed = time.perf_counter() - t_start
            eta = fmt_seconds((elapsed / done_units) * (sum(units_per) - done_units)) if done_units > 0 else fmt_seconds(planned)
            c = p.context
            lat_c = ltx_latent_t(c) if c else 0
            say(f"pass {k + 1}/{len(plan.passes)}: {p.total} frames = " + (f"{c} context + {p.new} new" if c else f"{p.new} new, from scratch") +
                f" (output frames {p.start}-{p.start + p.total - 1}) [ETA {eta}]")
            show(f"pass {k + 1}/{len(plan.passes)} encoding · ETA {eta}")
            tail = cur[-c:] if c else cur[:0]
            if init_on:
                new_part = init_frames(p.start + c, p.new)
            else:
                filler = tail[-1:] if c else (ff if ff is not None else torch.zeros((1, H, W, 3), dtype=torch.float32))
                new_part = filler.expand(p.new, -1, -1, -1)
            work = torch.cat([tail, new_part], dim=0).contiguous()
            if c == 0 and ff is not None:
                work = work.clone()
                work[0] = ff[0]
            if params.free_vram_before_vae:
                flush_vram()
            lat = encode_frames(vae, work, tiling).to("cpu", torch.float32)
            if int(lat.shape[2]) != p.tokens:
                raise RuntimeError(f"the VAE produced {int(lat.shape[2])} latent frames for {p.total} frames, expected {p.tokens}")
            mask = torch.ones((1, 1, int(lat.shape[2]), 1, 1), dtype=torch.float32)
            if lat_c:
                mask[:, :, :lat_c] = flex
            elif ff is not None:
                mask[:, :, :1] = max(0.0, 1.0 - float(params.first_frame_strength))
            guider = build_guider(model, pos, neg, float(params.cfg))
            piece = {"samples": lat, "noise_mask": mask}

            def on_step(st, tot, _k=k):
                el = time.perf_counter() - t_start
                show(f"pass {_k + 1}/{len(plan.passes)} step {st + 1}/{tot} · elapsed {fmt_seconds(el)}")

            show(f"pass {k + 1}/{len(plan.passes)} step 1/{n_steps}")
            outl = sample_latent(guider, piece, sampler, sig, int(params.seed) + k * 100000, preview=step_preview, on_step=on_step)
            del guider, piece
            show(f"pass {k + 1}/{len(plan.passes)} decoding")
            if params.free_vram_before_vae:
                flush_vram()
            dec = decode_latent(vae, outl, tiling)
            if int(dec.shape[0]) < p.total:
                raise RuntimeError(f"the VAE decoded {int(dec.shape[0])} frames, expected {p.total}")
            dec = dec[:p.total]
            if motion_video is not None and int(motion_video.shape[0]) > 0 and p.new > 1:
                ref_new = resize_frames(motion_segment(motion_video, p.start + c, p.new, True, int(params.motion_start)).to(torch.float32)[..., :3], W, H, "lanczos")
                speeds.append(_motion(dec[c:]) / max(1e-6, _motion(ref_new)))
            edge = c if int(params.decoded_edge) <= 0 else min(int(params.decoded_edge), c)
            cur = torch.cat([cur[:int(cur.shape[0]) - edge], dec[c - edge:]], dim=0) if c else dec
            if c:
                m_new = _motion(dec[c:])
                joins.append(f"pass {k + 1}: join step {_mad(dec[c - 1], dec[c]):.3f} vs a normal frame step of {m_new:.3f} in its new frames "
                             f"({_mad(dec[c - 1], dec[c]) / max(1e-6, m_new):.1f}x)")
                junctions.append(p.junction)
            done_units += units_per[k]
            say(f"  pass {k + 1} done in {fmt_seconds(time.perf_counter() - t_pass)}; clip is now {int(cur.shape[0])} frames ({int(cur.shape[0]) / fps:.1f} s)")
            if params.stage_prefix:
                _, summary = save_stage(f"{params.stage_prefix}_pass{k + 1:02d}", cur, None, None, fps, f"Video Continue LTX pass {k + 1}/{len(plan.passes)}", "fp16")
                say(f"  saved {summary}")
            if preview_on:
                try:
                    entry = params.preview_sink(dec if params.live_preview == PREVIEW_PASS else cur, None, f"pass{k + 1:02d}", fps)
                    if entry:
                        say(f"  preview: {entry.get('path', entry.get('filename'))}")
                except Exception as exc:
                    say(f"  preview not written: {exc}")
            del outl, dec
            free_vram_between_tiles()
    except Interrupted:
        if int(cur.shape[0]) > T0:
            say(f"INTERRUPTED after {k_last + 1} pass(es): the clip so far ({int(cur.shape[0])} frames) is kept")
            try:
                _, summary = save_stage(f"{params.stage_prefix or 'bs_continue_ltx'}_interrupted", cur, None, None, fps, "Video Continue LTX (interrupted)", "fp16")
                say(f"  saved {summary}")
            except Exception:
                pass
        raise
    frames = cur[:target].contiguous()
    new_frames = frames[T0:]
    for line in joins:
        say(line)
    if len(speeds) > 1:
        base = max(1e-6, speeds[0])
        rel = [x / base for x in speeds]
        say("speed vs the motion reference, pass by pass (relative to pass 1): " + ", ".join(f"{r:.2f}" for r in rel) +
            ("; a steady fall = the move is drifting away from the reference: lower motion_init_sigma (blur / gray keeping the look out)" if min(rel) < 0.85 else "; steady"))
    if int(frames.shape[0]) > 2:
        _, ctext = continuity_scan(frames, None, 3, junctions)
        say(ctext.replace("a section boundary", "a pass join"))
    elapsed = time.perf_counter() - t_start
    say(f"done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(planned)}): {T0} source frames + {int(new_frames.shape[0])} generated = "
        f"{int(frames.shape[0])} frames ({int(frames.shape[0]) / fps:.1f} s); measured {elapsed / max(1e-9, sum(units_per)):.3f} s per unit (feed it into seconds_per_unit)")
    show(f"done in {fmt_seconds(elapsed)}")
    return ExtendLTXResult(frames, new_frames, "\n".join(report), plan, len(plan.passes), planned)
