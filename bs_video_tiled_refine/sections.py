# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Long clips on the joint (Mixture of Diffusers) path: temporal SECTIONS, each refined as one latent with all
spatial windows fused at every step, chained with a locked overlap.

Why sections: a whole clip in one latent makes every DiT forward quadratic in frames (362 frames = 3x the
tokens of 124 = ~9x the attention cost). Sections of 124 frames (H3's training length) keep every forward
small; the overlap between consecutive sections (22 frames = 7 H3 tokens) is LOCKED with a temporal noise mask,
so the new section is denoised as a continuation of the previous result (temporal inpainting): no crossfade,
no seam in time. Crossfade and hard cut are available too.

Windows: the fewest that fit a VRAM budget. The budget is expressed in tokens per DiT forward (latent frames x
patches of the window), the quantity that actually drives VRAM and speed; the user picks a risk level and
lowers it after an OOM. With "unlimited" the whole frame is one window.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .adapters import VideoModelInfo
from .composite import paste_temporal_pixels
from .diagnostics import continuity_scan, seam_scan
from .families import Family
from .frame_grid import (TemporalChunk, frames_for_latent_t, h3_native_canvas, latent_index_for_frame, latent_overlap_for_frames,
                          latent_t_for_frames, plan_temporal_chunks, snap_frames)
from .nested import av_noise_mask, is_nested, make_nested, streams
from .planning import DEFAULT_SECONDS_PER_UNIT, attention_factor, fmt_seconds
from .sampling import build_guider, flush_vram, free_vram_between_tiles, has_lora, sample_latent
from .sigmas import describe_schedule, resolve_refine_sigmas, start_sigma_from_denoise
from .stages import save_stage
from .tier2_sampler import _t_positions, latent_tile_units, patch_model_with_tiling
from .vae_io import VaeTiling, decode_latent, encode_existing_video, encode_frames, pad_frames_to
from .weights import FUSE_METHODS


def _cond_set(cond: list, values: dict) -> list:
    """node_helpers.conditioning_set_values without importing ComfyUI: a copy of every entry with `values` merged."""
    out = []
    for item in cond:
        emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
        d.update(values)
        out.append([emb, d])
    return out


def guide_window(overlap: int, want: int) -> tuple[int, int]:
    """(first frame of the guide inside the section, its length) for a guide of at most `want` frames taken from the END of a
    `overlap`-frame lock. H3 guide clips must be 17k+5 frames long and start on a 17-frame block, so the length is snapped
    down to a valid one; `want` <= 0 (or nothing valid) uses the whole overlap. A short guide costs far fewer condition
    tokens: 22 frames are 7 tokens (~19% more tokens per forward on a 124-frame section), 5 frames are 2 (~5%)."""
    if overlap <= 0:
        return 0, 0
    want = int(want)
    if want <= 0 or want >= overlap:
        return 0, overlap
    for n in range(want, 0, -1):
        if n % 17 == 5 and (overlap - n) % 17 == 0:
            return overlap - n, n
    return 0, overlap


def section_conditioning(cond: list, start: int, end: int, guide_latent=None, guide_at: int = 0) -> list:
    """Conditioning for one temporal section of an H3 clip: whole-clip keyframes are re-indexed to the section (and dropped
    when they fall outside it); `guide_latent` ([1,24,t,h,w], the previous section's refined overlap frames encoded by the
    H3 VAE) is attached as a keyframe clip at index 0. H3 packs keyframe latents as CLEAN condition tokens that the DiT
    sees at every step, unlike a noise-mask lock whose frames are as noisy as the rest early in the trajectory."""
    out = []
    for item in cond:
        emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
        kfs = []
        for kf in (d.get("minimax_keyframes") or []):
            idx = int(kf.get("resolved_frame_index", 0))
            if start <= idx < end:
                nk = dict(kf)
                nk["resolved_frame_index"] = idx - start
                kfs.append(nk)
        if guide_latent is not None:
            span = frames_for_latent_t(int(guide_latent.shape[2]), Family.H3)   # frames covered by the guide tokens (7 tokens = 22 frames)
            kfs = ([{"resolved_frame_index": int(guide_at), "latent": guide_latent}]
                   + [k for k in kfs if not (int(guide_at) <= int(k["resolved_frame_index"]) < int(guide_at) + span)])
        d["minimax_keyframes"] = kfs if kfs else None
        out.append([emb, d])
    return out

VRAM_BUDGETS: dict[str, int] = {
    "conservative: 40k tokens per forward": 40_000,
    "normal: 80k tokens per forward": 80_000,
    "high: 120k tokens per forward (24 GB GPU, H3 int8)": 120_000,
    "extreme: 200k tokens per forward": 200_000,
    "unlimited: the whole frame is one window": 0,
}
VRAM_BUDGET_CHOICES = list(VRAM_BUDGETS)
WINDOW_MODES = ["fewest windows within the VRAM budget", "native canvas windows (H3 768p canvas, quality first)"]
CONTINUITY_MODES = ["lock overlap (temporal inpaint)", "crossfade", "none (hard cut)"]
TEMPORAL_MODES = ["joint windows (fused every step, no join)", "sequential sections (joined)"]


@dataclass
class WindowPlan:
    win_w: int
    win_h: int
    overlap: int
    cols: int
    rows: int
    tokens: int
    note: str = ""

    @property
    def count(self) -> int:
        return self.cols * self.rows

    def describe(self) -> str:
        return (f"{self.cols}x{self.rows} window(s) of {self.win_w}x{self.win_h} px, overlap {self.overlap} px, "
                f"{self.tokens:,} tokens per forward" + (f" ({self.note})" if self.note else ""))


def _ceil_to(x: float, align: int) -> int:
    return int(math.ceil(x / align)) * align


def tokens_per_forward(win_w: int, win_h: int, lat_frames: int, info: VideoModelInfo) -> int:
    unit = max(1, info.spatial) * max(1, info.patch_hw)   # pixels per DiT token side (H3: 32)
    return int(lat_frames) * int(math.ceil(win_w / unit)) * int(math.ceil(win_h / unit))


def _grid_counts(size: int, win: int, overlap: int) -> int:
    if win >= size:
        return 1
    return int(math.ceil((size - overlap) / max(1, win - overlap)))


def choose_windows(W: int, H: int, info: VideoModelInfo, lat_frames: int, max_tokens: int, min_overlap: int = 128,
                   mode: str = WINDOW_MODES[0]) -> WindowPlan:
    """Fewest windows whose tokens per forward fit `max_tokens` (0 = unlimited: one window). Among the layouts with
    the same window count the one with the fewest tokens wins. `native canvas` mode uses H3's 768p canvas of the
    frame aspect as the window (the shape the model was trained on) and reports if it exceeds the budget."""
    align = info.align_px
    W, H = int(W), int(H)
    ov = max(0, _ceil_to(min_overlap, align)) if min_overlap > 0 else 0
    if mode != WINDOW_MODES[0] and info.family == Family.H3:
        nw, nh = h3_native_canvas(W, H)
        win_w, win_h = min(W, nw), min(H, nh)
        cols, rows = _grid_counts(W, win_w, ov), _grid_counts(H, win_h, ov)
        tokens = tokens_per_forward(win_w, win_h, lat_frames, info)
        note = "native canvas"
        if max_tokens > 0 and tokens > max_tokens:
            note += f", ABOVE the budget of {max_tokens:,} tokens: lower section_frames or pick a higher vram_budget"
        return WindowPlan(win_w, win_h, ov if (cols > 1 or rows > 1) else 0, cols, rows, tokens, note)
    whole = tokens_per_forward(W, H, lat_frames, info)
    if max_tokens <= 0 or whole <= max_tokens:
        return WindowPlan(W, H, 0, 1, 1, whole, "whole frame, no fusion needed")
    best: Optional[WindowPlan] = None
    for n in range(2, 65):
        for cols in range(1, n + 1):
            if n % cols:
                continue
            rows = n // cols
            win_w = W if cols == 1 else min(W, _ceil_to((W + (cols - 1) * ov) / cols, align))
            win_h = H if rows == 1 else min(H, _ceil_to((H + (rows - 1) * ov) / rows, align))
            if (cols > 1 and win_w <= ov) or (rows > 1 and win_h <= ov):
                continue
            # the layout must really tile the frame with these counts
            if _grid_counts(W, win_w, ov) != cols or _grid_counts(H, win_h, ov) != rows:
                continue
            tokens = tokens_per_forward(win_w, win_h, lat_frames, info)
            if tokens > max_tokens:
                continue
            cand = WindowPlan(win_w, win_h, ov, cols, rows, tokens, f"fewest windows under {max_tokens:,} tokens")
            if best is None or cand.tokens < best.tokens:
                best = cand
        if best is not None:
            return best
    raise ValueError(f"no window layout fits {max_tokens:,} tokens per forward for {W}x{H} x {lat_frames} latent frames: "
                     f"use fewer frames per section or a higher vram_budget")


def trim_last_section(chunks: list, T_valid: int, overlap: int, fam: Family, temporal) -> list:
    """The generic chunk planner pins the last chunk to the END of the clip, so it can overlap the previous one by far more
    than `overlap` (362 frames in 124/22 sections: 0-124, 102-226, 204-328, then 238-362 with 90 frames locked = 90 frames
    recomputed for 34 new ones). Here the last section is shortened to the smallest grid-valid length that covers the
    remaining frames plus the normal overlap (306-362: 56 frames, 22 locked)."""
    if len(chunks) < 2 or overlap <= 0:
        return chunks
    prev, last = chunks[-2], chunks[-1]
    if last.overlap_prev <= overlap:
        return chunks
    remaining = T_valid - prev.end
    if remaining <= 0:
        return chunks[:-1]
    length = snap_frames(remaining + overlap, fam, "up", temporal)
    start = T_valid - length
    ov = prev.end - start
    if start <= prev.start or ov <= 0 or ov >= length or snap_frames(ov, fam, "up", temporal) != ov:
        return chunks
    return chunks[:-1] + [TemporalChunk(last.index, start, T_valid, ov)]


@dataclass
class SectionParams:
    section_frames: int = 124
    section_overlap: int = 22
    continuity: str = CONTINUITY_MODES[0]
    vram_budget: str = VRAM_BUDGET_CHOICES[2]
    window_mode: str = WINDOW_MODES[0]
    min_overlap: int = 128
    denoise: float = 0.6
    start_sigma: float = 0.0
    steps: int = 5
    scheduler: str = "model_curve"
    cfg: float = 1.0
    fuse_method: str = "pyramid"
    seed: int = 0
    model_family: str = "auto"
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True   # unload every model before each section's VAE encode / decode (the DiT pages back in seconds)
    h3_guide: bool = True               # H3: the overlap frames also enter as a clean keyframe guide clip (fl2v conditioning), not only as a noise-mask lock
    h3_guide_frames: int = 5            # how many of the overlap frames the guide covers (0 = all of them; fewer = fewer condition tokens)
    temporal_mode: str = TEMPORAL_MODES[0]   # joint: ONE sampling, temporal windows fused at every step (no join at all)
    shared_noise: bool = True           # one noise field for the whole clip, sliced per section: overlapping frames start from the same noise
    overlap_blend: int = 0              # frames the crossfade spans at the END of the overlap (0 = the whole overlap)
    dry_run: bool = False
    stage_prefix: str = ""
    seconds_per_unit: float = DEFAULT_SECONDS_PER_UNIT
    progress_text: object = None
    preview: bool = True


@dataclass
class SectionResult:
    frames: torch.Tensor
    report: str
    sections: int = 0
    windows: int = 0
    window_plan: Optional[WindowPlan] = None
    planned_seconds: float = 0.0
    section_ranges: list = field(default_factory=list)


def run_sectioned(model, vae, positive, negative, sampler, frames: torch.Tensor, info: VideoModelInfo, params: SectionParams,
                  sigmas=None) -> SectionResult:
    if params.continuity not in CONTINUITY_MODES:
        raise ValueError(f"continuity must be one of {CONTINUITY_MODES}")
    if params.fuse_method not in FUSE_METHODS:
        raise ValueError(f"fuse_method must be one of {FUSE_METHODS}")
    if params.vram_budget not in VRAM_BUDGETS:
        raise ValueError(f"vram_budget must be one of {VRAM_BUDGET_CHOICES}")
    report: list[str] = []
    t_start = time.perf_counter()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS Video Sectioned Refine] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    fam = info.family
    frames = frames.to("cpu", torch.float32)[..., :3]
    T, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    if W % info.align_px or H % info.align_px:
        raise ValueError(f"frames are {W}x{H}: both must be multiples of {info.align_px} px for this model (resize them first)")
    T_valid = snap_frames(T, fam, "up", info.temporal)
    padded = pad_frames_to(frames, T_valid) if T_valid != T else frames
    if params.temporal_mode not in TEMPORAL_MODES:
        raise ValueError(f"temporal_mode must be one of {TEMPORAL_MODES}")
    chunks = plan_temporal_chunks(T_valid, int(params.section_frames), int(params.section_overlap), fam, info.temporal)
    chunks = trim_last_section(chunks, T_valid, chunks[1].overlap_prev if len(chunks) > 1 else 0, fam, info.temporal)
    joint = params.temporal_mode == TEMPORAL_MODES[0] and len(chunks) > 1
    t_tile = t_ov = 0
    win_frames = chunks[0].length
    if joint:
        t_tile = latent_t_for_frames(chunks[0].length, fam, info.temporal)
        t_ov = latent_overlap_for_frames(chunks[1].overlap_prev, fam, info.temporal)
        chunks = [TemporalChunk(0, 0, T_valid, 0)]        # one sampling over the whole clip
    sec_len = chunks[0].length
    lat_frames = latent_t_for_frames(sec_len, fam, info.temporal)
    n_tw = len(_t_positions(lat_frames, t_tile, t_ov)) if joint else 1
    budget = VRAM_BUDGETS[params.vram_budget]
    wp = choose_windows(W, H, info, t_tile if joint else lat_frames, budget, int(params.min_overlap), params.window_mode)
    steps = int(params.steps)
    say(info.describe())
    say(f"source {W}x{H}, {T} frames" + (f" (padded to {T_valid} on the model grid)" if T_valid != T else ""))
    ov_frames = chunks[1].overlap_prev if len(chunks) > 1 else 0
    ov_lat = latent_t_for_frames(ov_frames, fam, info.temporal) if ov_frames > 0 else 0
    if joint:
        say(f"JOINT temporal windows: the whole {T_valid}-frame clip is denoised ONCE, as {n_tw} temporal window(s) of {t_tile} latent frames "
            f"({win_frames} frames) overlapping by {t_ov} latent frames, fused at EVERY step together with the spatial windows: there is no "
            f"join to hide, no lock, no crossfade and no guide")
    say(f"{len(chunks)} section(s) of {sec_len} frames" + (f" (last one {chunks[-1].length})" if len(chunks) > 1 and chunks[-1].length != sec_len else "") +
        (f", overlap {ov_frames} frames = {ov_lat} latent frames, continuity: {params.continuity}" if len(chunks) > 1 else ""))
    if params.free_vram_before_vae:
        say("VRAM is emptied before every VAE encode / decode (the DiT pages back in for the sampling): 4K frames need the whole card for the VAE")
    say(f"windows: {wp.describe()}; vram_budget '{params.vram_budget}'")
    if len(chunks) > 1 and not joint and fam == Family.H3 and T_valid <= 362:
        full_lat = latent_t_for_frames(T_valid, fam, info.temporal)
        try:
            whole = choose_windows(W, H, info, full_lat, budget, int(params.min_overlap), params.window_mode)
        except ValueError:
            whole = None
        if whole is not None:
            say(f"NOTE: this clip ({T_valid} frames) fits H3's trained range in ONE section. Set section_frames to {T_valid} or more and "
                f"the whole clip is denoised as a single latent with {whole.cols}x{whole.rows} spatial window(s) of "
                f"{whole.win_w}x{whole.win_h} ({whole.tokens:,} tokens per forward, still within the budget): no temporal join at all, "
                f"no lock, no crossfade, for a similar cost ({whole.count} windows x steps instead of {len(chunks)} x {wp.count})")
    # schedule on the model curve
    ms = model.get_model_object("model_sampling")
    start = start_sigma_from_denoise(ms, params.denoise) if params.denoise > 0 else params.start_sigma
    if params.denoise > 0:
        say(f"denoise {params.denoise:g} on this model's curve = start_sigma {start:.4f}")
    if start <= 0:
        raise ValueError("set denoise (> 0) or start_sigma (> 0)")
    sig = resolve_refine_sigmas(sigmas, start, info.is_const, model_sampling=ms, refine_steps=steps, scheduler=params.scheduler,
                                from_denoise=params.denoise > 0)
    say(f"schedule ({steps} steps, {params.scheduler}): {describe_schedule(sig)}")
    if not params.scheduler.startswith("distilled") and has_lora(model):
        try:
            grid_low = float(ms.percent_to_sigma(1.0 - 1.0 / 8))
        except Exception:
            grid_low = 0.0
        low = [float(x) for x in sig[:-1] if float(x) < grid_low - 1e-6]
        if low:
            say(f"WARNING: a LoRA is applied and {len(low)} of {int(sig.numel()) - 1} evaluations fall below sigma {grid_low:.3f} (the 8-step "
                f"distillation grid): a turbo LoRA gives a woven texture there. Use scheduler distilled_8")
    # cost: forwards x units x attention factor, plus one encode + one decode per section
    n_steps = int(sig.numel()) - 1
    win_mp = wp.win_w * wp.win_h / 1e6
    fwd_units = win_mp * (win_frames if joint else sec_len)
    af = attention_factor(wp.tokens)
    per_section = wp.count * n_tw * n_steps * fwd_units * af + 2.0 * (W * H / 1e6) * sec_len
    planned = per_section * len(chunks) * params.seconds_per_unit
    n_win = wp.count * n_tw
    say(f"plan: {len(chunks)} x {n_win} window(s) ({wp.count} spatial x {n_tw} temporal) x {n_steps} steps = "
        f"{len(chunks) * n_win * n_steps} DiT forwards of {wp.tokens:,} tokens (attention factor x{af:.2f}), "
        f"{len(chunks) * 2} VAE calls -> ~{fmt_seconds(planned)} at {params.seconds_per_unit:g} s/unit")
    if params.dry_run:
        say("dry run: nothing sampled, the input frames are returned unchanged")
        show(f"dry run: ~{fmt_seconds(planned)} planned")
        return SectionResult(frames, "\n".join(report), len(chunks), wp.count, wp, planned, [(c.start, c.end) for c in chunks])
    if params.flush_first:
        before, after = flush_vram()
        say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
    lock_mode_pre = params.continuity == CONTINUITY_MODES[0]

    Hl, Wl = H // max(1, info.spatial), W // max(1, info.spatial)
    tw, th = latent_tile_units(wp.win_w, info), latent_tile_units(wp.win_h, info)
    ov_cells = max(0, int(round(wp.overlap / max(1, info.spatial))))
    m, _ = patch_model_with_tiling(model, info, tw, th, ov_cells, t_tile, t_ov, params.fuse_method)
    guide_on = bool(params.h3_guide) and fam == Family.H3 and lock_mode_pre and len(chunks) > 1 and ov_frames > 0
    guide_at, guide_len = guide_window(ov_frames, params.h3_guide_frames) if guide_on else (0, 0)
    if guide_on:
        g_tok = latent_t_for_frames(guide_len, fam, info.temporal)
        say(f"H3 guide: {guide_len} of the {ov_frames} overlap frames of every section after the first also enter as a clean keyframe clip "
            f"({g_tok} condition tokens at section frame {guide_at}, fl2v) the model sees at EVERY step; the noise-mask lock alone is as "
            f"noisy as the new frames early on. Condition tokens are added to every forward: a shorter guide (h3_guide_frames) is cheaper")
    if params.h3_guide and fam == Family.H3 and len(chunks) > 1 and ov_frames > 0 and not lock_mode_pre:
        say("H3 guide needs continuity = lock overlap; not used with crossfade / hard cut")
    tiling = VaeTiling(params.tiled_vae)
    out = padded.clone()
    done_units = 0.0
    lock_mode = lock_mode_pre
    global_noise: Optional[torch.Tensor] = None
    total_lat = latent_t_for_frames(T_valid, fam, info.temporal)
    if params.shared_noise and len(chunks) > 1:
        gen = torch.Generator(device="cpu").manual_seed(int(params.seed))
        global_noise = torch.randn((1, info.latent_channels, total_lat, Hl, Wl), generator=gen, dtype=torch.float32)
        say(f"shared noise: one {total_lat}-frame latent noise field for the whole clip, sliced per section, so the overlapping "
            f"frames of two sections start from the SAME noise and follow the same trajectory")

    def eta(extra: float = 0.0) -> str:
        elapsed = time.perf_counter() - t_start
        done = done_units + extra
        if done <= 0:
            return f"elapsed {fmt_seconds(elapsed)}, ETA ~{fmt_seconds(planned)}"
        rate = elapsed / done
        return f"elapsed {fmt_seconds(elapsed)}, ETA {fmt_seconds(rate * max(0.0, per_section * len(chunks) - done))}"

    for k, ch in enumerate(chunks):
        t_sec = time.perf_counter()
        ov = ch.overlap_prev if k > 0 else 0
        if ch.length != sec_len:
            say(f"  (section {k + 1} is {ch.length} frames: the clip end plus the overlap)")
        sec = padded[ch.start:ch.end].clone()
        locked_lat = 0
        if k > 0 and ov > 0 and lock_mode:
            sec[:ov] = out[ch.start:ch.start + ov]              # the refined tail of the previous section
            locked_lat = latent_t_for_frames(ov, fam, info.temporal)
        blend_n = (ov if int(params.overlap_blend) <= 0 else max(1, min(int(params.overlap_blend), ov))) if ov else 0
        say(f"section {k + 1}/{len(chunks)}: frames {ch.start}-{ch.end}" +
            (f", first {ov} frames locked ({locked_lat} latent frames) as the continuation context, crossfaded over the last {blend_n}" if locked_lat else
             (f", crossfade over {ov} frames" if (k > 0 and ov > 0 and params.continuity == CONTINUITY_MODES[1]) else "")) + f" [{eta()}]")
        show(f"section {k + 1}/{len(chunks)} encoding · {eta()}")
        if params.free_vram_before_vae:
            flush_vram()
        lat, _ = encode_existing_video(vae, sec, info, params.tiled_vae)
        samples = lat["samples"]
        pos_k, neg_k = positive, negative
        if fam == Family.H3:
            guide = None
            if guide_on and k > 0 and ov > 0 and guide_len > 0:
                g0 = ch.start + guide_at
                guide = encode_frames(vae, out[g0:g0 + guide_len], VaeTiling(params.tiled_vae)).to("cpu", torch.float32)
                say(f"  guide clip: {guide_len} refined frames -> {int(guide.shape[2])} clean keyframe tokens at section frame {guide_at}")
            pos_k = section_conditioning(positive, ch.start, ch.end, guide, guide_at)
            neg_k = section_conditioning(negative, ch.start, ch.end, guide, guide_at)
        guider = build_guider(m, pos_k, neg_k, float(params.cfg))
        if is_nested(samples):
            v, a = streams(samples)
            vm = torch.ones_like(v)
            if locked_lat:
                vm[:, :, :locked_lat] = 0.0
            mask = av_noise_mask(v, a, vm, 0.0)
        else:
            mask = torch.ones_like(samples)
            if locked_lat:
                mask[:, :, :locked_lat] = 0.0
        piece = {"samples": samples, "noise_mask": mask}
        seed_k = int(params.seed) + k * 100000
        sec_units = wp.count * n_tw * fwd_units * af

        def on_step(st, tot, _k=k):
            show(f"section {_k + 1}/{len(chunks)} step {st + 1}/{tot} ({wp.count} windows fused) · {eta(sec_units * (st + 1) / max(1, tot))}")

        show(f"section {k + 1}/{len(chunks)} step 1/{n_steps} ({wp.count} windows fused) · {eta()}")
        noise_k = None
        if global_noise is not None:
            t0 = latent_index_for_frame(ch.start, fam, info.temporal)
            v0 = streams(samples)[0] if is_nested(samples) else samples
            t_len = int(v0.shape[2])
            if t0 + t_len <= int(global_noise.shape[2]) and tuple(global_noise.shape[-2:]) == tuple(v0.shape[-2:]):
                nv = global_noise[:, :, t0:t0 + t_len].clone()
                if is_nested(samples):
                    a0 = streams(samples)[1]
                    ga = torch.Generator(device="cpu").manual_seed(int(params.seed) + 999 + k)
                    noise_k = make_nested([nv, torch.randn(a0.shape, generator=ga, dtype=torch.float32)])
                else:
                    noise_k = nv
        outl = sample_latent(guider, piece, sampler, sig, seed_k, preview=params.preview, on_step=on_step, noise=noise_k)
        video = streams(outl)[0] if is_nested(outl) else outl
        show(f"section {k + 1}/{len(chunks)} decoding · {eta(sec_units)}")
        del outl
        if params.free_vram_before_vae:
            flush_vram()
        dec = decode_latent(vae, video, tiling)
        if dec.shape[0] != ch.length:
            dec = pad_frames_to(dec, ch.length)[:ch.length]
        if k == 0 or ov == 0:
            out[ch.start:ch.end] = dec
        elif params.continuity == CONTINUITY_MODES[2]:
            out[ch.start + ov:ch.end] = dec[ov:]                       # hard cut: keep the previous section over the overlap
        else:
            # lock overlap AND crossfade end here: the new section's own take on the overlap is faded in, so the first frame
            # after the overlap is already 100% this section. Pasting the previous section over the whole overlap and then
            # switching (what v0.10-0.11.2 did with the lock) put a hard cut exactly at overlap end, the jump the user saw.
            blend = ov if int(params.overlap_blend) <= 0 else max(1, min(int(params.overlap_blend), ov))
            keep = ov - blend                       # overlap frames kept from the previous section before the fade starts
            paste_temporal_pixels(out, dec[keep:], ch.start + keep, blend)
        done_units += sec_units + 2.0 * (W * H / 1e6) * sec_len
        if params.stage_prefix:
            path, summary = save_stage(f"{params.stage_prefix}_sec{k + 1:02d}", out[ch.start:min(ch.end, T)], None, None, 24.0,
                                       f"section {k + 1}/{len(chunks)} frames {ch.start}-{min(ch.end, T)}", "fp16")
            say(f"  saved {summary}")
        say(f"  section {k + 1} done in {fmt_seconds(time.perf_counter() - t_sec)} [{eta()}]")
        del video, dec, lat, piece, mask, guider
        free_vram_between_tiles()
    del m
    bounds = [c.start for c in chunks[1:]] + [c.start + c.overlap_prev for c in chunks[1:]]
    _, ctext = continuity_scan(out[:T], frames[:T], 3, bounds)
    say(ctext)
    if wp.count > 1:
        mid = int(out.shape[0]) // 2
        say(seam_scan(out[mid], frames[mid] if frames.shape[1:] == out.shape[1:] else None))
    elapsed = time.perf_counter() - t_start
    total_units = per_section * len(chunks)
    say(f"done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(planned)}); measured {elapsed / max(1e-9, total_units):.3f} s per unit "
        f"(attention-corrected; feed this into seconds_per_unit)")
    show(f"done in {fmt_seconds(elapsed)}")
    return SectionResult(out[:T].contiguous(), "\n".join(report), len(chunks), wp.count, wp, planned, [(c.start, c.end) for c in chunks])
