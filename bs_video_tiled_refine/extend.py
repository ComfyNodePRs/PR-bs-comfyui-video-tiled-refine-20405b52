# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Video Continue on MiniMax H3: extend a clip seamlessly, pass after pass, up to a target duration.

The one-sided sibling of the Video Bridge. Every pass is ONE H3 generation of `generation_frames` frames whose first
`context` frames are the tail of the clip so far (whole 17-frame VAE clips, locked with a noise mask), and the rest is
new; the pass's decode replaces the clip's tail (the join lives inside one decode, as in the NKD bridge recipe), the
next pass starts from the new tail, and so on until the clip is `total_seconds` long. Spatial windows by the VRAM
budget, the audio continued the same way. A minute of moving background is 13 passes of 124 frames with 17 frames of
context, all in one prompt.

References per pass: by default the node builds the conditioning itself (the source's last frame as `<Picture 1>`, a
short tail clip as `<Video 1>`: the camera's real speed and look). With `add_current_tail` the tail is the clip's
CURRENT tail, rebuilt every pass, so the speed cue follows the clip. Reference SETS (the chainable Video Continue
Reference Set node: images, videos with their soundtracks, audios, an optional prompt of their own) can be handed in
and are used one per pass, sequentially, at random or shuffled, so a long shot can change what it looks at.
"""
from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .adapters import VideoModelInfo
from .bridge import (GUIDE_AUTO, GUIDE_MODES, GUIDE_OFF, GUIDE_ON, _mad, _motion, _placeholder_fill, _rms, audio_segment, bridge_schedule,
                     core_inpaint_injects_clean, decode_audio, encode_audio, guide_length, head_context_frames, reference_rows)
from .diagnostics import continuity_scan, seam_scan
from .families import Family
from .frame_grid import H3_FPS, h3_align_frame_count, h3_audio_range, h3_audio_t, h3_native_canvas, h3_video_latent_t
from .nested import is_nested, make_nested, streams
from .planning import DEFAULT_SECONDS_PER_UNIT, attention_factor, fmt_seconds
from .preview import PREVIEW_MODES, PREVIEW_OFF, PREVIEW_PASS, PREVIEW_SO_FAR
from .sampling import build_guider, flush_vram, free_vram_between_tiles, has_lora, sample_latent
from .seedvr2 import gaussian_blur_frames
from .sections import VRAM_BUDGETS, VRAM_BUDGET_CHOICES, WINDOW_MODES, WindowPlan, _cond_set, choose_windows
from .sigmas import DISTILLED, MODEL_CURVE, describe_schedule, resolve_refine_sigmas, start_sigma_from_denoise
from .stages import save_stage
from .tier2_sampler import latent_tile_units, patch_model_with_tiling
from .vae_io import VaeTiling, decode_latent, encode_frames, resize_frames
from .weights import FUSE_METHODS

H3_CLIP = 17
H3_CLIP_TOKENS = 5
H3_MAX_TRAINED_FRAMES = 362

EXTEND_CONTEXT_PRESETS: dict[str, Optional[int]] = {
    "short: 17 frames (5 tokens, ~0.7 s)": 17,
    "normal: 34 frames (10 tokens, ~1.4 s)": 34,
    "long: 51 frames (15 tokens, ~2.1 s)": 51,
    "custom: context_frames (17k)": None,
}
EXTEND_CONTEXT_CHOICES = list(EXTEND_CONTEXT_PRESETS)
XREF_NONE = "none: prompt only"
XREF_FRAME = "source last frame (<Picture 1>)"
XREF_TAIL = "source last frame + tail clip as <Video 1> (camera speed; ref_tail_frames)"
XREF_WHOLE = "source last frame + the whole source as <Video 1> (costs as much as a pass)"
XREF_MODES = [XREF_NONE, XREF_FRAME, XREF_TAIL, XREF_WHOLE]
ORDER_SEQUENTIAL = "sequential: set 1, 2, ... then 1 again"
ORDER_RANDOM = "random: one set per pass, seeded"
ORDER_SHUFFLE = "shuffle: every set once before repeating"
REF_ORDERS = [ORDER_SEQUENTIAL, ORDER_RANDOM, ORDER_SHUFFLE]
REF_SETS_TYPE = "BS_H3_REF_SETS"


@dataclass
class ExtendPass:
    index: int
    start: int          # first frame of the working clip in the OUTPUT (= where the context begins)
    context: int
    total: int          # generation length (17k+5)
    tokens: int

    @property
    def new(self) -> int:
        return self.total - self.context

    @property
    def junction(self) -> int:
        """Output frame index of the first new frame of this pass."""
        return self.start + self.context


@dataclass
class ExtendPlan:
    source_frames: int
    target_frames: int
    context: int
    passes: list[ExtendPass] = field(default_factory=list)

    @property
    def final_frames(self) -> int:
        return self.passes[-1].start + self.passes[-1].total if self.passes else self.source_frames

    def describe(self) -> str:
        if not self.passes:
            return f"the source is already {self.source_frames} frames, at or above the target of {self.target_frames}: nothing to generate"
        gens = sorted({p.total for p in self.passes if p.context}, reverse=True) or [self.passes[0].total]
        first = (f"pass 1 generates {self.passes[0].total} frames FROM SCRATCH (no source: no context), then " if self.passes[0].context == 0 else "")
        return (f"{len(self.passes)} pass(es): {first}each one an H3 generation of {'/'.join(str(g) for g in gens)} frames = {self.context} frames of the "
                f"clip so far (locked, {H3_CLIP_TOKENS * (self.context // H3_CLIP)} tokens) + {'/'.join(str(g - self.context) for g in gens)} new; "
                f"{self.source_frames} source frames -> {self.final_frames} generated frames, cropped to the target {self.target_frames} "
                f"({self.target_frames / H3_FPS:.1f} s)")


def plan_extend(source_frames: int, target_frames: int, context_frames: int, generation_frames: int) -> ExtendPlan:
    """Passes needed to grow `source_frames` to `target_frames`: every pass generates `generation_frames` (17k+5) of which the first
    `context` (whole 17-frame clips) are the tail of the clip so far; the last pass is shortened to the smallest generation that
    reaches the target, and the result is cropped to it. With no source (0 frames) the first pass generates from scratch, without
    a context, and the passes after it continue it."""
    ctx = head_context_frames(context_frames)
    gen = h3_align_frame_count(int(generation_frames))
    if gen < ctx + H3_CLIP:
        raise ValueError(f"generation_frames {gen} leaves nothing to generate after a {ctx}-frame context: set it to at least {h3_align_frame_count(ctx + H3_CLIP)}")
    if 0 < source_frames < ctx:
        raise ValueError(f"the source has {source_frames} frames, the context needs {ctx}")
    plan = ExtendPlan(int(source_frames), int(target_frames), ctx)
    cur = int(source_frames)
    k = 0
    while cur < plan.target_frames:
        c = ctx if cur > 0 else 0                     # a clip generated from scratch: its first pass has nothing to continue
        remaining = plan.target_frames - cur
        total = gen if gen - c <= remaining else h3_align_frame_count(c + remaining)
        if total - c < 1:
            total = h3_align_frame_count(c + 1)
        plan.passes.append(ExtendPass(k, cur - c, c, total, h3_video_latent_t(total)))
        cur += total - c
        k += 1
        if k > 512:
            raise ValueError("too many passes: raise generation_frames or lower total_seconds")
    return plan


# ----------------------------------------------------------------------------- reference sets
def make_reference_set(prompt: str = "", images=(), videos=(), video_audios=(), audios=()) -> dict:
    """One set of reference material for one pass, the shape the Video Continue Reference Set node emits. `video_audios[i]` is the
    soundtrack of `videos[i]` (None when it has none)."""
    videos = [v for v in videos if v is not None]
    va = list(video_audios) + [None] * max(0, len(videos) - len(video_audios))
    return {"prompt": str(prompt or ""), "images": [i for i in images if i is not None], "videos": videos, "video_audios": va[:len(videos)],
            "audios": [a for a in audios if a is not None]}


def make_conditioning_set(conditioning, label: str = "") -> dict:
    """A set that IS a ready conditioning (e.g. the positive of the core MiniMax H3 Reference to Video node, references included)."""
    return {"kind": "conditioning", "conditioning": conditioning, "prompt": "", "label": str(label or ""), "images": [], "videos": [],
            "video_audios": [], "audios": []}


def unnamed_reference_blocks(vae, clips: list[torch.Tensor], length: int) -> list[dict]:
    """`minimax_refs` video blocks for clips added at the DiT level only (no text tokens name them): the same geometry the core
    Reference to Video node gives a reference video (its 768p canvas, or its own size when smaller), cropped to `length` and 17k+5."""
    blocks = []
    for frames in clips:
        if frames is None or int(frames.shape[0]) < 5:
            continue
        f = frames[..., :3]
        vh, vw = int(f.shape[1]), int(f.shape[2])
        cw, ch = h3_native_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw, ch = max(32, round(vw / 32) * 32), max(32, round(vh / 32) * 32)
        if (cw, ch) != (vw, vh):
            f = resize_frames(f, cw, ch, "lanczos")
        n = min(int(f.shape[0]), int(length))
        while n % 17 != 5:
            n -= 1
        if n < 5:
            continue
        z = encode_frames(vae, f[:n].contiguous()).to("cpu", torch.float32)
        blocks.append({"kind": "video", "latent_t": int(z.shape[2]), "latent_h": ch // 16, "latent_w": cw // 16, "ref_audio_t": 0,
                       "latent": z, "audio_latent": None})
    return blocks


def with_unnamed_references(cond, blocks: list[dict]):
    """A copy of a conditioning with reference blocks appended to its `minimax_refs`."""
    if not blocks:
        return cond
    out = []
    for item in cond:
        emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
        d["minimax_refs"] = list(d.get("minimax_refs") or []) + list(blocks)
        out.append([emb, d])
    return out


def describe_reference_set(rs: dict) -> str:
    if rs.get("kind") == "conditioning":
        rows, n_img, n_vid = reference_rows(rs.get("conditioning") or [])
        return (f"conditioning{(' ' + repr(rs['label'])) if rs.get('label') else ''}: " +
                (f"{n_img} image(s) + {n_vid} video(s) of references" if (n_img or n_vid) else "no references, prompt only"))
    parts = []
    if rs.get("images"):
        parts.append(f"{len(rs['images'])} image(s)")
    if rs.get("videos"):
        n_snd = sum(1 for a in rs.get("video_audios", []) if a is not None)
        parts.append(f"{len(rs['videos'])} video(s)" + (f" ({n_snd} with soundtrack)" if n_snd else ""))
    if rs.get("audios"):
        parts.append(f"{len(rs['audios'])} audio(s)")
    return ", ".join(parts) if parts else "no material"


def pass_set_index(k: int, n_sets: int, order: str, seed: int) -> int:
    """Which reference set pass `k` uses: round robin, a seeded draw, or a seeded permutation per round of n passes."""
    if n_sets <= 1:
        return 0
    if order == ORDER_RANDOM:
        return random.Random(int(seed) * 7919 + k).randrange(n_sets)
    if order == ORDER_SHUFFLE:
        rnd, pos = divmod(k, n_sets)
        perm = list(range(n_sets))
        random.Random(int(seed) * 7919 + rnd).shuffle(perm)
        return perm[pos]
    return k % n_sets


def tail_clip(frames: torch.Tensor, want: int) -> torch.Tensor:
    """The last `want` frames (snapped to 17k+5, capped at the clip) of a clip: a reference VIDEO for the core node."""
    n = min(int(frames.shape[0]), max(5, int(want)))
    n = ((n - 5) // 17) * 17 + 5 if n >= 5 else n
    return frames[-n:].contiguous()


def motion_segment(motion: torch.Tensor, start: int, length: int, sync: bool, offset: int = 0) -> torch.Tensor:
    """The slice of a long motion reference video that a pass sees. `sync`: the reference frames that sit on the same output frames as the
    pass's working clip (`start`, `length`; context included, so the overlap matches too), wrapping around when the reference is
    shorter (a 40 s reference drives a minute by looping). Not synced: the reference from `offset`, as in a plain H3 inference."""
    n = int(motion.shape[0])
    if n == 0:
        return motion
    if sync:
        idx = torch.tensor([(int(offset) + int(start) + i) % n for i in range(int(length))], dtype=torch.long)
        return motion.index_select(0, idx).contiguous()
    return motion[int(offset) % n:int(offset) % n + int(length)].contiguous()


def scale_clip(frames: torch.Tensor, scale: float) -> torch.Tensor:
    """A reference video at `scale` of its size (multiples of 32 px, at least 32). The core Reference to Video node keeps a reference
    video at its own size when it is smaller than the 768p canvas, so a 0.5x reference costs a quarter of the rows on every forward."""
    s = float(scale)
    if s >= 0.999 or frames.shape[0] == 0:
        return frames
    H, W = int(frames.shape[1]), int(frames.shape[2])
    w = max(32, int(round(W * s / 32)) * 32)
    h = max(32, int(round(H * s / 32)) * 32)
    if (w, h) == (W, H):
        return frames
    return resize_frames(frames, w, h, "lanczos")


def percent_for_sigma(model_sampling, sigma: float) -> float:
    """The schedule percent (0 = sigma max, 1 = sigma 0) at which the model's curve passes `sigma` (bisection on percent_to_sigma)."""
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if float(model_sampling.percent_to_sigma(mid)) > sigma:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def motion_init_schedule(model_sampling, steps: int, scheduler: str, denoise: float, sigmas=None, start_sigma: float = 0.0) -> tuple[torch.Tensor, float]:
    """A KSampler-style partial schedule: `steps` steps from the sigma where `denoise` of the model's curve starts (or from `start_sigma`
    itself when given), down to 0. simple / model_curve / distilled_*: uniform in timestep from that point (what the few-step LoRAs
    are trained on); another core scheduler: the last steps of a steps/denoise schedule, as KSampler does. A sigmas input is cut at
    the start sigma."""
    if start_sigma and float(start_sigma) > 0.0:
        start = float(min(0.99999, max(1e-4, start_sigma)))
        p0 = percent_for_sigma(model_sampling, start)
        d = 1.0 - p0
    else:
        d = float(max(0.05, min(1.0, denoise)))
        start = float(start_sigma_from_denoise(model_sampling, d))
        p0 = 1.0 - d
    if sigmas is not None:
        return resolve_refine_sigmas(sigmas, start, True), start
    steps = max(1, int(steps))
    if d >= 1.0:
        return bridge_schedule(model_sampling, steps, scheduler), 1.0
    if scheduler in DISTILLED or scheduler == MODEL_CURVE or scheduler == "simple" or not scheduler:
        out = [float(model_sampling.percent_to_sigma(p0 + (1.0 - p0) * i / steps)) for i in range(steps)] + [0.0]
        out[0] = start
        return torch.tensor(out, dtype=torch.float32), start
    import comfy.samplers  # lazy
    total = max(steps + 1, int(round(steps / d)))
    full = comfy.samplers.calculate_sigmas(model_sampling, scheduler, total).detach().float().flatten().cpu()
    out = full[-(steps + 1):].clone()
    return out, float(out[0].item())


_WRONG_TAGS = re.compile(r"<\s*(Image|Img|Photo|Frame|Clip|Movie|Sound)\s*\d+\s*>", re.IGNORECASE)


def tag_warning(text: str) -> str:
    """H3's reference tags are <Picture i>, <Video k> and <Audio j>: anything else in that shape names nothing."""
    found = sorted({m.group(0) for m in _WRONG_TAGS.finditer(str(text or ""))})
    if not found:
        return ""
    return (f"WARNING: {', '.join(found)} is not an H3 reference tag: the text binds nothing to that reference. "
            "Use <Picture i> for images, <Video k> for videos, <Audio j> for audio")


def build_pass_conditioning(clip, vae, audio_vae, prompt: str, width: int, height: int, length: int, images=(), videos=(), video_audios=(),
                            audios=(), tail: Optional[torch.Tensor] = None, motion: Optional[torch.Tensor] = None, video_scale: float = 1.0,
                            motion_scale: float = 1.0, from_set: bool = False):
    """One pass's conditioning through the core MiniMax H3 Reference to Video node: the prompt, then the reference images, videos
    (with their soundtracks) and audios in that order, then the motion reference segment and the clip's current tail as the LAST
    reference videos when given. `video_scale` shrinks the set videos and the tail, `motion_scale` the motion reference (tokens are
    quadratic in the scale). The sentence naming the tags is appended unless the prompt already names them."""
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo  # lazy: the core node does the tokenizing and the VAE encodes
    ref_images = {f"ref_image_{i}": img[..., :3][:1].contiguous() for i, img in enumerate(x for x in images if x is not None)}
    vids = [scale_clip(v, video_scale) for v in videos if v is not None]
    va = list(video_audios) + [None] * max(0, len(vids) - len(video_audios))
    n_own = len(vids)
    if motion is not None:
        vids.append(scale_clip(motion, motion_scale))
        va.append(None)
    if tail is not None:
        vids.append(scale_clip(tail, video_scale))
        va.append(None)
    ref_videos = {f"ref_video_{i}": v[..., :3].contiguous() for i, v in enumerate(vids)}
    ref_video_audios = {f"ref_video_audio_{i}": a for i, a in enumerate(va[:len(vids)]) if a is not None}
    ref_audios = {f"ref_audio_{i}": a for i, a in enumerate(x for x in audios if x is not None)}
    text = str(prompt or "").strip()
    # every reference the prompt does not name gets one sentence (a prompt that names <Picture 1> and <Video 1> still leaves the
    # tail, <Video 2>, without a word: the model then has no idea what that video is for)
    tags = []
    if ref_images and "<Picture" not in text:
        if from_set:
            tags.append("<Picture 1> shows the place and the look." if len(ref_images) == 1 else "The pictures show the place and the look.")
        else:
            tags.append("<Picture 1> is the last frame before the continuation." if len(ref_images) == 1 else
                        "The pictures show what the shot looks at.")
    if n_own and not any(f"<Video {i + 1}>" in text for i in range(n_own)):
        tags.append("<Video 1> shows the camera's speed and the look." if n_own == 1 else "The videos show the camera's speed and the look.")
    if motion is not None and f"<Video {n_own + 1}>" not in text:
        tags.append(f"<Video {n_own + 1}> shows the camera move to follow, frame by frame, at its exact speed.")
    if tail is not None and f"<Video {len(vids)}>" not in text:
        tags.append(f"<Video {len(vids)}> is the shot as it is right now: continue its motion at the same speed, nothing slows down.")
    if tags:
        text = (text + " " + " ".join(tags)).strip()
    res = MiniMaxH3ReferenceToVideo.execute(clip, text, int(width), int(height), int(length), "match", vae=vae, audio_vae=audio_vae,
                                            ref_images=ref_images or None, ref_videos=ref_videos or None,
                                            ref_video_audios=ref_video_audios or None, ref_audios=ref_audios or None)
    cond = res.args[0] if hasattr(res, "args") else res[0]
    return cond, text


def build_extend_conditioning(clip, vae, audio_vae, prompt: str, width: int, height: int, length: int, source: torch.Tensor, mode: str,
                              tail_frames: int = 56, tail: Optional[torch.Tensor] = None, motion: Optional[torch.Tensor] = None,
                              video_scale: float = 1.0, motion_scale: float = 1.0):
    """The node's own references when no set is given: the source's last frame and (per `mode`) the source's tail clip or the whole
    source as a reference video. Those ORIGINAL references stay in every pass; the clip's CURRENT tail (`tail`, add_current_tail) is
    added as one more reference video after them. With no source (a clip generated from scratch) only the prompt and the current tail."""
    if mode not in XREF_MODES:
        raise ValueError(f"reference_mode must be one of {XREF_MODES}")
    src = source[..., :3]
    has_src = int(src.shape[0]) > 0
    images = [src[-1:]] if (mode != XREF_NONE and has_src) else []
    videos = []
    if mode == XREF_TAIL and has_src:
        videos.append(tail_clip(src, tail_frames))
    elif mode == XREF_WHOLE and has_src:
        videos.append(src.contiguous())
    if tail is not None and videos and int(tail.shape[0]) == int(videos[0].shape[0]) and torch.equal(tail, videos[0]):
        tail = None                                                   # pass 1: the current tail IS the source tail
    cond, _ = build_pass_conditioning(clip, vae, audio_vae, prompt, width, height, length, images=images, videos=videos, tail=tail, motion=motion,
                                      video_scale=video_scale, motion_scale=motion_scale)
    parts = []
    if images:
        parts.append("the source's last frame as a reference image")
    if videos:
        parts.append(f"its last {int(videos[0].shape[0])} frames as reference video" if mode == XREF_TAIL else "the whole source as reference video")
    if motion is not None:
        parts.append(f"the motion reference ({int(motion.shape[0])} frames) as a reference video")
    if tail is not None:
        parts.append(f"the clip's current tail ({int(tail.shape[0])} frames) as one more reference video")
    return cond, (" + ".join(parts) if parts else "prompt only")


@dataclass
class ExtendParams:
    width: int = 1344
    height: int = 768
    auto_resize: bool = False
    context: str = EXTEND_CONTEXT_CHOICES[0]
    context_frames: int = 17
    generation_frames: int = 124
    total_seconds: float = 60.0
    steps: int = 4
    scheduler: str = "simple"
    cfg: float = 1.0
    seed: int = 0
    vram_budget: str = VRAM_BUDGET_CHOICES[2]
    window_mode: str = WINDOW_MODES[0]
    min_overlap: int = 128
    fuse_method: str = "pyramid"
    h3_guide: str = GUIDE_OFF
    decoded_edge: int = 17
    context_flex: float = 0.0
    prompt: str = ""
    reference_mode: str = XREF_TAIL
    ref_tail_frames: int = 56
    reference_order: str = ORDER_SEQUENTIAL   # how reference SETS are dealt out to the passes
    add_current_tail: bool = True             # every pass also gets the clip's current tail as its last reference video (rebuilt per pass)
    motion_sync: bool = True                  # the long motion reference video is sliced to the pass's own output frames (else used from its start)
    motion_start: int = 0                     # frame of the motion reference that sits on output frame 0
    motion_scale: float = 0.5                 # the motion reference is handed to the model at this fraction of its size (rows scale with the square)
    ref_video_scale: float = 1.0              # the same for the other reference videos (the sets' and the current tail)
    live_preview: str = PREVIEW_PASS          # what the preview sink gets after every pass
    preview_sink: object = None               # callable(frames, audio, label) -> writes a preview clip and shows it on the node (see preview.py)
    loop: bool = False                        # the last pass BRIDGES the clip's tail to its head: the last frame leads into frame 0
    loop_fill: int = 51                       # new frames of that bridge pass (whole 17-frame clips)
    loop_head: int = 22                       # frames of the clip's head locked at the end of the bridge pass (17k+5)
    motion_init: bool = False                 # the NEW frames of every pass start from the motion reference's frames (video to video), not from noise
    motion_init_denoise: float = 0.9          # KSampler-style strength of that init on the model's curve (1.0 = pure noise = off)
    motion_init_sigma: float = 0.0            # the start sigma itself (0 = from the denoise): 0.9990-0.9999 is the range where a previz stops showing
    motion_init_blur: float = 0.0             # Gaussian blur (sigma px) of the init frames: the reference lends its masses and its move, not its textures
    motion_init_gray: bool = False            # luminance-only init: no colour to copy either
    motion_reference: bool = True             # the motion video also enters as a <Video k> reference (off: it only initialises the frames)
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True
    dry_run: bool = False
    stage_prefix: str = ""
    seconds_per_unit: float = DEFAULT_SECONDS_PER_UNIT
    progress_text: object = None
    preview: bool = True


@dataclass
class ExtendResult:
    frames: torch.Tensor                 # the whole clip: source + continuation, cropped to the target
    new_frames: torch.Tensor             # the generated part only
    audio: Optional[dict]
    report: str
    plan: ExtendPlan
    windows: int = 1
    planned_seconds: float = 0.0


def resolve_extend_context(params: ExtendParams) -> int:
    if params.context not in EXTEND_CONTEXT_PRESETS:
        word = str(params.context).split(":")[0].strip().lower()
        for key in EXTEND_CONTEXT_PRESETS:
            if key.split(":")[0].strip().lower() == word:
                preset = EXTEND_CONTEXT_PRESETS[key]
                return int(params.context_frames) if preset is None else preset
        raise ValueError(f"context must be one of {EXTEND_CONTEXT_CHOICES}")
    preset = EXTEND_CONTEXT_PRESETS[params.context]
    return int(params.context_frames) if preset is None else preset


def run_extend(model, vae, positive, negative, sampler, video: torch.Tensor, info: VideoModelInfo, params: ExtendParams, audio_vae=None,
               audio: Optional[dict] = None, sigmas=None, clip=None, ref_sets: Optional[list] = None,
               motion_video: Optional[torch.Tensor] = None) -> ExtendResult:
    if info.family != Family.H3:
        raise ValueError("Video Continue is a MiniMax H3 node (ref2va / fl2va checkpoints): the loaded model is " + info.family.value)
    if params.vram_budget not in VRAM_BUDGETS:
        raise ValueError(f"vram_budget must be one of {VRAM_BUDGET_CHOICES}")
    if params.fuse_method not in FUSE_METHODS:
        raise ValueError(f"fuse_method must be one of {FUSE_METHODS}")
    if params.h3_guide not in GUIDE_MODES:
        raise ValueError(f"h3_guide must be one of {GUIDE_MODES}")
    if params.reference_order not in REF_ORDERS:
        raise ValueError(f"reference_order must be one of {REF_ORDERS}")
    if params.live_preview not in PREVIEW_MODES:
        raise ValueError(f"live_preview must be one of {PREVIEW_MODES}")
    ref_sets = [rs for rs in (ref_sets or []) if isinstance(rs, dict)]
    positive_as_set = False
    if positive is not None and not ref_sets:
        # a connected positive is one conditioning set for every pass: the current tail and the motion segment can then still be added
        # at the DiT level (unnamed), like for any ready conditioning
        ref_sets = [make_conditioning_set(positive, "positive")]
        positive_as_set = True
    if any(rs.get("kind") != "conditioning" for rs in ref_sets) and clip is None:
        raise ValueError("reference sets of images / videos need the `clip` input (the node tokenizes every set with the MiniMax CLIP); "
                         "conditioning sets do not")
    if positive is None and clip is None and not (ref_sets and all(rs.get("kind") == "conditioning" for rs in ref_sets)):
        raise ValueError("connect `positive` (your own conditioning) or `clip` + a prompt (the node then builds the references itself)")
    report: list[str] = []
    t_start = time.perf_counter()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS Video Continue] %s", msg)
        report.append(msg)

    def show(txt: str) -> None:
        if params.progress_text is not None:
            try:
                params.progress_text(txt)
            except Exception:
                pass

    # ---- frames at the inference size
    W, H = int(params.width), int(params.height)
    if W % info.align_px or H % info.align_px or W < 32 or H < 32:
        raise ValueError(f"width / height must be multiples of {info.align_px} px (got {W}x{H})")
    src = video.to("cpu", torch.float32)[..., :3] if video is not None else torch.zeros((0, H, W, 3), dtype=torch.float32)
    say(info.describe())
    if src.shape[0] > 0:
        cw, ch = int(src.shape[2]), int(src.shape[1])
        if (cw, ch) != (W, H):
            if not params.auto_resize:
                raise ValueError(f"the video is {cw}x{ch} but the continuation is generated at {W}x{H}: feed it at the inference size "
                                 f"(or set width / height to {cw}x{ch}), or switch auto_resize on to rescale it here")
            say(f"video: {cw}x{ch} -> {W}x{H} (auto_resize, lanczos; the output is at this size)")
            src = resize_frames(src, W, H, "lanczos")
    else:
        say("no video connected: the first pass generates the shot FROM SCRATCH (prompt + references), the passes after it continue it")
    T0 = int(src.shape[0])
    nw, nh = h3_native_canvas(W, H)
    if (W, H) != (nw, nh):
        say(f"NOTE: {W}x{H} is not H3's native canvas for this aspect ({nw}x{nh}); the continuation is generated from noise, so the "
            f"native canvas is where the model is most reliable")

    # ---- plan
    target = max(T0, int(round(float(params.total_seconds) * H3_FPS)))
    loop_on = bool(params.loop)
    loop_fill = H3_CLIP * max(1, int(params.loop_fill) // H3_CLIP)
    loop_head = ((max(5, int(params.loop_head)) - 5) // H3_CLIP) * H3_CLIP + 5
    ctx0 = head_context_frames(resolve_extend_context(params))
    if loop_on and target < T0 + loop_fill:
        target = T0 + loop_fill                                   # the loop's bridge frames come after everything else
    lin_target = target - loop_fill if loop_on else target        # what the normal passes must reach
    if loop_on and T0 == 0 and lin_target < ctx0 + loop_head:
        raise ValueError(f"total_seconds is too short for a loop: the clip needs at least {(ctx0 + loop_head + loop_fill) / H3_FPS:.1f} s")
    plan = plan_extend(T0, max(T0, lin_target), ctx0, int(params.generation_frames))
    say(plan.describe())
    if loop_on:
        say(f"LOOP: after the passes above a BRIDGE pass generates the last {loop_fill} frames from the clip's tail ({ctx0} frames, locked) to its "
            f"HEAD ({loop_head} frames, locked at the end of the working clip), so the last frame leads straight into frame 0; the head is replaced "
            f"by that pass's decode so the loop point lives inside one decode; final length {target} frames ({target / H3_FPS:.1f} s)" +
            ("; the motion reference continues past the clip's end for that pass (a reference of exactly this length wraps to its start: render "
             "the reference as a loop of total_seconds for a perfect match)" if motion_video is not None and bool(params.motion_sync) else ""))
    if not plan.passes and not loop_on:
        return ExtendResult(src, src[:0], audio, "\n".join(report), plan, 1, 0.0)
    all_passes = list(plan.passes)
    if loop_on:
        lin_len = max(T0, lin_target)
        all_passes.append(ExtendPass(len(plan.passes), lin_len - ctx0, ctx0, ctx0 + loop_fill + loop_head, h3_video_latent_t(ctx0 + loop_fill + loop_head)))
    gen_max = max(p.total for p in all_passes)
    if gen_max > H3_MAX_TRAINED_FRAMES:
        say(f"WARNING: {gen_max} frames per pass is above H3's trained range ({H3_MAX_TRAINED_FRAMES})")
    ctx = plan.context
    tok_ctx = H3_CLIP_TOKENS * (ctx // H3_CLIP)
    injects_clean = core_inpaint_injects_clean(model)
    guide_on = (params.h3_guide == GUIDE_ON) or (params.h3_guide == GUIDE_AUTO and not injects_clean)
    g_len = guide_length(ctx) if guide_on else 0
    lock_txt = ("this ComfyUI injects the locked rows at cond strength (0.999 clean)" if injects_clean else
                "this ComfyUI re-noises locked rows at the sigma of each step (or cannot be probed)")
    say(f"anchor: the {ctx} context frames of every pass are whole 17-frame VAE clips, locked with a noise mask ({lock_txt})" +
        (f" AND fed as a {g_len}-frame keyframe guide clip at frame 0" if g_len else "") +
        f"; the pass's decode replaces the clip's tail, so every join lives inside one decode")

    # ---- references: one conditioning per pass (cached when nothing in it changes between passes)
    n_sets = len(ref_sets)
    all_cond_sets = n_sets > 0 and all(rs.get("kind") == "conditioning" for rs in ref_sets)
    tail_on = bool(params.add_current_tail) and (n_sets > 0 or (positive is None and clip is not None)) and (clip is not None or all_cond_sets)
    motion = None
    if motion_video is not None and int(motion_video.shape[0]) > 0 and not bool(params.motion_reference):
        say("motion reference: OFF (motion_reference): the motion video only initialises the frames (motion_init), it is not handed to the "
            "model as a <Video> reference, so its look cannot leak through that door")
    elif motion_video is not None and int(motion_video.shape[0]) > 0:
        if clip is None and not all_cond_sets:
            raise ValueError("the motion reference video needs the `clip` input (it is tokenized into every pass's conditioning)")
        motion = motion_video.to("cpu", torch.float32)[..., :3]
        if positive is not None and not n_sets:
            say("NOTE: the motion reference video is ignored with a connected positive (the node cannot add it to your conditioning)")
            motion = None
    motion_sync = bool(params.motion_sync)
    init_on = bool(params.motion_init)
    if init_on and motion_video is None:
        raise ValueError("motion_init needs a motion_video: the new frames of every pass start from its frames")
    if init_on and float(params.motion_init_denoise) >= 1.0:
        init_on = False
        say("motion init: denoise 1.0 is pure noise: off")
    cond_cache: dict = {}

    def init_frames(start: int, n: int) -> torch.Tensor:
        """The motion reference's own frames on output frames [start, start + n), at the generation size: the init of the new frames."""
        seg = motion_segment(motion_video, int(start), int(n), True, int(params.motion_start))
        out = resize_frames(seg.to(torch.float32)[..., :3], W, H, "lanczos").contiguous()
        b = float(params.motion_init_blur)
        if b > 8.0:
            # a large blur on a reduced frame: sigma 8 at 1/(b/8) of the size is the same blur at a fraction of the cost
            f = b / 8.0
            w2, h2 = max(8, int(round(W / f))), max(8, int(round(H / f)))
            small = gaussian_blur_frames(resize_frames(out, w2, h2, "bicubic"), 8.0)
            out = resize_frames(small, W, H, "bicubic").contiguous()
        elif b > 0:
            out = gaussian_blur_frames(out, b).contiguous()
        if bool(params.motion_init_gray):
            lum = 0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
            out = lum.expand(-1, -1, -1, 3).contiguous()
        return out

    def motion_for_pass(p: ExtendPass, loop_pass: bool = False) -> Optional[torch.Tensor]:
        if motion is None:
            return None
        # the loop's bridge pass takes the reference CONTINUING past the clip's end, like any pass: a reference cut to the head's own
        # frames would put a cut in the reference exactly at the loop point (the first GPU loop showed it: 3.7x). A reference of
        # exactly the clip's length wraps to its start (motion_segment), which is what a looping reference should do.
        return motion_segment(motion, p.start, p.total, motion_sync, int(params.motion_start))

    def cond_for_pass(k: int, cur: torch.Tensor):
        """The conditioning of pass k: the user's positive, or the set dealt to the pass, or the node's own references (the source's last
        frame and tail). The ORIGINAL references stay in every pass; the motion reference segment of the pass and, with add_current_tail,
        the clip's current tail are ADDED as the last reference videos, so the conditioning is rebuilt per pass when either changes
        (otherwise it is built once per set)."""
        p = all_passes[k]
        loop_pass = loop_on and k == len(plan.passes)
        tail = tail_clip(cur, int(params.ref_tail_frames)) if (tail_on and int(cur.shape[0]) > 0) else None
        mot = motion_for_pass(p, loop_pass)
        per_pass = tail is not None or (mot is not None and motion_sync)
        mot_desc = (f" + the motion reference frames {(int(params.motion_start) + p.start) % int(motion.shape[0])}-"
                    f"{(int(params.motion_start) + p.start + p.total - 1) % int(motion.shape[0])} ({p.total} frames, synced to this pass" +
                    ("; continuing past the clip's end, no cut at the loop point" if loop_pass else "") + ")" if (mot is not None and motion_sync)
                    else f" + the motion reference ({int(mot.shape[0])} frames, from its start)" if mot is not None else "")
        if n_sets:
            idx = pass_set_index(k, n_sets, params.reference_order, int(params.seed))
            key = (idx, k if per_pass else -1)
            if key not in cond_cache:
                rs = ref_sets[idx]
                if rs.get("kind") == "conditioning":
                    # a ready conditioning: its text cannot be re-tokenized, so the motion segment and the tail go in at the DiT level only
                    extra = [c for c in (scale_clip(mot, float(params.motion_scale)) if mot is not None else None,
                                         scale_clip(tail, float(params.ref_video_scale)) if tail is not None else None) if c is not None]
                    cond = with_unnamed_references(rs["conditioning"], unnamed_reference_blocks(vae, extra, gen_max))
                    name = "the positive input" if positive_as_set else f"set {idx + 1}/{n_sets} ({describe_reference_set(rs)})"
                    cond_cache[key] = (cond, name + mot_desc +
                                       (f" + the clip's current tail ({int(tail.shape[0])} frames) as the last reference video" if tail is not None else "") +
                                       (" (added at the DiT level, unnamed: a ready conditioning cannot be re-tokenized)" if extra else ""))
                else:
                    cond, text = build_pass_conditioning(clip, vae, audio_vae, rs.get("prompt") or params.prompt, W, H, gen_max, rs.get("images", ()),
                                                         rs.get("videos", ()), rs.get("video_audios", ()), rs.get("audios", ()), tail=tail, motion=mot,
                                                         video_scale=float(params.ref_video_scale), motion_scale=float(params.motion_scale), from_set=True)
                    added = text[len(str(rs.get("prompt") or params.prompt).strip()):].strip()
                    cond_cache[key] = (cond, f"set {idx + 1}/{n_sets} ({describe_reference_set(rs)})" + mot_desc +
                                       (f" + the clip's current tail ({int(tail.shape[0])} frames) as the last reference video" if tail is not None else "") +
                                       (" with its own prompt" if rs.get("prompt") else "") + (f"; added to the prompt: {added!r}" if added else ""))
            return cond_cache[key]
        if positive is not None:
            return positive, "the positive input"
        key = (-1, k if per_pass else -1)
        if key not in cond_cache:
            cond, desc = build_extend_conditioning(clip, vae, audio_vae, params.prompt, W, H, gen_max, src, params.reference_mode,
                                                   int(params.ref_tail_frames), tail=tail, motion=mot, video_scale=float(params.ref_video_scale),
                                                   motion_scale=float(params.motion_scale))
            cond_cache[key] = (cond, desc.replace("the motion reference (", "the motion reference (synced: " if motion_sync else "the motion reference ("))
        return cond_cache[key]

    if motion is not None:
        L = int(motion.shape[0])
        say(f"motion reference video: {L} frames ({L / H3_FPS:.1f} s)" +
            (f", SLICED to the timeline: every pass gets the reference frames that sit on its own output frames (context included), starting at "
             f"reference frame {int(params.motion_start)} for output frame 0" + (f", looping (the reference is shorter than the {target} frames to cover)"
             if L < target + int(params.motion_start) else f" (only the first {min(L, target + int(params.motion_start))} of its frames are used)")
             if motion_sync else f", repeated: every pass gets the reference from its start (frame {int(params.motion_start)}), as in a plain H3 inference") +
            f"; handed to the model at {float(params.motion_scale):g}x its size ({scale_clip(motion[:1], float(params.motion_scale)).shape[2]}x"
            f"{scale_clip(motion[:1], float(params.motion_scale)).shape[1]}, motion_scale: rows per frame scale with the square)")
    if float(params.ref_video_scale) < 0.999 and (n_sets or tail_on or params.reference_mode in (XREF_TAIL, XREF_WHOLE)):
        say(f"reference videos (the sets', the tail) are handed to the model at {float(params.ref_video_scale):g}x their size (ref_video_scale)")

    if positive_as_set:
        say("references: the positive input, shared by every pass" +
            (f"; the clip's current tail ({int(params.ref_tail_frames)} frames) is added to it every pass as one more reference video, at the DiT "
             f"level (unnamed: a ready conditioning cannot be re-tokenized; connect clip + prompt or a Reference Set to have it named)" if tail_on else "") +
            ("; the motion reference segment is added the same way" if motion is not None else ""))
    elif n_sets:
        say(f"references: {n_sets} reference set(s) dealt to the passes {params.reference_order.split(':')[0]}; every set keeps ALL its material in "
            f"every pass that uses it" +
            (f"; every pass also gets the clip's current tail ({int(params.ref_tail_frames)} frames) as one MORE reference video, the last one "
             f"(add_current_tail: the camera's speed and look follow the clip; the text encoder runs once per pass)" if tail_on else "") +
            ("; the positive input is ignored" if positive is not None else ""))
        for i, rs in enumerate(ref_sets):
            say(f"  set {i + 1}: {describe_reference_set(rs)}" + (f", prompt: {rs['prompt'][:60]!r}" if rs.get("prompt") else ", the node's prompt"))
            w = tag_warning(rs.get("prompt") or params.prompt)
            if w:
                say("  " + w)
    elif positive is None and not n_sets:
        say("references: built by the node (MiniMax H3 Reference to Video)" + (" from the source" if T0 else " from the prompt alone") +
            ("; the clip's CURRENT tail is added as one more reference video every pass (add_current_tail), the original references stay" if tail_on
             else "; built once and shared by every pass"))
    pos0, desc0 = cond_for_pass(0, src)
    say(f"pass 1 conditioning: {desc0}")
    ref_rows, n_ref_img, n_ref_vid = reference_rows(pos0)

    # ---- audio plan
    audio_on = audio_vae is not None
    if not audio_on:
        say("audio: no audio_vae connected: the audio stream is generated blind and discarded (audio output = None)")
    elif audio is None:
        say("audio: audio_vae connected but no soundtrack: every pass generates its audio with the previous pass's generated audio as context; "
            "the output is silence for the source + the generated continuation")
    else:
        say("audio: every pass locks the audio of its context frames and generates the rest; the output soundtrack is the source's + the generated "
            "continuation, level matched pass by pass")

    # ---- windows, schedule, cost
    budget = VRAM_BUDGETS[params.vram_budget]
    tok_max = max(p.tokens for p in all_passes)
    wp: WindowPlan = choose_windows(W, H, info, tok_max, budget, int(params.min_overlap), params.window_mode)
    say(f"windows: {wp.describe()}; vram_budget '{params.vram_budget}'")
    if wp.count > 1:
        say(f"NOTE: {wp.count} spatial windows fused at every step: the continuation is generated from noise inside each window; "
            f"expect weaker global coherence than one window at the native canvas ({nw}x{nh})")
    patches = int(math.ceil(W / 32)) * int(math.ceil(H / 32))
    guide_rows = ((2 + 5 * ((g_len - 5) // 17)) * patches) if g_len else 0
    total_rows = wp.tokens + guide_rows + ref_rows
    if ref_rows:
        say(f"reference rows (pass 1): {n_ref_img} image(s) + {n_ref_vid} video(s) = {ref_rows:,} rows on EVERY forward "
            f"({100.0 * ref_rows / max(1, wp.tokens):.0f}% of a pass's own {wp.tokens:,})")
        if ref_rows > 1.5 * wp.tokens:
            say("WARNING: the references cost more than a pass itself. A reference VIDEO only needs to show the camera's speed and the look: "
                "short clips (56 frames = 17 tokens) instead of whole ones")
    else:
        say("reference rows: none: without a reference video the continuation moves at the model's own speed")
    ms = model.get_model_object("model_sampling")
    if init_on:
        sig, init_start = motion_init_schedule(ms, int(params.steps), params.scheduler, float(params.motion_init_denoise), sigmas,
                                               start_sigma=float(params.motion_init_sigma))
        knob = (f"motion_init_sigma {float(params.motion_init_sigma):g}" if float(params.motion_init_sigma) > 0
                else f"denoise {float(params.motion_init_denoise):g}")
        say(f"motion init: ON: the NEW frames of every pass start from the motion reference's own frames (resized to {W}x{H}, synced to the "
            f"timeline) noised to {knob} = start sigma {init_start:.5f} on this model's curve ({100.0 * (1.0 - init_start):.3f} % of the init in the "
            f"first step's input, the rest noise); the camera move "
            f"comes from the reference's latent, the look from the prompt and the references; the context stays locked" +
            (f"; the init frames are BLURRED with sigma {float(params.motion_init_blur):g} px (motion_init_blur): masses and move only, no texture"
             if float(params.motion_init_blur) > 0 else "") +
            ("; the init frames are GRAY (motion_init_gray): no colour to copy either" if bool(params.motion_init_gray) else "") +
            ". Too much of the reference's look showing through: raise motion_init_denoise (H3's curve is steep here: 0.9 = sigma 0.991 "
            "keeps the reference's layout closely; 0.97 = 0.9974, 0.99 = 0.9992) or blur the init (motion_init_blur 16-32 px); the move "
            "drifting away from it: lower the denoise")
    elif sigmas is not None:
        sig = torch.as_tensor(sigmas).detach().float().flatten().cpu()
        if sig[0].item() < 0.999:
            say(f"WARNING: the sigmas start at {sig[0].item():.3f}: a continuation generates from pure noise, the first sigma should be 1.0")
    else:
        sig = bridge_schedule(ms, int(params.steps), params.scheduler)
    n_steps = int(sig.numel()) - 1
    say(f"schedule ({n_steps} steps, {params.scheduler if sigmas is None else 'sigmas input'}): {describe_schedule(sig)}")
    if has_lora(model) and n_steps > 8:
        say(f"NOTE: a LoRA is applied and the schedule has {n_steps} steps: a few-step LoRA wants its own count (4 with the 4-step, 8 with the 8-step)")
    af = attention_factor(total_rows)
    # the tail reference joins from the second pass on (from the first when there is a source): count it
    tail_rows = 0
    if tail_on:
        n_tail = ((max(5, int(params.ref_tail_frames)) - 5) // H3_CLIP) * H3_CLIP + 5
        probe = scale_clip(torch.zeros((1, H, W, 3)), float(params.ref_video_scale))
        tail_rows = (H3_CLIP_TOKENS * ((n_tail - 5) // H3_CLIP) + 2) * int(math.ceil(int(probe.shape[2]) / 32)) * int(math.ceil(int(probe.shape[1]) / 32))

    def pass_units(p: ExtendPass) -> float:
        own = p.tokens * patches
        rows = own + guide_rows + ref_rows + (tail_rows if (p.index > 0 or T0 > 0) else 0)
        return wp.count * n_steps * (wp.win_w * wp.win_h / 1e6) * p.total * (rows / max(1, own)) * attention_factor(rows) + 2.0 * (W * H / 1e6) * p.total
    per_pass = [pass_units(p) for p in all_passes]
    planned = sum(per_pass) * params.seconds_per_unit
    say(f"plan: {len(all_passes)} pass(es) x {wp.count} window(s) x {n_steps} steps = {len(all_passes) * wp.count * n_steps} DiT forwards of "
        f"{wp.tokens:,} rows" + (f" + {guide_rows:,} guide" if guide_rows else "") + (f" + {ref_rows:,} reference" if ref_rows else "") +
        (f" + {tail_rows:,} tail (from pass {2 if T0 == 0 else 1})" if tail_rows else "") +
        f" (attention factor x{af:.2f}), {len(all_passes)} VAE encode + decode pairs -> ~{fmt_seconds(planned)} at {params.seconds_per_unit:g} s/unit")
    for p in plan.passes[:3] + ([plan.passes[-1]] if len(plan.passes) > 3 else []):
        say(f"  pass {p.index + 1}: output frames {p.start}-{p.start + p.total - 1} ({p.context} context + {p.new} new), join at frame {p.junction}" +
            (f", reference set {pass_set_index(p.index, n_sets, params.reference_order, int(params.seed)) + 1}" if (n_sets and not positive_as_set) else ""))
    if len(plan.passes) > 4:
        say(f"  ... {len(plan.passes) - 4} more passes like these")
    if loop_on:
        lp = all_passes[-1]
        say(f"  loop pass: {lp.context} tail + {loop_fill} new + {loop_head} head = {lp.total} frames, the new ones are output frames "
            f"{lp.start + lp.context}-{lp.start + lp.context + loop_fill - 1}, loop point between frame {target - 1} and frame 0")
    if params.dry_run:
        show(f"dry run: ~{fmt_seconds(planned)} planned")
        if T0 == 0:
            say("dry run: nothing sampled; the output is a few black frames (no source to hold)")
            blank = torch.zeros((min(5, target), H, W, 3), dtype=torch.float32)
            return ExtendResult(blank, blank, audio, "\n".join(report), plan, wp.count, planned)
        say("dry run: nothing sampled; the output is the source plus its last frame held to the target length")
        held = src[-1:].expand(target - T0, -1, -1, -1)
        return ExtendResult(torch.cat([src, held], dim=0), held, audio, "\n".join(report), plan, wp.count, planned)

    # ---- run the passes
    if params.flush_first:
        before, after = flush_vram()
        say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
    tiling = VaeTiling(params.tiled_vae)
    flex = float(max(0.0, min(0.9, params.context_flex)))
    edge = max(0, min(int(params.decoded_edge), ctx))
    sr_vae = int(getattr(audio_vae, "audio_sample_rate", 44100)) if audio_on else 44100
    cur = src
    cur_audio: Optional[dict] = None
    if audio_on:
        wav = audio_segment(audio, T0 / H3_FPS, True, sr_vae, 2) if audio is not None else torch.zeros((1, 2, int(round(T0 / H3_FPS * sr_vae))), dtype=torch.float32)
        cur_audio = {"waveform": wav, "sample_rate": sr_vae}
    m = model
    if wp.count > 1:
        tw, th = latent_tile_units(wp.win_w, info), latent_tile_units(wp.win_h, info)
        ov_cells = max(0, int(round(wp.overlap / max(1, info.spatial))))
        m, _ = patch_model_with_tiling(model, info, tw, th, ov_cells, 0, 0, params.fuse_method)
    done_units = 0.0
    junctions: list[int] = []
    joins: list[str] = []
    speeds: list[float] = []      # frame-to-frame motion of every pass's new frames over the motion reference's on the same output frames
    if params.live_preview not in PREVIEW_MODES:
        raise ValueError(f"live_preview must be one of {PREVIEW_MODES}")
    preview_on = params.preview_sink is not None and params.live_preview != PREVIEW_OFF
    step_preview = bool(params.preview) and not preview_on     # the frontend shows the sampler's step still INSTEAD of the node's videos
    if preview_on:
        if params.preview:
            say("live preview: the sampler's blurry step preview is off while live_preview is on (the frontend shows either that still or the "
                "node's videos, and the still would hide them)")
        say(f"live preview: after every pass {'this pass' if params.live_preview == PREVIEW_PASS else 'the whole clip so far'} is written as an MP4 "
            f"to ComfyUI's temp folder and shown on the node; cancel the prompt if it goes wrong: the clip so far is then saved to the output folder")
    try:
        import comfy.model_management as _mm  # lazy: ComfyUI only
        Interrupted = getattr(_mm, "InterruptProcessingException", None) or type("_NoInterrupt", (Exception,), {})
    except Exception:
        Interrupted = type("_NoInterrupt", (Exception,), {})

    def keep_what_we_have(k_done: int) -> None:
        """The prompt was cancelled: write the clip so far where it survives (a stage file + an MP4 in the output folder)."""
        if int(cur.shape[0]) <= T0:
            return
        try:
            prefix = params.stage_prefix or "continue"
            _, summary = save_stage(f"{prefix}_interrupted", cur, cur_audio, None, float(H3_FPS), "\n".join(report), "fp16")
            say(f"INTERRUPTED after {k_done} pass(es): saved {summary}")
        except Exception as exc:
            say(f"INTERRUPTED after {k_done} pass(es): the stage file could not be written ({exc})")
        if params.preview_sink is not None:
            try:
                from .preview import write_preview_video
                entry = write_preview_video(cur, cur_audio, H3_FPS, f"{params.stage_prefix or 'bs_continue'}_interrupted", "output")
                if entry:
                    say(f"INTERRUPTED: the clip so far ({int(cur.shape[0])} frames) is at {entry['path']}")
            except Exception:
                pass
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").warning("[BS Video Continue] %s", "\n".join(report[-2:]))

    k_last = 0
    try:
        for k, p in enumerate(plan.passes):
            k_last = k
            t_pass = time.perf_counter()
            elapsed = time.perf_counter() - t_start
            eta = fmt_seconds((elapsed / done_units) * (sum(per_pass) - done_units)) if done_units > 0 else fmt_seconds(planned)
            pos_k, desc_k = cond_for_pass(k, cur)
            neg_k = negative if (negative is not None and positive_as_set) else pos_k
            c = p.context                                   # 0 on the first pass of a clip generated from scratch
            tok_c = H3_CLIP_TOKENS * (c // H3_CLIP)
            g_len_k = guide_length(c) if guide_on else 0
            edge_k = min(edge, c)
            say(f"pass {k + 1}/{len(plan.passes)}: {p.total} frames = " + (f"{c} context + {p.new} new" if c else f"{p.new} new, from scratch") +
                f" (output frames {p.start}-{p.start + p.total - 1}); references: {desc_k} [ETA {eta}]")
            show(f"pass {k + 1}/{len(plan.passes)} encoding · ETA {eta}")
            tail = cur[-c:] if c else cur[:0]
            if init_on:
                work = torch.cat([tail, init_frames(p.start + c, p.new)], dim=0).contiguous()      # video to video: the reference's frames
            else:
                filler = tail[-1:] if c else torch.zeros((1, H, W, 3), dtype=torch.float32)
                work = torch.cat([tail, filler.expand(p.new, -1, -1, -1)], dim=0).contiguous()
            if params.free_vram_before_vae:
                flush_vram()
            vid_lat = encode_frames(vae, work, tiling).to("cpu", torch.float32)
            if int(vid_lat.shape[2]) != p.tokens:
                raise RuntimeError(f"the VAE produced {int(vid_lat.shape[2])} latent frames for {p.total} frames, expected {p.tokens}")
            vm = torch.ones_like(vid_lat)
            if tok_c:
                vm[:, :, :tok_c] = flex
            audio_t = h3_audio_t(p.total)
            a_ctx_end = h3_audio_range(0, c)[1]
            audio_lat = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32)
            am = torch.ones_like(audio_lat)
            if audio_on:
                seg = torch.cat([audio_segment(cur_audio, c / H3_FPS, True, sr_vae, 2),
                                 torch.zeros((1, 2, int(round(p.new / H3_FPS * sr_vae))), dtype=torch.float32)], dim=-1)
                audio_lat = encode_audio(audio_vae, seg, audio_t)
                if a_ctx_end:
                    am[..., :a_ctx_end] = flex
            if g_len_k:
                kf = {"resolved_frame_index": 0, "latent": encode_frames(vae, work[:g_len_k], tiling).to("cpu", torch.float32)}
                if audio_on:
                    kf["audio_latent"] = audio_lat[..., :h3_audio_range(0, g_len_k)[1]].clone()

                def with_guide(cond):
                    out = []
                    for item in cond:
                        emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
                        d["minimax_keyframes"] = [x for x in (d.get("minimax_keyframes") or []) if 0 <= int(x.get("resolved_frame_index", 0)) < p.total] + [kf]
                        out.append([emb, d])
                    return out
                pos_k, neg_k = with_guide(pos_k), with_guide(neg_k)
            else:
                pos_k, neg_k = _cond_set(pos_k, {}), _cond_set(neg_k, {})
            guider = build_guider(m, pos_k, neg_k, float(params.cfg))
            piece = {"samples": make_nested([vid_lat, audio_lat]), "noise_mask": make_nested([vm, am])}
            units_k = per_pass[k]

            def on_step(st, tot, _k=k, _u=units_k):
                el = time.perf_counter() - t_start
                done = done_units + _u * (st + 1) / max(1, tot)
                rest = fmt_seconds((el / done) * (sum(per_pass) - done)) if done > 0 else "?"
                show(f"pass {_k + 1}/{len(plan.passes)} step {st + 1}/{tot} · elapsed {fmt_seconds(el)}, ETA {rest}")

            show(f"pass {k + 1}/{len(plan.passes)} step 1/{n_steps}")
            outl = sample_latent(guider, piece, sampler, sig, int(params.seed) + k * 100000, preview=step_preview, on_step=on_step)
            out_video = streams(outl)[0] if is_nested(outl) else outl
            out_audio = streams(outl)[1] if is_nested(outl) and len(streams(outl)) > 1 else None
            del guider, piece
            show(f"pass {k + 1}/{len(plan.passes)} decoding")
            if params.free_vram_before_vae:
                flush_vram()
            dec = decode_latent(vae, out_video, tiling)
            if int(dec.shape[0]) < p.total:
                raise RuntimeError(f"the VAE decoded {int(dec.shape[0])} frames, expected {p.total}")
            dec = dec[:p.total]
            if motion_video is not None and int(motion_video.shape[0]) > 0 and p.new > 1:
                ref_new = resize_frames(motion_segment(motion_video, p.start + c, p.new, True, int(params.motion_start)).to(torch.float32)[..., :3], W, H, "lanczos")
                speeds.append(_motion(dec[c:]) / max(1e-6, _motion(ref_new)))
            # the pass's decode replaces the tail: `edge` context frames come from the decode (all of them by default), then the new ones
            cur = torch.cat([cur[:int(cur.shape[0]) - edge_k], dec[c - edge_k:]], dim=0)
            if flex > 0 and edge_k:
                # a flexed context drifted: fade the originals into the decode over the replaced frames
                w = (torch.arange(edge_k, dtype=torch.float32) + 1.0) / (edge_k + 1.0)
                start = int(cur.shape[0]) - p.total + c - edge_k
                orig = work[c - edge_k:c]
                cur[start:start + edge_k] = orig * (1.0 - w)[:, None, None, None] + dec[c - edge_k:c] * w[:, None, None, None]
            if c:
                step_join = _mad(dec[c - 1], dec[c])
                m_new = _motion(dec[c:])
                joins.append(f"pass {k + 1}: join step {step_join:.3f} vs a normal frame step of {m_new:.3f} in its new frames ({step_join / max(1e-6, m_new):.1f}x)")
                junctions.append(p.junction)
            if audio_on and out_audio is not None:
                wav, sr_out = decode_audio(audio_vae, out_audio)
                chn = int(wav.shape[1])
                s0 = int(round(c / H3_FPS * sr_out))
                want = int(round(p.new / H3_FPS * sr_out))
                gap = wav[..., s0:s0 + want]
                if gap.shape[-1] < want:
                    gap = torch.cat([gap, torch.zeros((1, chn, want - gap.shape[-1]), dtype=torch.float32)], dim=-1)
                if c and (audio is not None or k > 0):
                    ref = audio_segment(cur_audio, c / H3_FPS, True, sr_out, chn)
                    r_ref, r_got = _rms(ref), _rms(wav[..., :s0])
                    gain = max(0.05, min(20.0, r_ref / r_got)) if r_got > 1e-6 and r_ref > 1e-6 else 1.0
                    gap = gap * gain
                else:
                    std = float(gap.std()) * 5.0
                    gap = gap / max(1.0, std)
                prev = cur_audio["waveform"] if cur_audio["sample_rate"] == sr_out else audio_segment(cur_audio, int(cur_audio["waveform"].shape[-1]) / cur_audio["sample_rate"], True, sr_out, chn)
                prev = prev if prev.shape[1] == chn else audio_segment(cur_audio, prev.shape[-1] / sr_out, True, sr_out, chn)
                cur_audio = {"waveform": torch.cat([prev, gap], dim=-1).contiguous(), "sample_rate": sr_out}
            done_units += units_k
            if params.stage_prefix:
                _, summary = save_stage(f"{params.stage_prefix}_pass{k + 1:02d}", cur, cur_audio, None, float(H3_FPS), "\n".join(report), "fp16")
                say(f"  saved {summary}")
            say(f"  pass {k + 1} done in {fmt_seconds(time.perf_counter() - t_pass)}; clip is now {int(cur.shape[0])} frames ({int(cur.shape[0]) / H3_FPS:.1f} s)")
            if preview_on:
                try:
                    clip_prev = dec if params.live_preview == PREVIEW_PASS else cur
                    aud_prev = None
                    if cur_audio is not None:
                        n_prev = int(clip_prev.shape[0])
                        aud_prev = {"waveform": cur_audio["waveform"][..., -int(round(n_prev / H3_FPS * cur_audio["sample_rate"])):],
                                    "sample_rate": cur_audio["sample_rate"]}
                    entry = params.preview_sink(clip_prev, aud_prev, f"pass{k + 1:02d}", H3_FPS)
                    if entry:
                        say(f"  preview: {entry.get('path', entry.get('filename'))}")
                except Exception as exc:
                    say(f"  preview not written: {exc}")
            del outl, out_video, dec
            free_vram_between_tiles()
        if loop_on:
            # ---- the bridge pass: [tail of the clip | new | HEAD of the clip], both locked; the loop point lives inside this decode
            k = len(plan.passes)
            k_last = k
            cur = cur[:max(T0, lin_target)].contiguous()
            if int(cur.shape[0]) < max(ctx0, loop_head):
                raise ValueError(f"the clip has {int(cur.shape[0])} frames: the loop pass needs at least {max(ctx0, loop_head)}")
            t_pass = time.perf_counter()
            c_a, c_b, fill_l = ctx0, loop_head, loop_fill
            total_l = c_a + fill_l + c_b
            loop_p = all_passes[-1]
            pos_k, desc_k = cond_for_pass(k, cur)
            neg_k = negative if (negative is not None and positive_as_set) else pos_k
            say(f"loop pass: {total_l} frames = {c_a} tail (locked) + {fill_l} new + {c_b} head (the clip's frames 0-{c_b - 1}, locked); references: {desc_k}")
            show("loop pass encoding")
            tail_f, head_f = cur[-c_a:], cur[:c_b]
            fill_init = init_frames(loop_p.start + c_a, fill_l) if init_on else _placeholder_fill(tail_f[-1], head_f[0], fill_l)
            work = torch.cat([tail_f, fill_init, head_f], dim=0).contiguous()
            if params.free_vram_before_vae:
                flush_vram()
            vid_lat = encode_frames(vae, work, tiling).to("cpu", torch.float32)
            if int(vid_lat.shape[2]) != loop_p.tokens:
                raise RuntimeError(f"the VAE produced {int(vid_lat.shape[2])} latent frames for {total_l} frames, expected {loop_p.tokens}")
            tok_a, tok_b = H3_CLIP_TOKENS * (c_a // H3_CLIP), H3_CLIP_TOKENS * ((c_b - 5) // H3_CLIP) + 2
            vm = torch.ones_like(vid_lat)
            vm[:, :, :tok_a] = flex
            vm[:, :, loop_p.tokens - tok_b:] = flex
            audio_t = h3_audio_t(total_l)
            audio_lat = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32)
            am = torch.ones_like(audio_lat)
            if audio_on:
                seg = torch.cat([audio_segment(cur_audio, c_a / H3_FPS, True, sr_vae, 2),
                                 torch.zeros((1, 2, int(round(fill_l / H3_FPS * sr_vae))), dtype=torch.float32),
                                 audio_segment(cur_audio, c_b / H3_FPS, False, sr_vae, 2)], dim=-1)
                audio_lat = encode_audio(audio_vae, seg, audio_t)
                am[..., :h3_audio_range(0, c_a)[1]] = flex
                am[..., h3_audio_range(total_l - c_b, total_l)[0]:] = flex
            if g_len:
                kfs = [{"resolved_frame_index": 0, "latent": encode_frames(vae, work[:guide_length(c_a)], tiling).to("cpu", torch.float32)},
                       {"resolved_frame_index": total_l - c_b, "latent": encode_frames(vae, work[total_l - c_b:], tiling).to("cpu", torch.float32)}]

                def with_guides(cond):
                    out = []
                    for item in cond:
                        emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
                        d["minimax_keyframes"] = [x for x in (d.get("minimax_keyframes") or []) if 0 <= int(x.get("resolved_frame_index", 0)) < total_l] + kfs
                        out.append([emb, d])
                    return out
                pos_k, neg_k = with_guides(pos_k), with_guides(neg_k)
            else:
                pos_k, neg_k = _cond_set(pos_k, {}), _cond_set(neg_k, {})
            guider = build_guider(m, pos_k, neg_k, float(params.cfg))
            piece = {"samples": make_nested([vid_lat, audio_lat]), "noise_mask": make_nested([vm, am])}

            def on_step_loop(st, tot):
                show(f"loop pass step {st + 1}/{tot} · elapsed {fmt_seconds(time.perf_counter() - t_start)}")

            show(f"loop pass step 1/{n_steps}")
            outl = sample_latent(guider, piece, sampler, sig, int(params.seed) + k * 100000, preview=step_preview, on_step=on_step_loop)
            out_video = streams(outl)[0] if is_nested(outl) else outl
            out_audio = streams(outl)[1] if is_nested(outl) and len(streams(outl)) > 1 else None
            del guider, piece
            show("loop pass decoding")
            if params.free_vram_before_vae:
                flush_vram()
            dec = decode_latent(vae, out_video, tiling)[:total_l]
            edge_a, edge_b = min(edge, c_a), min(int(params.decoded_edge), c_b)
            fill_frames_l = dec[c_a:c_a + fill_l]
            cur = torch.cat([cur[:int(cur.shape[0]) - edge_a], dec[c_a - edge_a:c_a + fill_l]], dim=0)
            if edge_b:
                cur = torch.cat([dec[c_a + fill_l:c_a + fill_l + edge_b], cur[edge_b:]], dim=0)     # the head: this pass's decode of it
            m_new = _motion(fill_frames_l)
            joins.append(f"loop pass: tail join {_mad(dec[c_a - 1], dec[c_a]):.3f}, LOOP point {_mad(dec[c_a + fill_l - 1], dec[c_a + fill_l]):.3f} "
                         f"vs a normal frame step of {m_new:.3f} in its new frames ({_mad(dec[c_a + fill_l - 1], dec[c_a + fill_l]) / max(1e-6, m_new):.1f}x)")
            junctions.append(loop_p.junction)
            if audio_on and out_audio is not None:
                wav, sr_out = decode_audio(audio_vae, out_audio)
                chn = int(wav.shape[1])
                s0 = int(round(c_a / H3_FPS * sr_out))
                want = int(round(fill_l / H3_FPS * sr_out))
                gap = wav[..., s0:s0 + want]
                if gap.shape[-1] < want:
                    gap = torch.cat([gap, torch.zeros((1, chn, want - gap.shape[-1]), dtype=torch.float32)], dim=-1)
                ref = audio_segment(cur_audio, c_a / H3_FPS, True, sr_out, chn)
                r_ref, r_got = _rms(ref), _rms(wav[..., :s0])
                gap = gap * (max(0.05, min(20.0, r_ref / r_got)) if r_got > 1e-6 and r_ref > 1e-6 else 1.0)
                prev = audio_segment(cur_audio, int(cur_audio["waveform"].shape[-1]) / cur_audio["sample_rate"], True, sr_out, chn)
                cur_audio = {"waveform": torch.cat([prev, gap], dim=-1).contiguous(), "sample_rate": sr_out}
            done_units += per_pass[-1]
            say(f"  loop pass done in {fmt_seconds(time.perf_counter() - t_pass)}; clip is now {int(cur.shape[0])} frames ({int(cur.shape[0]) / H3_FPS:.1f} s), closed")
            if preview_on:
                try:
                    entry = params.preview_sink(dec, None, "loop", H3_FPS)
                    if entry:
                        say(f"  preview: {entry.get('path', entry.get('filename'))}")
                except Exception as exc:
                    say(f"  preview not written: {exc}")
            del outl, out_video, dec
            free_vram_between_tiles()
    except Interrupted:
        keep_what_we_have(k_last)
        raise
    del m
    frames = cur[:target].contiguous()
    new_frames = frames[T0:].contiguous()
    audio_out = None
    if cur_audio is not None:
        want = int(round(target / H3_FPS * cur_audio["sample_rate"]))
        wav = cur_audio["waveform"][..., :want]
        if wav.shape[-1] < want:
            wav = torch.cat([wav, torch.zeros((1, wav.shape[1], want - wav.shape[-1]), dtype=torch.float32)], dim=-1)
        audio_out = {"waveform": wav.contiguous(), "sample_rate": cur_audio["sample_rate"]}
    if len(speeds) > 1:
        base = max(1e-6, speeds[0])
        rel = [x / base for x in speeds]
        say("speed vs the motion reference, pass by pass (frame-to-frame motion of the new frames over the reference's on the same frames, "
            "relative to pass 1): " + ", ".join(f"{r:.2f}" for r in rel) +
            ("; a steady fall = the move is drifting away from the reference: pin it harder (a lower motion_init sigma / denoise, blur + gray keeping "
             "the look out)" if min(rel) < 0.85 else "; steady"))
    for line in joins:
        say(line)
    _, ctext = continuity_scan(frames, None, 3, junctions)
    say(ctext.replace("a section boundary", "a pass join"))
    if loop_on and int(frames.shape[0]) > 2:
        m_all = _motion(frames[-min(24, int(frames.shape[0])):])
        step_loop = _mad(frames[-1], frames[0])
        say(f"loop point (last frame -> frame 0): step {step_loop:.3f} vs a normal frame step of {m_all:.3f} ({step_loop / max(1e-6, m_all):.1f}x)")
    if wp.count > 1:
        say(seam_scan(frames[int(frames.shape[0]) - 1], None))
    elapsed = time.perf_counter() - t_start
    say(f"done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(planned)}): {T0} source frames + {int(new_frames.shape[0])} generated = "
        f"{int(frames.shape[0])} frames ({int(frames.shape[0]) / H3_FPS:.1f} s); measured {elapsed / max(1e-9, sum(per_pass)):.3f} s per unit "
        f"(feed it into seconds_per_unit)")
    show(f"done in {fmt_seconds(elapsed)}")
    return ExtendResult(frames, new_frames, audio_out, "\n".join(report), plan, wp.count, planned)
