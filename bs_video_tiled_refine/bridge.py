# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Video Bridge on MiniMax H3: generate the frames (and the audio) that join the END of clip A to the START of clip B.

ONE sampling of ONE latent of `generation_frames` frames: [tail of A | new frames | head of B]. The A and B frames are
LOCKED with a temporal noise mask AND enter as keyframe guide clips (the model's trained conditioning: clean condition
rows it sees at every step), the model denoises only the gap, from pure noise, and the output is A + new frames + B
with the ORIGINAL frames on both sides: only the gap comes out of the VAE. The audio stream gets the same treatment
when the audio VAE and the soundtracks are connected: A's audio tail and B's audio head are locked, the gap's audio is
generated as a continuation of both, and the result is A's soundtrack + generated gap + B's soundtrack.

THE RULE THAT MAKES IT WORK: contexts on 17-FRAME CLIP boundaries. The H3 video VAE (`comfy/ldm/minimax/vae.py`)
encodes a video as INDEPENDENT 17-frame clips, each through a causal 3D CNN into 5 tokens (1 + 4 + 4 + 4 + 4 frames),
and drops the last 3 tokens of the padded final clip (17k+5 frames -> 5k+2 tokens: the trailing 5 frames are a clip of
their own, 2 tokens). The tokens of one clip are one entangled unit: on the first GPU runs a context that ended in
the MIDDLE of a clip (22 frames of A = clip 0 + 2 tokens of clip 1) was ignored by the DiT (the fill started with a
cut), and a context that STARTED in the middle of a clip came out as a held frame, while a clip-aligned context (22
frames of B = clip 6 + the trailing pair) was continued with real motion. So: the A context is whole clips (17, 34,
51... frames, from A's end), the B context is whole clips plus the trailing pair (5, 22, 39... frames, from B's
start), and the fill is whole clips too; no token of any clip mixes locked and generated frames.

What the user sets is the H3 generation length (124 = 5 s, 277, 362...), exactly like a normal generation; the contexts
are taken out of it and the rest is new. Cost = that generation, plus the guide tokens, plus whatever REFERENCES ride
in the conditioning: a reference VIDEO (ref2va `<Video 1>`) adds as many tokens as the bridge itself to every forward,
a reference image adds one frame. References pass through untouched. Spatial windows (fused every step, fewest for the
VRAM budget) only when the frame does not fit; there is no temporal window and no join.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import torch

from .adapters import VideoModelInfo
from .diagnostics import continuity_scan, seam_scan
from .families import Family
from .frame_grid import (H3_FPS, h3_align_frame_count, h3_audio_range, h3_audio_t, h3_frames_covered_by_tokens, h3_native_canvas,
                         h3_video_latent_t)
from .nested import is_nested, make_nested, streams
from .planning import DEFAULT_SECONDS_PER_UNIT, attention_factor, fmt_seconds
from .sampling import build_guider, flush_vram, free_vram_between_tiles, has_lora, sample_latent
from .sections import VRAM_BUDGETS, VRAM_BUDGET_CHOICES, WINDOW_MODES, WindowPlan, _cond_set, choose_windows
from .sigmas import DISTILLED, MODEL_CURVE, available_schedulers, describe_schedule
from .stages import save_stage
from .tier2_sampler import latent_tile_units, patch_model_with_tiling
from .vae_io import VaeTiling, decode_latent, encode_frames, resize_frames
from .weights import FUSE_METHODS, crossfade_weights

H3_MAX_TRAINED_FRAMES = 362
H3_CLIP = 17               # frames per VAE clip (5 tokens)
H3_CLIP_TOKENS = 5

CONTEXT_PRESETS: dict[str, Optional[tuple[int, int]]] = {
    "short: A 17 / B 5 frames (5 + 2 tokens, cheapest)": (17, 5),
    "normal: A 17 / B 22 frames (5 + 7 tokens, ~0.7 / 0.9 s)": (17, 22),
    "long: A 34 / B 39 frames (10 + 12 tokens, ~1.4 / 1.6 s)": (34, 39),
    "extra: A 51 / B 56 frames (15 + 17 tokens, ~2.1 / 2.3 s)": (51, 56),
    "custom: context_frames_a (17k) / context_frames_b (17k+5)": None,
}
CONTEXT_CHOICES = list(CONTEXT_PRESETS)
GUIDE_ON = "on: the contexts also enter as keyframe guide clips (H3's trained conditioning)"
GUIDE_AUTO = "auto: guide clips only if this ComfyUI re-noises locked rows"
GUIDE_OFF = "off: noise-mask lock only"
GUIDE_MODES = [GUIDE_ON, GUIDE_AUTO, GUIDE_OFF]
REF_NONE = "none: prompt only"
REF_FRAMES = "A last + B first frames (<Picture 1>, <Picture 2>)"
REF_TAIL = "A last + B first + A tail clip as <Video 1> (camera speed; ref_tail_frames)"
REF_WHOLE = "A last + B first + the whole clip A as <Video 1> (NKD parity, costs as much as the bridge)"
REF_MODES = [REF_NONE, REF_FRAMES, REF_TAIL, REF_WHOLE]
BRIDGE_SCHEDULERS = [s for s in available_schedulers() if s not in DISTILLED and s != MODEL_CURVE] or ["simple"]


# ----------------------------------------------------------------------------- token / clip boundaries
def h3_tail_frames(n_tokens: int) -> int:
    """Frames covered by the LAST n tokens of a 17k+5-frame clip. The clip is k blocks of (1,4,4,4,4) followed by a (1,4)
    pair, so from the end the tokens cover 4, 1, then 4,4,4,4,1 repeating: 4, 5, 9, 13, 17, 21, 22, 26..."""
    total = 0
    for i in range(max(0, int(n_tokens))):
        if i == 0:
            total += 4
        elif i == 1:
            total += 1
        else:
            total += 1 if (i - 2) % 5 == 4 else 4
    return total


def head_context_frames(frames: int) -> int:
    """A context from the START of the working clip: whole 17-frame VAE clips, snapped DOWN (17, 34, 51...; at least 17)."""
    return H3_CLIP * max(1, int(frames) // H3_CLIP)


def tail_context_frames(frames: int) -> int:
    """B context from the END of the working clip: the trailing 5-frame pair plus whole clips, snapped DOWN (5, 22, 39...)."""
    return ((max(5, int(frames)) - 5) // H3_CLIP) * H3_CLIP + 5


def guide_length(frames: int) -> int:
    """Largest valid H3 guide clip length (17j+5) that fits in `frames`, 0 when fewer than 5."""
    if frames < 5:
        return 0
    return ((frames - 5) // 17) * 17 + 5


@dataclass
class BridgePlan:
    ctx_a: int                 # A frames locked at the start of the working clip (whole VAE clips)
    ctx_b: int                 # B frames locked at its end (whole VAE clips + the trailing pair)
    fill: int                  # generated frames between them (whole VAE clips)
    total: int                 # working clip length = the H3 generation, 17k+5
    tok_a: int
    tok_b: int
    tokens: int                # latent frames of the working clip (5k+2)
    ctx_a_requested: int
    ctx_b_requested: int
    total_requested: int
    guide_a: int = 0           # keyframe guide clip lengths (17j+5), 0 = none on that side
    guide_b: int = 0

    @property
    def fill_start(self) -> int:
        return self.ctx_a

    @property
    def fill_end(self) -> int:
        return self.ctx_a + self.fill

    @property
    def fill_tokens(self) -> int:
        return self.tokens - self.tok_a - self.tok_b

    @property
    def audio_t(self) -> int:
        return h3_audio_t(self.total)

    @property
    def audio_a_end(self) -> int:
        return h3_audio_range(0, self.ctx_a)[1]

    @property
    def audio_b_start(self) -> int:
        return h3_audio_range(self.total - self.ctx_b, self.total)[0]

    def clip_map(self) -> str:
        """The working clip as its 17-frame VAE clips: A = locked context of A, N = new, B = locked context of B, b = the trailing pair."""
        n_full = self.total // H3_CLIP
        cells = []
        for i in range(n_full):
            f0 = i * H3_CLIP
            cells.append("A" if f0 < self.ctx_a else ("N" if f0 < self.fill_end else "B"))
        cells.append("b")
        return "".join(cells)

    def describe(self) -> str:
        parts = [f"H3 generates {self.total} frames ({self.total / H3_FPS:.1f} s) in ONE pass: {self.ctx_a} from the END of A ({self.tok_a} tokens, locked) | "
                 f"{self.fill} NEW frames ({self.fill_tokens} tokens, working-clip frames {self.fill_start}-{self.fill_end - 1}) | "
                 f"{self.ctx_b} from the START of B ({self.tok_b} tokens, locked)"]
        parts.append(f"17-frame VAE clips: {self.clip_map()} (A / B locked, N new, b = the trailing 5-frame pair): every clip is entirely "
                     f"locked or entirely new, the rule the DiT needs")
        if self.total != self.total_requested:
            parts.append(f"generation_frames {self.total_requested} -> {self.total} (H3's 17k+5 grid)")
        if self.ctx_a != self.ctx_a_requested or self.ctx_b != self.ctx_b_requested:
            parts.append(f"contexts {self.ctx_a_requested}/{self.ctx_b_requested} requested -> {self.ctx_a}/{self.ctx_b} (A: whole 17-frame clips; "
                         f"B: 17k+5)")
        return "; ".join(parts)


def plan_bridge(ctx_a: int, ctx_b: int, generation_frames: int) -> BridgePlan:
    """Clip-aligned layout of the working clip: `generation_frames` snapped UP to H3's 17k+5 grid, the A context snapped DOWN
    to whole 17-frame clips, the B context to 17k+5 (the trailing pair plus whole clips), the rest is generated."""
    total = h3_align_frame_count(int(generation_frames))
    n_tok = h3_video_latent_t(total)
    a, b = head_context_frames(ctx_a), tail_context_frames(ctx_b)
    na, nb = H3_CLIP_TOKENS * (a // H3_CLIP), H3_CLIP_TOKENS * ((b - 5) // H3_CLIP) + 2
    if na + nb >= n_tok:
        raise ValueError(f"generation_frames {total} leaves nothing to generate after the contexts ({a} + {b} frames): "
                         f"set it to at least {h3_align_frame_count(a + b + H3_CLIP)}")
    assert h3_frames_covered_by_tokens(na) == a and h3_tail_frames(nb) == b and (total - a - b) % H3_CLIP == 0
    return BridgePlan(a, b, total - a - b, total, na, nb, n_tok, int(ctx_a), int(ctx_b), int(generation_frames), guide_length(a), guide_length(b))


# ----------------------------------------------------------------------------- probes and diagnostics
def core_inpaint_injects_clean(model) -> bool:
    """True when this ComfyUI's H3 model class overrides `scale_latent_inpaint` (ComfyUI master since Sept 2026: locked rows
    are injected at cond strength, 0.999 clean, at every step). False on older cores, which re-noise them at the sigma of
    the step, and on the CPU test stack."""
    try:
        fn = getattr(type(getattr(model, "model", None)), "scale_latent_inpaint", None)
        if fn is None:
            return False
        try:
            import comfy.model_base  # lazy
            return fn is not comfy.model_base.BaseModel.scale_latent_inpaint
        except Exception:
            return True
    except Exception:
        return False


def reference_rows(cond) -> tuple[int, int, int]:
    """(rows, images, videos): the DiT rows the reference blocks (`minimax_refs`) of the conditioning add to EVERY forward,
    in the same unit as `tokens_per_forward` (one row per 32x32 px patch per latent frame)."""
    rows = n_img = n_vid = 0
    for item in cond:
        d = item[1] if len(item) > 1 and item[1] is not None else {}
        for blk in d.get("minimax_refs") or []:
            h, w = int(blk.get("latent_h", 0)), int(blk.get("latent_w", 0))
            patches = ((h + 1) // 2) * ((w + 1) // 2)
            kind = blk.get("kind")
            if kind == "image":
                rows += patches
                n_img += 1
            elif kind in ("video", "video_audio"):
                rows += int(blk.get("latent_t", 0)) * patches
                n_vid += 1
        break   # every entry carries the same references
    return rows, n_img, n_vid


def _mad(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.to(torch.float32) - y.to(torch.float32)).abs().mean())


def _motion(clip: torch.Tensor) -> float:
    return float((clip[1:].to(torch.float32) - clip[:-1].to(torch.float32)).abs().mean()) if clip.shape[0] > 1 else 0.0


def fill_anatomy(a_tail: torch.Tensor, b_head: torch.Tensor, fill: torch.Tensor) -> str:
    """What the generated frames look like, measured: how close the first / last new frame sits to A's last and B's first
    frame, and how much motion the fill has compared with the contexts. Names what to check in the result."""
    a_last, b_first = a_tail[-1], b_head[0]
    f0a, f0b, f1a, f1b = _mad(fill[0], a_last), _mad(fill[0], b_first), _mad(fill[-1], a_last), _mad(fill[-1], b_first)
    m_fill, m_a, m_b = _motion(fill), _motion(a_tail), _motion(b_head)
    text = (f"fill anatomy: first new frame vs A's last {f0a:.3f} / vs B's first {f0b:.3f}; last new frame vs A's last {f1a:.3f} / "
            f"vs B's first {f1b:.3f}; motion inside the fill {m_fill:.4f} per frame (A tail {m_a:.4f}, B head {m_b:.4f})")
    notes = []
    ref_motion = min(m_a, m_b)
    if ref_motion > 1e-4 and m_fill < 0.25 * ref_motion:
        notes.append("WARNING: the fill is nearly STATIC compared with the contexts (a held frame)")
    if f0b < 0.5 * f0a:
        notes.append("WARNING: the fill STARTS next to B's first frame, not A's last: the A context did not anchor the generation")
    if f1a < 0.5 * f1b:
        notes.append("WARNING: the fill ENDS next to A's last frame, not B's first: the B context did not anchor the generation")
    if not notes:
        if f0a <= f0b and f1b <= f1a:
            step_a, step_b = f0a / max(1e-6, m_a), f1b / max(1e-6, m_b)
            notes.append(f"the fill starts next to A (a {step_a:.1f}x normal frame step) and ends next to B ({step_b:.1f}x)")
        else:
            notes.append("the fill does not clearly connect both sides")
    return text + ". " + "; ".join(notes)


# ----------------------------------------------------------------------------- reference conditioning
def reference_tag_sentence(prompt: str, with_video: bool) -> str:
    """The prompt plus the sentence that names the reference tags, unless the prompt names them already."""
    text = str(prompt or "").strip()
    if "<Picture 1>" in text:
        return text
    tags = " <Picture 1> is the frame just before the gap and <Picture 2> the frame right after it."
    if with_video:
        tags += " <Video 1> shows the camera's speed and the look."
    return (text + tags).strip()


def build_reference_conditioning(clip, vae, audio_vae, prompt: str, width: int, height: int, length: int, A: torch.Tensor, B: torch.Tensor,
                                 mode: str, tail_frames: int = 56):
    """What the NKD bridge recipe feeds MiniMax H3 Reference to Video, built by the node itself: the prompt, A's last frame and B's
    first frame as reference images and (per `mode`) A's tail or the whole clip A as a reference video. Calls the core node."""
    if mode not in REF_MODES:
        raise ValueError(f"reference_mode must be one of {REF_MODES}")
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo  # lazy: the core node does the tokenizing and the VAE encodes
    A, B = A[..., :3], B[..., :3]
    ref_images, ref_videos = {}, {}
    if mode != REF_NONE:
        ref_images = {"ref_image_0": A[-1:].contiguous(), "ref_image_1": B[:1].contiguous()}
    if mode == REF_TAIL:
        n = min(int(A.shape[0]), max(5, int(tail_frames)))
        n = ((n - 5) // 17) * 17 + 5 if n >= 5 else n
        ref_videos = {"ref_video_0": A[-n:].contiguous()}
    elif mode == REF_WHOLE:
        ref_videos = {"ref_video_0": A.contiguous()}
    text = reference_tag_sentence(prompt, bool(ref_videos)) if mode != REF_NONE else str(prompt or "")
    res = MiniMaxH3ReferenceToVideo.execute(clip, text, int(width), int(height), int(length), "match", vae=vae, audio_vae=audio_vae,
                                            ref_images=ref_images or None, ref_videos=ref_videos or None)
    cond = res.args[0] if hasattr(res, "args") else res[0]
    desc = ("prompt only" if mode == REF_NONE else "A's last frame + B's first frame as reference images" +
            (f" + A's last {int(ref_videos['ref_video_0'].shape[0])} frames as reference video" if mode == REF_TAIL else
             " + the whole clip A as reference video" if mode == REF_WHOLE else ""))
    return cond, desc


# ----------------------------------------------------------------------------- audio helpers
def _resample(wav: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    if int(sr_in) == int(sr_out):
        return wav
    try:
        import torchaudio  # lazy: a ComfyUI dependency
        return torchaudio.functional.resample(wav, int(sr_in), int(sr_out))
    except ImportError:
        n = int(round(wav.shape[-1] * int(sr_out) / int(sr_in)))
        return torch.nn.functional.interpolate(wav, size=n, mode="linear", align_corners=False)


def _waveform(audio: dict) -> tuple[torch.Tensor, int]:
    wav = audio["waveform"].detach().to("cpu", torch.float32)
    if wav.ndim == 2:
        wav = wav.unsqueeze(0)
    return wav[:1], int(audio.get("sample_rate", 44100))


def _to_channels(wav: torch.Tensor, channels: int) -> torch.Tensor:
    if wav.shape[1] == channels:
        return wav
    if wav.shape[1] == 1:
        return wav.expand(-1, channels, -1).contiguous()
    if channels == 1:
        return wav.mean(dim=1, keepdim=True)
    return wav[:, :channels] if wav.shape[1] > channels else torch.cat([wav, wav[:, -1:].expand(-1, channels - wav.shape[1], -1)], dim=1)


def audio_segment(audio: Optional[dict], seconds: float, from_end: bool, sr: int, channels: int) -> torch.Tensor:
    """[1, channels, n] waveform at `sr`: the first (or last) `seconds` of an AUDIO dict, zero padded when it is shorter;
    silence when there is no audio."""
    n = int(round(seconds * sr))
    if n <= 0 or audio is None or audio.get("waveform", None) is None:
        return torch.zeros((1, channels, max(0, n)), dtype=torch.float32)
    wav, sr_in = _waveform(audio)
    wav = _to_channels(_resample(wav, sr_in, sr), channels)
    seg = wav[..., -n:] if from_end else wav[..., :n]
    if seg.shape[-1] < n:
        pad = torch.zeros((1, channels, n - seg.shape[-1]), dtype=torch.float32)
        seg = torch.cat([pad, seg], dim=-1) if from_end else torch.cat([seg, pad], dim=-1)
    return seg.contiguous()


def encode_audio(audio_vae, wav: torch.Tensor, length: int) -> torch.Tensor:
    """[1, C, L] waveform at the VAE rate -> H3 audio latent [1, 32, 2, length] (cropped / zero padded to `length`)."""
    z = audio_vae.encode(wav.movedim(1, -1)).to("cpu", torch.float32)
    if z.shape[-1] > length:
        z = z[..., :length]
    elif z.shape[-1] < length:
        z = torch.cat([z, torch.zeros(z.shape[:-1] + (length - z.shape[-1],), dtype=z.dtype)], dim=-1)
    return z.contiguous()


def decode_audio(audio_vae, latent: torch.Tensor) -> tuple[torch.Tensor, int]:
    """H3 audio latent -> ([1, C, L] waveform, sample rate), no loudness normalisation (the caller matches the level)."""
    wav = audio_vae.decode(latent).to("cpu", torch.float32).movedim(-1, 1)
    sr = int(getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100)))
    return wav, sr


def _rms(x: torch.Tensor) -> float:
    return float(x.float().pow(2).mean().sqrt()) if x.numel() else 0.0


# ----------------------------------------------------------------------------- parameters / result
@dataclass
class BridgeParams:
    width: int = 1344
    height: int = 768
    auto_resize: bool = False
    context: str = CONTEXT_CHOICES[1]
    context_frames_a: int = 17
    context_frames_b: int = 22
    generation_frames: int = 124     # the H3 generation length (17k+5); contexts come out of it, the rest is new
    steps: int = 12
    scheduler: str = "simple"
    cfg: float = 1.0
    seed: int = 0
    vram_budget: str = VRAM_BUDGET_CHOICES[2]
    window_mode: str = WINDOW_MODES[0]
    min_overlap: int = 128
    fuse_method: str = "pyramid"
    h3_guide: str = GUIDE_OFF        # the NKD bridge recipe uses no guide clips: lock + references
    join_blend: int = 0             # frames crossfaded at each junction between the originals and the model's own take (0 = exact cut)
    decoded_edge: int = 17          # frames of each context taken from the model's DECODE instead of the originals (the NKD bridge
                                    # outputs the whole decode; the VAE decoder crossfades clips over 5 frames, so the join lives there)
    prompt: str = ""                # used when no `positive` is given: the node builds the conditioning itself (needs the CLIP)
    reference_mode: str = REF_TAIL  # which reference material the node cuts from the two clips for that conditioning
    ref_tail_frames: int = 56       # length of the A tail reference clip (17k+5)
    context_flex: float = 0.0       # noise-mask value of the context tokens: 0 = hard lock (the NKD bridge); > 0 = they run at
                                    # that fraction of each step's sigma and may drift to meet the fill; the output then crossfades each
                                    # context from the original to the model's version over its whole length (did not fix the joins alone)
    tiled_vae: bool = True
    flush_first: bool = True
    free_vram_before_vae: bool = True
    dry_run: bool = False
    stage_prefix: str = ""
    seconds_per_unit: float = DEFAULT_SECONDS_PER_UNIT
    progress_text: object = None
    preview: bool = True


@dataclass
class BridgeResult:
    frames: torch.Tensor                 # A + fill + B
    fill: torch.Tensor                   # the generated frames only
    bridge: torch.Tensor                 # the working clip as the model produced it (A context + fill + B context)
    audio: Optional[dict]                # AUDIO dict (A soundtrack + generated gap + B soundtrack) or None without an audio VAE
    report: str
    plan: BridgePlan
    windows: int = 1
    planned_seconds: float = 0.0


def context_preset_key(context: str) -> Optional[str]:
    """The CONTEXT_PRESETS key for a combo value, also for the text of an older release (matched on the word before the colon:
    a node saved with "normal: 22 frames each side ..." still resolves to today's normal preset)."""
    if context in CONTEXT_PRESETS:
        return context
    word = str(context).split(":")[0].strip().lower()
    for key in CONTEXT_PRESETS:
        if key.split(":")[0].strip().lower() == word:
            return key
    return None


def resolve_contexts(params: BridgeParams) -> tuple[int, int]:
    key = context_preset_key(params.context)
    if key is None:
        raise ValueError(f"context must be one of {CONTEXT_CHOICES}")
    preset = CONTEXT_PRESETS[key]
    if preset is None:
        return int(params.context_frames_a), int(params.context_frames_b)
    return preset


def bridge_schedule(model_sampling, steps: int, scheduler: str) -> torch.Tensor:
    """Full generation schedule, sigma 1 -> 0, `steps` steps: the fill starts from pure noise. Core schedulers are built by
    ComfyUI itself (simple = uniform in timestep, the schedule few-step LoRAs are trained on); model_curve / distilled_*
    are refine-pass tails and fall back to uniform timesteps here."""
    steps = max(1, int(steps))
    if scheduler in DISTILLED or scheduler == MODEL_CURVE or not scheduler:
        out = [float(model_sampling.percent_to_sigma(i / steps)) for i in range(steps)] + [0.0]
        out[0] = max(out[0], 1.0)
        return torch.tensor(out, dtype=torch.float32)
    import comfy.samplers  # lazy
    return comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps).detach().float().flatten().cpu()


def _placeholder_fill(last_a: torch.Tensor, first_b: torch.Tensor, n: int) -> torch.Tensor:
    """Frames the VAE sees in the gap (replaced by noise before the first step): a crossfade keeps its temporal context smooth."""
    w = crossfade_weights(n)[:, None, None, None]
    return last_a.unsqueeze(0) * (1.0 - w) + first_b.unsqueeze(0) * w


def _blend_junction(canvas: torch.Tensor, t0: int, new: torch.Tensor, rising: bool) -> None:
    """Crossfade `new` over canvas[t0:t0+n]; rising = the NEW take gains weight frame by frame (A side), else it loses it (B side)."""
    n = int(new.shape[0])
    if n <= 0:
        return
    w = crossfade_weights(n)[:, None, None, None]
    w = w if rising else 1.0 - w
    region = canvas[t0:t0 + n]
    region.mul_(1.0 - w).add_(new * w)


def run_bridge(model, vae, positive, negative, sampler, video_a: torch.Tensor, video_b: torch.Tensor, info: VideoModelInfo,
               params: BridgeParams, audio_vae=None, audio_a: Optional[dict] = None, audio_b: Optional[dict] = None,
               sigmas=None, clip=None) -> BridgeResult:
    if info.family != Family.H3:
        raise ValueError("Video Bridge is a MiniMax H3 node (ref2va / fl2va checkpoints): the loaded model is " + info.family.value)
    if positive is None and clip is None:
        raise ValueError("connect `positive` (your own conditioning) or `clip` + a prompt (the node then builds the references itself)")
    if params.vram_budget not in VRAM_BUDGETS:
        raise ValueError(f"vram_budget must be one of {VRAM_BUDGET_CHOICES}")
    if params.fuse_method not in FUSE_METHODS:
        raise ValueError(f"fuse_method must be one of {FUSE_METHODS}")
    if params.h3_guide not in GUIDE_MODES:
        raise ValueError(f"h3_guide must be one of {GUIDE_MODES}")
    report: list[str] = []
    t_start = time.perf_counter()

    def say(msg: str) -> None:
        import logging
        logging.getLogger("BS_Video_Tiled_Refine").info("[BS Video Bridge] %s", msg)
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
    A = video_a.to("cpu", torch.float32)[..., :3]
    B = video_b.to("cpu", torch.float32)[..., :3]
    say(info.describe())
    for name, frames_in in (("video_a", A), ("video_b", B)):      # (not `clip`: that is the CLIP model, a parameter)
        cw, ch = int(frames_in.shape[2]), int(frames_in.shape[1])
        if (cw, ch) != (W, H):
            if not params.auto_resize:
                raise ValueError(f"{name} is {cw}x{ch} but the bridge is generated at {W}x{H}: feed clips at the inference size "
                                 f"(or set width / height to {cw}x{ch}), or switch auto_resize on to rescale them here")
            say(f"{name}: {cw}x{ch} -> {W}x{H} (auto_resize, lanczos; the output clips are at this size too)")
    if A.shape[2] != W or A.shape[1] != H:
        A = resize_frames(A, W, H, "lanczos")
    if B.shape[2] != W or B.shape[1] != H:
        B = resize_frames(B, W, H, "lanczos")
    len_a, len_b = int(A.shape[0]), int(B.shape[0])
    nw, nh = h3_native_canvas(W, H)
    if (W, H) != (nw, nh):
        say(f"NOTE: {W}x{H} is not H3's native canvas for this aspect ({nw}x{nh}); the fill is generated from noise, so the "
            f"native canvas is where the model is most reliable")

    # ---- layout
    ctx_a_req, ctx_b_req = resolve_contexts(params)
    plan = plan_bridge(ctx_a_req, ctx_b_req, int(params.generation_frames))
    if len_a < plan.ctx_a or len_b < plan.ctx_b:
        raise ValueError(f"video_a has {len_a} frames and video_b {len_b}: the contexts need {plan.ctx_a} and {plan.ctx_b}")
    say(plan.describe())
    say(f"the model never sees the rest of A ({len_a - plan.ctx_a} frames) or B ({len_b - plan.ctx_b} frames)")
    say(f"output: {len_a} frames of A (the originals) + {plan.fill} new + {len_b} frames of B (the originals) = {len_a + plan.fill + len_b} frames; "
        f"the new frames are output frames {len_a}-{len_a + plan.fill - 1}, junctions at frames {len_a} and {len_a + plan.fill}")
    if plan.total > H3_MAX_TRAINED_FRAMES:
        say(f"WARNING: {plan.total} frames is above H3's trained range ({H3_MAX_TRAINED_FRAMES})")
    if positive is None:
        positive, desc = build_reference_conditioning(clip, vae, audio_vae, params.prompt, W, H, plan.total, A, B, params.reference_mode,
                                                      int(params.ref_tail_frames))
        say(f"conditioning built by the node (MiniMax H3 Reference to Video): {desc}")
    injects_clean = core_inpaint_injects_clean(model)
    guide_on = (params.h3_guide == GUIDE_ON) or (params.h3_guide == GUIDE_AUTO and not injects_clean)
    if guide_on and (plan.guide_a == 0 and plan.guide_b == 0):
        say("guide clips need at least 5 context frames on a side: none added")
        guide_on = False
    lock_txt = ("this ComfyUI injects the locked rows at cond strength (0.999 clean) and labels them as condition tokens at every step"
                if injects_clean else "this ComfyUI re-noises locked rows at the sigma of each step (or cannot be probed)")
    if guide_on:
        say(f"anchors: noise-mask lock on the context tokens ({lock_txt}) AND keyframe guide clips, H3's trained conditioning: "
            f"A {plan.guide_a} frames at frame 0, B {plan.guide_b} frames at frame {plan.total - plan.guide_b}")
    else:
        say(f"anchors: noise-mask lock only ({lock_txt}); h3_guide is off")
    ref_rows, n_ref_img, n_ref_vid = reference_rows(positive)

    # ---- audio plan
    audio_ctx = audio_vae is not None and (audio_a is not None or audio_b is not None)
    if audio_vae is None:
        say("audio: no audio_vae connected: the audio stream is generated blind and discarded (audio output = None)")
    elif not audio_ctx:
        say("audio: audio_vae connected but no soundtracks: the gap's audio is generated without context; audio output = silence + gap + silence")
    else:
        say(f"audio: {'A tail' if audio_a is not None else 'silence'} ({plan.audio_a_end} of {plan.audio_t} audio tokens locked) + generated gap + "
            f"{'B head' if audio_b is not None else 'silence'} ({plan.audio_t - plan.audio_b_start} tokens locked); the output soundtrack is "
            f"A + the generated gap (level matched to the contexts) + B")

    # ---- windows, schedule, cost
    budget = VRAM_BUDGETS[params.vram_budget]
    wp: WindowPlan = choose_windows(W, H, info, plan.tokens, budget, int(params.min_overlap), params.window_mode)
    say(f"windows: {wp.describe()}; vram_budget '{params.vram_budget}'")
    if wp.count > 1:
        say(f"NOTE: {wp.count} spatial windows fused at every step: the fill is generated from noise inside each window; "
            f"expect weaker global coherence than one window at the native canvas ({nw}x{nh})")
    patches = int(math.ceil(W / 32)) * int(math.ceil(H / 32))
    guide_tokens = ((2 + 5 * ((plan.guide_a - 5) // 17) if plan.guide_a else 0) + (2 + 5 * ((plan.guide_b - 5) // 17) if plan.guide_b else 0)) if guide_on else 0
    guide_rows = guide_tokens * patches
    total_rows = wp.tokens + guide_rows + ref_rows
    if ref_rows:
        say(f"references: {n_ref_img} image(s) + {n_ref_vid} video(s) in the conditioning = {ref_rows:,} rows on EVERY forward "
            f"({100.0 * ref_rows / max(1, wp.tokens):.0f}% of the bridge's own {wp.tokens:,}); they pass through untouched")
        if ref_rows > 1.5 * wp.tokens:
            say("WARNING: the references cost more than the bridge itself, every step. A reference VIDEO only needs to show the camera's speed and "
                "the look: feed a SHORT clip (the a_tail output of Video Bridge Reference Frames, 56 frames = 17 tokens) instead of the whole clip")
        elif n_ref_vid:
            say("NOTE: a reference video of A is the camera-speed cue the NKD bridge recipe relies on (the clip's own motion, not the model's prior)")
    else:
        say("references: none in the conditioning. The NKD bridge recipe feeds A's last frame and B's first frame as reference images and clip A "
            "as a reference video (see Video Bridge Reference Frames): without a reference video the fill moves at the model's own speed")
    ms = model.get_model_object("model_sampling")
    if sigmas is not None:
        sig = torch.as_tensor(sigmas).detach().float().flatten().cpu()
        if sig[0].item() < 0.999:
            say(f"WARNING: the sigmas start at {sig[0].item():.3f}: a bridge generates from pure noise, the first sigma should be 1.0")
    else:
        sig = bridge_schedule(ms, int(params.steps), params.scheduler)
    n_steps = int(sig.numel()) - 1
    say(f"schedule ({n_steps} steps, {params.scheduler if sigmas is None else 'sigmas input'}): {describe_schedule(sig)}")
    if has_lora(model) and n_steps > 8:
        say(f"NOTE: a LoRA is applied and the schedule has {n_steps} steps: a few-step LoRA wants its own count (4 with the 4-step, 8 with the 8-step)")
    fwd_units = (wp.win_w * wp.win_h / 1e6) * plan.total * (total_rows / max(1, wp.tokens))
    af = attention_factor(total_rows)
    planned = (wp.count * n_steps * fwd_units * af + 2.0 * (W * H / 1e6) * plan.total) * params.seconds_per_unit
    say(f"plan: {wp.count} window(s) x {n_steps} steps = {wp.count * n_steps} DiT forwards of {wp.tokens:,} bridge rows"
        + (f" + {guide_rows:,} guide" if guide_rows else "") + (f" + {ref_rows:,} reference" if ref_rows else "") +
        f" = {total_rows:,} rows in attention (factor x{af:.2f}), 1 VAE encode + 1 decode -> ~{fmt_seconds(planned)} at {params.seconds_per_unit:g} s/unit")

    placeholder = _placeholder_fill(A[-1], B[0], plan.fill)
    if params.dry_run:
        say("dry run: nothing sampled; the fill is a crossfade between A's last frame and B's first")
        show(f"dry run: ~{fmt_seconds(planned)} planned")
        frames = torch.cat([A, placeholder, B], dim=0)
        return BridgeResult(frames, placeholder, torch.cat([A[-plan.ctx_a:], placeholder, B[:plan.ctx_b]], dim=0), None, "\n".join(report),
                            plan, wp.count, planned)

    # ---- encode the working clip
    if params.flush_first:
        before, after = flush_vram()
        say("flushed every model from VRAM before starting" + (f": {before:,.0f} MB free -> {after:,.0f} MB free" if before is not None and after is not None else ""))
    work = torch.cat([A[-plan.ctx_a:], placeholder, B[:plan.ctx_b]], dim=0).contiguous()
    show("encoding the contexts")
    if params.free_vram_before_vae:
        flush_vram()
    tiling = VaeTiling(params.tiled_vae)
    video = encode_frames(vae, work, tiling).to("cpu", torch.float32)
    if int(video.shape[2]) != plan.tokens:
        raise RuntimeError(f"the VAE produced {int(video.shape[2])} latent frames for {plan.total} frames, expected {plan.tokens}")
    flex = float(max(0.0, min(0.9, params.context_flex)))
    vm = torch.ones_like(video)
    vm[:, :, :plan.tok_a] = flex
    vm[:, :, plan.tokens - plan.tok_b:] = flex
    if flex > 0:
        say(f"context flex {flex:g}: the context tokens run at {flex:.0%} of each step's sigma instead of being pinned (mask {flex:g}), so they can "
            f"drift a little to meet the fill; the guide clips keep pulling them to the originals, and the output crossfades each context from "
            f"the original frames to the model's version over its {plan.ctx_a} / {plan.ctx_b} frames (100% the model's at the joins)")
    # audio stream
    sr_vae = int(getattr(audio_vae, "audio_sample_rate", 44100)) if audio_vae is not None else 44100
    audio_lat = torch.zeros((1, 32, 2, plan.audio_t), dtype=torch.float32)
    am = torch.ones_like(audio_lat)
    if audio_ctx:
        seg_a = audio_segment(audio_a, plan.ctx_a / H3_FPS, True, sr_vae, 2)
        seg_gap = torch.zeros((1, 2, int(round(plan.fill / H3_FPS * sr_vae))), dtype=torch.float32)
        seg_b = audio_segment(audio_b, plan.ctx_b / H3_FPS, False, sr_vae, 2)
        audio_lat = encode_audio(audio_vae, torch.cat([seg_a, seg_gap, seg_b], dim=-1), plan.audio_t)
        if audio_a is not None:
            am[..., :plan.audio_a_end] = 0.0
        if audio_b is not None:
            am[..., plan.audio_b_start:] = 0.0
    # conditioning: guides (optional), references untouched
    pos, neg = positive, (negative if negative is not None else positive)
    if guide_on:
        kfs = []
        if plan.guide_a:
            kf = {"resolved_frame_index": 0, "latent": encode_frames(vae, work[:plan.guide_a], tiling).to("cpu", torch.float32)}
            if audio_ctx and audio_a is not None:
                kf["audio_latent"] = audio_lat[..., :h3_audio_range(0, plan.guide_a)[1]].clone()
            kfs.append(kf)
        if plan.guide_b:
            g0 = plan.total - plan.guide_b
            kf = {"resolved_frame_index": g0, "latent": encode_frames(vae, work[g0:], tiling).to("cpu", torch.float32)}
            if audio_ctx and audio_b is not None:
                kf["audio_latent"] = audio_lat[..., h3_audio_range(g0, plan.total)[0]:].clone()
            kfs.append(kf)

        def with_guides(cond):
            out = []
            for item in cond:
                emb, d = item[0], dict(item[1]) if len(item) > 1 and item[1] is not None else {}
                old = [k for k in (d.get("minimax_keyframes") or []) if 0 <= int(k.get("resolved_frame_index", 0)) < plan.total]
                d["minimax_keyframes"] = old + kfs
                out.append([emb, d])
            return out
        pos, neg = with_guides(pos), with_guides(neg)
        say("guide clips: " + ", ".join(f"{int(k['latent'].shape[2])} tokens at frame {k['resolved_frame_index']}" +
                                       (" + audio" if k.get("audio_latent") is not None else "") for k in kfs))
    else:
        pos, neg = _cond_set(pos, {}), _cond_set(neg, {})
    # model: spatial windows only when needed
    m = model
    if wp.count > 1:
        tw, th = latent_tile_units(wp.win_w, info), latent_tile_units(wp.win_h, info)
        ov_cells = max(0, int(round(wp.overlap / max(1, info.spatial))))
        m, _ = patch_model_with_tiling(model, info, tw, th, ov_cells, 0, 0, params.fuse_method)
    guider = build_guider(m, pos, neg, float(params.cfg))
    piece = {"samples": make_nested([video, audio_lat]), "noise_mask": make_nested([vm, am])}

    def on_step(st, tot):
        elapsed = time.perf_counter() - t_start
        show(f"bridge step {st + 1}/{tot} ({wp.count} window(s)) · elapsed {fmt_seconds(elapsed)}")

    show(f"bridge step 1/{n_steps}")
    t_sample = time.perf_counter()
    outl = sample_latent(guider, piece, sampler, sig, int(params.seed), preview=params.preview, on_step=on_step)
    say(f"sampling took {fmt_seconds(time.perf_counter() - t_sample)} ({n_steps} steps, includes loading the DiT)")
    out_video = streams(outl)[0] if is_nested(outl) else outl
    out_audio = streams(outl)[1] if is_nested(outl) and len(streams(outl)) > 1 else None
    del guider, piece
    show("decoding")
    if params.free_vram_before_vae:
        flush_vram()
    dec = decode_latent(vae, out_video, tiling)
    if int(dec.shape[0]) < plan.total:
        raise RuntimeError(f"the VAE decoded {int(dec.shape[0])} frames, expected {plan.total}")
    dec = dec[:plan.total]
    fill = dec[plan.fill_start:plan.fill_end].contiguous()
    edge = max(0, min(int(params.decoded_edge), plan.ctx_a, plan.ctx_b))
    if flex > 0:
        edge = 0
    # the H3 VAE decoder decodes every 17-frame clip together with 2 tokens of the next one and crossfades the first 5 frames of
    # each clip between the two versions, so the model's decode is smooth ACROSS the clip boundary where the join sits; keeping
    # `edge` decoded frames of each context (instead of the originals) keeps that crossfade in the output
    frames = torch.cat([A[:len_a - edge], dec[plan.ctx_a - edge:plan.fill_end + edge], B[edge:]], dim=0) if edge else torch.cat([A, fill, B], dim=0)
    blend = max(0, min(int(params.join_blend), plan.ctx_a - edge, plan.ctx_b - edge))
    if flex > 0:
        blend = 0
        _blend_junction(frames, len_a - plan.ctx_a, dec[:plan.ctx_a], rising=True)
        _blend_junction(frames, len_a + plan.fill, dec[plan.fill_end:], rising=False)
        say(f"junctions: each context crossfaded from the originals to the model's version over its whole length ({plan.ctx_a} / {plan.ctx_b} "
            f"frames), so the joins are 100% the model's own continuous decode (context_flex)")
    elif blend:
        _blend_junction(frames, len_a - edge - blend, dec[plan.ctx_a - edge - blend:plan.ctx_a - edge], rising=True)
        _blend_junction(frames, len_a + plan.fill + edge, dec[plan.fill_end + edge:plan.fill_end + edge + blend], rising=False)
    if flex <= 0:
        say(f"junctions: " + (f"the last {edge} frames of A and the first {edge} of B are the model's decode of them (decoded_edge; the VAE decoder "
                              f"crossfades clips over 5 frames, so the joins sit inside that crossfade)" if edge else "exact cut on the clip boundary, the original frames untouched")
            + (f"; plus {blend} frames on each side crossfaded between the originals and the decode (join_blend)" if blend else ""))

    # ---- audio output
    audio_out: Optional[dict] = None
    if audio_vae is not None and out_audio is not None:
        wav, sr_out = decode_audio(audio_vae, out_audio)
        ch = int(wav.shape[1])
        s_fill0, s_fill1 = int(round(plan.fill_start / H3_FPS * sr_out)), int(round(plan.fill_end / H3_FPS * sr_out))
        gap = wav[..., s_fill0:s_fill1]
        want = int(round(plan.fill / H3_FPS * sr_out))
        if gap.shape[-1] < want:
            gap = torch.cat([gap, torch.zeros((1, ch, want - gap.shape[-1]), dtype=torch.float32)], dim=-1)
        if audio_ctx:
            ref = torch.cat([audio_segment(audio_a, plan.ctx_a / H3_FPS, True, sr_out, ch) if audio_a is not None else torch.zeros(1, ch, 0),
                             audio_segment(audio_b, plan.ctx_b / H3_FPS, False, sr_out, ch) if audio_b is not None else torch.zeros(1, ch, 0)], dim=-1)
            got = torch.cat([wav[..., :s_fill0] if audio_a is not None else torch.zeros(1, ch, 0),
                             wav[..., s_fill1:] if audio_b is not None else torch.zeros(1, ch, 0)], dim=-1)
            r_ref, r_got = _rms(ref), _rms(got)
            gain = max(0.05, min(20.0, r_ref / r_got)) if r_got > 1e-6 and r_ref > 1e-6 else 1.0
            gap = gap * gain
            say(f"audio: gap level matched to the contexts (gain x{gain:.2f}), {sr_out} Hz")
        else:
            std = float(gap.std()) * 5.0
            gap = gap / max(1.0, std)
        full_a = audio_segment(audio_a, len_a / H3_FPS, True, sr_out, ch)
        full_b = audio_segment(audio_b, len_b / H3_FPS, False, sr_out, ch)
        audio_out = {"waveform": torch.cat([full_a, gap, full_b], dim=-1).contiguous(), "sample_rate": sr_out}
    if params.stage_prefix:
        _, summary = save_stage(f"{params.stage_prefix}_bridge", dec, audio_out, None, float(H3_FPS), "\n".join(report), "fp16")
        say(f"saved {summary}")
    del outl, out_video
    free_vram_between_tiles()
    say(fill_anatomy(A[-plan.ctx_a:], B[:plan.ctx_b], fill))
    m_dec = _motion(dec[plan.fill_start:plan.fill_end])
    say(f"junction steps inside the model's own decode: A|new {_mad(dec[plan.ctx_a - 1], dec[plan.ctx_a]):.3f}, new|B "
        f"{_mad(dec[plan.fill_end - 1], dec[plan.fill_end]):.3f} (a normal frame step there is {m_dec:.3f}); in the OUTPUT: "
        f"{_mad(frames[len_a - 1], frames[len_a]):.3f} and {_mad(frames[len_a + plan.fill - 1], frames[len_a + plan.fill]):.3f}")
    # the model's own decode of the locked contexts vs the originals: a VAE-level step at a junction shows here, not in the fill
    say(f"context round trip: the model's version of the context frames differs from the originals by {_mad(dec[:plan.ctx_a], A[-plan.ctx_a:]):.3f} (A) / "
        f"{_mad(dec[plan.fill_end:], B[:plan.ctx_b]):.3f} (B) mean abs (VAE loss is ~0.01; with context_flex a little more is expected; > 0.05 = the anchor did not hold)")
    _, ctext = continuity_scan(frames, None, 3, [len_a, len_a + plan.fill])
    say(ctext.replace("a section boundary", "a junction"))
    if wp.count > 1:
        say(seam_scan(fill[int(fill.shape[0]) // 2], None))
    elapsed = time.perf_counter() - t_start
    say(f"done in {fmt_seconds(elapsed)} (planned ~{fmt_seconds(planned)})")
    show(f"done in {fmt_seconds(elapsed)}")
    return BridgeResult(frames.contiguous(), fill, dec.contiguous(), audio_out, "\n".join(report), plan, wp.count, planned)
