# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Model adapter layer: detect the video-model family and derive per-tile conditioning.

Detection prefers live objects over string matching: the BaseModel subclass name (MiniMaxH3, LTXV,
LTXAV), the latent format (channels, spatial / temporal compression), the VAE compression
queries (`spacial_compression_decode`, `temporal_compression_decode`), the DiT patch size and the
`model_sampling` object (CONST check, sigma shift, audio shift).

Per-tile conditioning ("rescale" mode) - what each family actually reads from the cond dict:
  * MiniMax H3: `minimax_keyframes[i]["latent"]` are full-canvas video latents that must share the target
    latent grid (the DiT packs them "sharing the target spatial grid"), so they are resized to the
    upscaled grid and cropped to the tile; `minimax_refs` have their own geometry and pass through.
    There is NO top-level latent_h / latent_w: the packed layout is built from the sampled latent shape.
  * LTX-Video: guide frames are appended to the latent along T with `keyframe_idxs`; for a refine pass
    they are stripped (like `LTXVCropGuides`). `frame_rate` passes through.
  * Any other video model is handled as GENERIC: geometry is read from the live objects and the
    conditioning passes through unchanged.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from .families import Family, DEFAULTS, FamilyDefaults, family_from_string
from .frame_grid import h3_audio_range
from .nested import is_nested, streams

log = logging.getLogger("BS_Video_Tiled_Refine")

COND_MODES = ["rescale", "rebuild", "drop"]
SUPPORTED_FAMILIES_TEXT = "MiniMax H3 and LTX-Video"


class UnsupportedModelFamily(ValueError):
    """Raised when auto-detection recognises a video model family this pack does not support."""


@dataclass
class VideoModelInfo:
    family: Family
    model_class: str = ""
    latent_format: str = ""
    latent_channels: int = 16
    spatial: int = 8
    temporal: int = 4
    patch_hw: int = 2
    is_av: bool = False
    is_const: bool = False
    sampling_class: str = ""
    shift: Optional[float] = None
    audio_shift: Optional[float] = None
    source: str = "defaults"

    @property
    def align_px(self) -> int:
        return int(self.spatial * max(1, self.patch_hw))

    @property
    def defaults(self) -> FamilyDefaults:
        return DEFAULTS.get(self.family, DEFAULTS[Family.GENERIC])

    def describe(self) -> str:
        return (f"family={self.family.value} model={self.model_class or '?'} latent_format={self.latent_format or '?'} "
                f"channels={self.latent_channels} spatial={self.spatial}x temporal~{self.temporal}x patch={self.patch_hw} "
                f"align={self.align_px}px av={self.is_av} sampling={'CONST' if self.is_const else (self.sampling_class or 'flow')} "
                f"shift={self.shift} audio_shift={self.audio_shift} (from {self.source})")


def info_from_defaults(family: Family) -> VideoModelInfo:
    d = DEFAULTS.get(family, DEFAULTS[Family.GENERIC])
    return VideoModelInfo(family, "", "", d.latent_channels, d.spatial, d.temporal, d.patch_hw, d.is_av,
                          d.sampling == "const", "", d.shift, d.audio_shift, "defaults")


# ----------------------------------------------------------------------------- detection
def _base_model(model):
    return getattr(model, "model", None)


def _guess_family(model_class: str, lf_name: str, channels: Optional[int], nested_video_channels: Optional[int]) -> Family:
    mc, lf = model_class.lower(), lf_name.lower()
    if "minimaxh3" in mc or lf.startswith("minimaxh3") or nested_video_channels == 24:
        return Family.H3
    if mc in ("ltxv", "ltxav") or lf in ("ltxv", "ltxav") or "ltx" in mc or channels == 128:
        return Family.LTX
    if mc.startswith("wan") or lf.startswith("wan"):
        raise UnsupportedModelFamily(
            f"[BS Video Tiled Refine] this model family is not supported (model={model_class or '?'}, latent_format={lf_name or '?'}). "
            f"Supported families: {SUPPORTED_FAMILIES_TEXT}.")
    return Family.GENERIC


def detect(model=None, vae=None, latent=None, family_override: str = "auto") -> VideoModelInfo:
    """Build a VideoModelInfo from whatever is available. Never raises on missing objects."""
    override = family_from_string(family_override) if family_override else Family.AUTO
    bm = _base_model(model)
    model_class = type(bm).__name__ if bm is not None else ""
    lf = getattr(bm, "latent_format", None) if bm is not None else None
    lf_name = type(lf).__name__ if lf is not None else ""
    channels = getattr(lf, "latent_channels", None) if lf is not None else None
    lf_spatial = getattr(lf, "spacial_downscale_ratio", None) if lf is not None else None
    lf_temporal = getattr(lf, "temporal_downscale_ratio", None) if lf is not None else None

    nested_video_channels = None
    latent_nested = False
    if latent is not None:
        samples = latent["samples"] if isinstance(latent, dict) else latent
        latent_nested = is_nested(samples)
        v = streams(samples)[0]
        if v.ndim == 5:
            nested_video_channels = int(v.shape[1]) if latent_nested else None
            if channels is None:
                channels = int(v.shape[1])

    guessed = _guess_family(model_class, lf_name, channels, nested_video_channels)
    family = override if override != Family.AUTO else guessed
    if family == Family.GENERIC and override == Family.AUTO:
        log.warning("[BS Video Tiled Refine] could not recognise the model family (model=%s latent_format=%s channels=%s); "
                    "using generic geometry read from the VAE / latent format. Set model_family explicitly if this is wrong.",
                    model_class, lf_name, channels)
    # a forced family that contradicts the loaded model keeps the family defaults over that model's latent format
    trust_model = override == Family.AUTO or guessed == family or guessed == Family.GENERIC
    if not trust_model:
        log.warning("[BS Video Tiled Refine] model_family=%s forced on a model that looks like %s; using %s default geometry",
                    family.value, guessed.value, family.value)
        lf_spatial = lf_temporal = None

    info = info_from_defaults(family)
    info.model_class, info.latent_format = model_class, lf_name
    src = ["defaults"]

    if family == Family.H3:
        info.latent_channels = 24  # MiniMaxH3AV.latent_channels is the max over streams (32); the video stream has 24
    elif channels and trust_model:
        info.latent_channels = int(channels)
        src.append("latent_format")

    if vae is not None:
        try:
            sp = vae.spacial_compression_decode()
            if isinstance(sp, int) and sp > 0:
                info.spatial = int(sp)
                src.append("vae")
        except Exception:
            pass
        try:
            tp = vae.temporal_compression_decode()
            if isinstance(tp, int) and tp > 0 and family != Family.H3:
                info.temporal = int(tp)
        except Exception:
            pass
    elif lf_spatial:
        info.spatial = int(lf_spatial)
        src.append("latent_format")
        if lf_temporal and family != Family.H3:
            info.temporal = int(lf_temporal)

    dm = getattr(bm, "diffusion_model", None) if (bm is not None and trust_model) else None
    ps = getattr(dm, "patch_size", None) if dm is not None else None
    if isinstance(ps, (tuple, list)) and len(ps) >= 3:
        info.patch_hw = int(ps[-1])
        src.append("dit")
    elif isinstance(ps, int):
        info.patch_hw = int(ps)
        src.append("dit")

    info.is_av = latent_nested or info.defaults.is_av or model_class == "LTXAV"

    if model is not None:
        ms = None
        try:
            ms = model.get_model_object("model_sampling")
        except Exception:
            ms = getattr(bm, "model_sampling", None)
        if ms is not None:
            info.sampling_class = type(ms).__name__
            info.is_const = any(k.__name__ == "CONST" for k in type(ms).__mro__)
            info.shift = float(getattr(ms, "shift", info.shift)) if getattr(ms, "shift", None) is not None else info.shift
            a = getattr(ms, "audio_shift", None)
            info.audio_shift = float(a) if a is not None else info.audio_shift
            src.append("model_sampling")
    info.source = "+".join(src)
    return info


# ----------------------------------------------------------------------------- conditioning helpers
def _entries(cond):
    """Yield (container, dict) pairs for raw conds ([emb, dict]) or converted conds (dict)."""
    for item in cond:
        if isinstance(item, dict):
            yield item
        else:
            yield item[1]


def map_cond(cond, fn: Callable[[dict], dict]):
    """Apply `fn` to every cond dict, preserving the raw / converted container structure."""
    out = []
    for item in cond:
        if isinstance(item, dict):
            out.append(fn(dict(item)))
        else:
            out.append([item[0], fn(dict(item[1]))])
    return out


def resize_crop_latent(t: torch.Tensor, dst_h: int, dst_w: int, box_lat: tuple[int, int, int, int],
                       mode: str = "bilinear") -> torch.Tensor:
    """Resize a [B,C,T,h,w] (or [B,C,h,w]) latent to the (dst_h, dst_w) grid and crop (y0, y1, x0, x1)."""
    y0, y1, x0, x1 = box_lat
    kw = {"align_corners": False} if mode in ("linear", "bilinear", "bicubic", "trilinear") else {}
    if t.ndim == 4:
        r = F.interpolate(t.float(), size=(dst_h, dst_w), mode=mode, **kw) if (t.shape[-2], t.shape[-1]) != (dst_h, dst_w) else t.float()
        return r[:, :, y0:y1, x0:x1].to(t.dtype)
    b, c, n, h, w = t.shape
    x = t.movedim(2, 1).reshape(b * n, c, h, w).float()
    if (h, w) != (dst_h, dst_w):
        x = F.interpolate(x, size=(dst_h, dst_w), mode=mode, **kw)
    x = x[:, :, y0:y1, x0:x1]
    return x.reshape(b, n, c, y1 - y0, x1 - x0).movedim(1, 2).to(t.dtype)


@dataclass
class TileRegion:
    """Where a sampled crop sits: pixel crop box on the UPSCALED canvas and the optional frame window."""
    x0: int
    y0: int
    x1: int
    y1: int
    frames: Optional[tuple[int, int]] = None  # (f0, f1) pixel frames of the temporal chunk, None = whole clip

    def latent_box(self, stride: int) -> tuple[int, int, int, int]:
        return self.y0 // stride, self.y1 // stride, self.x0 // stride, self.x1 // stride


class CondTiler:
    """Derives the conditioning of one sampled region from the clip-level conditioning."""

    def __init__(self, info: VideoModelInfo, dst_w: int, dst_h: int,
                 rebuild_fn: Optional[Callable[[torch.Tensor, TileRegion], torch.Tensor]] = None):
        self.info = info
        self.dst_w, self.dst_h = int(dst_w), int(dst_h)
        self.rebuild_fn = rebuild_fn  # (keyframe_latent [1,C,t,h,w], region) -> latent on the region grid

    # --- public
    def tile_cond(self, cond, region: TileRegion, mode: str = "rescale"):
        if mode not in COND_MODES:
            raise ValueError(f"cond_mode must be one of {COND_MODES}")
        fam = self.info.family
        if fam == Family.H3:
            return map_cond(cond, lambda d: self._h3(d, region, mode))
        if fam == Family.LTX:
            return map_cond(cond, self._ltx)
        return map_cond(cond, lambda d: d)

    # --- families
    def _h3(self, d: dict, region: TileRegion, mode: str) -> dict:
        kfs = d.get("minimax_keyframes", None)
        if kfs:
            if mode == "drop":
                d["minimax_keyframes"] = None
            else:
                out = []
                f0, f1 = region.frames if region.frames else (0, None)
                for kf in kfs:
                    idx = int(kf.get("resolved_frame_index", 0))
                    if region.frames and not (f0 <= idx < f1):
                        continue
                    nk = dict(kf)
                    nk["resolved_frame_index"] = idx - f0
                    lat = kf.get("latent", None)
                    if lat is not None:
                        if mode == "rebuild" and self.rebuild_fn is not None:
                            nk["latent"] = self.rebuild_fn(lat, region)
                        else:
                            nk["latent"] = resize_crop_latent(lat, self.dst_h // self.info.spatial, self.dst_w // self.info.spatial,
                                                              region.latent_box(self.info.spatial))
                    out.append(nk)
                d["minimax_keyframes"] = out if out else None
        # minimax_refs keep their own geometry; text token tags are per-token and untouched
        return d

    def _ltx(self, d: dict) -> dict:
        # guide frames live appended in the latent; the refine pass samples fresh crops without them
        if d.get("keyframe_idxs", None) is not None:
            d["keyframe_idxs"] = None
        if d.get("guide_attention_entries", None) is not None:
            d["guide_attention_entries"] = None
        return d


# ----------------------------------------------------------------------------- audio helpers
def audio_slice_for_frames(audio: torch.Tensor, f0: int, f1: int, total_frames: int) -> torch.Tensor:
    """Slice an H3-style audio latent [B,32,2,T_a] to the pixel-frame window [f0, f1)."""
    a0, a1 = h3_audio_range(f0, f1)
    a1 = min(a1, audio.shape[-1])
    a0 = max(0, min(a0, a1 - 1))
    return audio[..., a0:a1]
