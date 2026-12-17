# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Latent-space upscale for video latents (AV aware) and the matching conditioning rescale.

Why: the MiniMax H3 VAE is a 5B-parameter model; a decode -> pixel upscale -> encode round trip at 2K is slow
and its internal 256 px tiling leaves artifacts. Resizing the clean latent instead is instant, keeps the
pipeline in latent space and lets the DiT re-synthesise detail from `start_sigma`. This is the same
operation as core `LatentUpscaleBy`, but:
  * it works on joint audio-video NestedTensor latents (only the video stream is resized, audio and the
    per-stream noise mask travel untouched),
  * the target is snapped to the model geometry (pixel multiple of `align_px`, so latent sizes are
    multiples of the DiT patch and never odd),
  * the conditioning can be brought onto the new grid: H3 keyframe latents are packed "sharing the target
    spatial grid" by the DiT, so they MUST match it; H3 reference latents are optionally scaled by the same
    factor so their relative size to the canvas is preserved (what rockerBOO / Tr1dae do); LTX guide
    frames are stripped (they are appended latent frames tied to the old grid).
Learned 2x upscalers (Mamad8 architecture, Tr1dae checkpoint for H3; the official LTX-2 latent upsampler in
core) give better detail than interpolation; use them on the separated video stream when available, this
node covers the generic, dependency-free path.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from .adapters import VideoModelInfo, map_cond
from .families import Family
from .grid import snap_round, snap_up
from .nested import join_latent, split_latent
from .vae_io import VaeTiling, decode_latent, encode_frames, resize_frames

log = logging.getLogger("BS_Video_Tiled_Refine")

# "vae_roundtrip": decode -> pixel resize -> encode, ONCE for the whole clip (exact, the VAE tiles internally).
# The interpolating methods act on latent cells. On MiniMax H3 every latent token is a vector that a ViT
# decoder turns into a 16x16x4 pixel block, so componentwise interpolation (bicubic / bilinear / area)
# shortens tokens at content edges and pushes them off-manifold: the refine pass then "invents" texture at
# every odd token and the result looks like frosted glass. bislerp slerps direction and interpolates
# magnitude separately (norm preserving) and nearest-exact duplicates tokens (exact norms, blocky), so
# those are the only interpolators worth using on H3; vae_roundtrip is the safe default.
LATENT_METHODS = ["vae_roundtrip", "bislerp", "nearest-exact", "bicubic", "bilinear", "area"]
INTERP_METHODS = [m for m in LATENT_METHODS if m != "vae_roundtrip"]


def target_size(src_h_lat: int, src_w_lat: int, info: VideoModelInfo, scale_by: float, width_px: int = 0,
                height_px: int = 0) -> tuple[int, int, int, int]:
    """-> (h_lat, w_lat, height_px, width_px) snapped to the model alignment (latent multiple of the patch)."""
    s, align = int(info.spatial), int(info.align_px)
    if width_px > 0 and height_px > 0:
        W, H = int(width_px), int(height_px)
    else:
        W, H = src_w_lat * s * float(scale_by), src_h_lat * s * float(scale_by)
    W = max(align, snap_round(round(W), align))
    H = max(align, snap_round(round(H), align))
    return H // s, W // s, H, W


def _resize_5d(x: torch.Tensor, h: int, w: int, method: str) -> torch.Tensor:
    """[B,C,T,h0,w0] -> [B,C,T,h,w] with a core-compatible method (bislerp needs ComfyUI)."""
    if (x.shape[-2], x.shape[-1]) == (h, w):
        return x
    b, c, t = x.shape[0], x.shape[1], x.shape[2]
    flat = x.movedim(2, 1).reshape(b * t, c, x.shape[-2], x.shape[-1]).float()
    try:
        import comfy.utils  # lazy: bislerp and the exact core resamplers
        out = comfy.utils.common_upscale(flat, w, h, method, "disabled")
    except ImportError:
        if method == "bislerp":
            out = _norm_preserving_resize(flat, h, w)
        else:
            mode = {"nearest-exact": "nearest-exact", "area": "area", "bilinear": "bilinear"}.get(method, "bicubic")
            kw = {"align_corners": False} if mode in ("bilinear", "bicubic") else {}
            out = F.interpolate(flat, size=(h, w), mode=mode, **kw)
    return out.reshape(b, t, c, h, w).movedim(1, 2).to(x.dtype)


def _norm_preserving_resize(flat: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Fallback for bislerp without ComfyUI: interpolate the unit direction and the magnitude separately."""
    mag = flat.norm(dim=1, keepdim=True)
    direction = flat / mag.clamp(min=1e-8)
    d = F.interpolate(direction, size=(h, w), mode="bilinear", align_corners=False)
    d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-8)
    m = F.interpolate(mag, size=(h, w), mode="bilinear", align_corners=False)
    return d * m


def upscale_video_latent(latent: dict, info: VideoModelInfo, scale_by: float, method: str = "vae_roundtrip",
                         width_px: int = 0, height_px: int = 0, vae=None, tiled_vae: bool = True,
                         pixel_method: str = "lanczos") -> tuple[dict, str]:
    """Resize the video stream of a latent dict (plain 5D or AV nested). Returns (latent, description).
    `vae` is required for method "vae_roundtrip" (one decode + pixel resize + one encode of the whole clip)."""
    if method not in LATENT_METHODS:
        raise ValueError(f"upscale_method must be one of {LATENT_METHODS}")
    video_l, audio_l = split_latent(latent)
    v = video_l["samples"]
    if v.ndim != 5:
        raise ValueError("expected a 5D video latent [B, C, T, H, W]")
    h_lat, w_lat, H, W = target_size(int(v.shape[-2]), int(v.shape[-1]), info, scale_by, width_px, height_px)
    out = dict(video_l)
    if method == "vae_roundtrip":
        if vae is None:
            raise ValueError("latent upscale method vae_roundtrip needs the VAE input (decode -> resize -> encode)")
        if (h_lat, w_lat) == (int(v.shape[-2]), int(v.shape[-1])):
            out["samples"] = v
        else:
            tiling = VaeTiling(tiled_vae)
            frames = decode_latent(vae, v, tiling)
            frames = resize_frames(frames, W, H, pixel_method)
            out["samples"] = encode_frames(vae, frames, tiling).to("cpu", torch.float32).contiguous()
            del frames
    else:
        out["samples"] = _resize_5d(v, h_lat, w_lat, method).contiguous()
    mask = video_l.get("noise_mask", None)
    if isinstance(mask, torch.Tensor) and mask.ndim >= 4:
        m = mask if mask.ndim == 5 else mask.unsqueeze(0)
        out["noise_mask"] = _resize_5d(m.float(), h_lat, w_lat, "nearest-exact")
    for key in ("downscale_ratio_spacial", "downscale_ratio_temporal"):
        out.pop(key, None)
    desc = (f"latent {int(v.shape[-1])}x{int(v.shape[-2])} -> {w_lat}x{h_lat} cells ({int(v.shape[-1]) * info.spatial}x"
            f"{int(v.shape[-2]) * info.spatial} -> {W}x{H} px, {method}, align {info.align_px}px)")
    if method in ("bicubic", "bilinear", "area") and info.family == Family.H3:
        log.warning("[BS Video Latent Upscale] %s interpolation of MiniMax H3 latents pushes tokens off-manifold (frosted-glass "
                    "look after refining); prefer vae_roundtrip or bislerp", method)
    return join_latent(out, audio_l), desc


# ----------------------------------------------------------------------------- conditioning
def _grid_of(latent: dict) -> tuple[int, int]:
    v = split_latent(latent)[0]["samples"]
    return int(v.shape[-2]), int(v.shape[-1])


def upscale_conditioning(cond, info: VideoModelInfo, src_hw: tuple[int, int], dst_hw: tuple[int, int],
                         method: str = "bislerp", rescale_refs: bool = True):
    """Bring clip-level conditioning from the source latent grid `src_hw` to the target grid `dst_hw`.
    Conditioning latents are always interpolated (no VAE round trip): `vae_roundtrip` maps to bislerp here."""
    sh, sw = src_hw
    dh, dw = dst_hw
    if (sh, sw) == (dh, dw):
        return cond
    if method == "vae_roundtrip":
        method = "bislerp"
    fam, patch = info.family, max(1, info.patch_hw)
    fy, fx = dh / sh, dw / sw

    def h3(d: dict) -> dict:
        kfs = d.get("minimax_keyframes", None)
        if kfs:
            out = []
            for kf in kfs:
                nk = dict(kf)
                lat = kf.get("latent", None)
                if isinstance(lat, torch.Tensor) and lat.ndim == 5:
                    nk["latent"] = _resize_5d(lat, dh, dw, method)
                out.append(nk)
            d["minimax_keyframes"] = out
        refs = d.get("minimax_refs", None)
        if refs and rescale_refs:
            out = []
            for blk in refs:
                nb = dict(blk)
                lat = blk.get("latent", None)
                if isinstance(lat, torch.Tensor) and lat.ndim == 5:
                    rh = max(patch, snap_up(round(lat.shape[-2] * fy), patch))
                    rw = max(patch, snap_up(round(lat.shape[-1] * fx), patch))
                    nb["latent"] = _resize_5d(lat, rh, rw, method)
                    nb["latent_h"], nb["latent_w"] = rh, rw
                out.append(nb)
            d["minimax_refs"] = out
        return d

    def ltx(d: dict) -> dict:
        if d.get("keyframe_idxs", None) is not None:
            d["keyframe_idxs"] = None
        if d.get("guide_attention_entries", None) is not None:
            d["guide_attention_entries"] = None
        return d

    fn = {Family.H3: h3, Family.LTX: ltx}.get(fam, lambda d: d)
    return map_cond(cond, fn)


def upscale_conditioning_for_latents(cond, info: VideoModelInfo, source_latent: dict, target_latent: dict,
                                     method: str = "bislerp", rescale_refs: bool = True):
    return upscale_conditioning(cond, info, _grid_of(source_latent), _grid_of(target_latent), method, rescale_refs)
