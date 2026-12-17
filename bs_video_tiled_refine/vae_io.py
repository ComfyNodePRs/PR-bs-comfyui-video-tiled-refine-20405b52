# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""VAE decode / encode and pixel resize helpers.

Pixel clips are ComfyUI IMAGE tensors [T, H, W, 3] in [0, 1] (float32, CPU). Video latents are
[1, C, T', h, w]. The tiled paths mirror the unit conversions of the core `VAEDecodeTiled` /
`VAEEncodeTiled` nodes exactly (decode_tiled takes latent units, encode_tiled takes pixel units).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from .families import Family
from .frame_grid import h3_audio_t, snap_frames
from .nested import make_nested

log = logging.getLogger("BS_Video_Tiled_Refine")


@dataclass
class VaeTiling:
    enabled: bool = True
    tile_size: int = 512
    overlap: int = 64
    temporal_size: int = 64
    temporal_overlap: int = 8


def _frames_5d_to_4d(images: torch.Tensor) -> torch.Tensor:
    if images.ndim == 5:  # [B, T, H, W, C] -> [B*T, H, W, C]
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def decode_latent(vae, latent: torch.Tensor, tiling: VaeTiling | None = None) -> torch.Tensor:
    """Video latent [1,C,T',h,w] -> frames [T,H,W,3] (CPU float32)."""
    tiling = tiling or VaeTiling(enabled=False)
    if tiling.enabled:
        tile_size, overlap = int(tiling.tile_size), int(tiling.overlap)
        temporal_size, temporal_overlap = int(tiling.temporal_size), int(tiling.temporal_overlap)
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        if temporal_size < temporal_overlap * 2:
            temporal_overlap = temporal_overlap // 2
        temporal_compression = vae.temporal_compression_decode()
        if temporal_compression is not None:
            temporal_size = max(2, temporal_size // temporal_compression)
            temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // temporal_compression))
        else:
            temporal_size = None
            temporal_overlap = None
        compression = vae.spacial_compression_decode()
        images = vae.decode_tiled(latent, tile_x=tile_size // compression, tile_y=tile_size // compression,
                                  overlap=overlap // compression, tile_t=temporal_size, overlap_t=temporal_overlap)
    else:
        images = vae.decode(latent)
    images = _frames_5d_to_4d(images)
    return images.to(device="cpu", dtype=torch.float32)


def encode_frames(vae, frames: torch.Tensor, tiling: VaeTiling | None = None) -> torch.Tensor:
    """Frames [T,H,W,3] -> video latent [1,C,T',h,w]."""
    tiling = tiling or VaeTiling(enabled=False)
    pixels = frames[..., :3]
    if tiling.enabled:
        latent = vae.encode_tiled(pixels, tile_x=int(tiling.tile_size), tile_y=int(tiling.tile_size), overlap=int(tiling.overlap),
                                  tile_t=int(tiling.temporal_size), overlap_t=int(tiling.temporal_overlap))
    else:
        latent = vae.encode(pixels)
    if latent.ndim == 4:  # image VAE fallback: [T,C,h,w] -> [1,C,T,h,w]
        latent = latent.movedim(0, 1).unsqueeze(0)
    return latent


def _resize_bchw(x: torch.Tensor, width: int, height: int, method: str) -> torch.Tensor:
    try:
        import comfy.utils  # lazy: real ComfyUI provides lanczos / bislerp
        return comfy.utils.common_upscale(x, width, height, method, "disabled")
    except ImportError:
        mode = {"nearest-exact": "nearest-exact", "nearest": "nearest", "bilinear": "bilinear", "area": "area"}.get(method, "bicubic")
        if mode in ("bilinear", "bicubic"):
            return torch.nn.functional.interpolate(x, size=(height, width), mode=mode, align_corners=False)
        return torch.nn.functional.interpolate(x, size=(height, width), mode=mode)


def resize_frames(frames: torch.Tensor, width: int, height: int, method: str = "lanczos", chunk: int = 8) -> torch.Tensor:
    """[T,H,W,3] -> [T,height,width,3], processed in frame chunks to bound peak memory."""
    if frames.shape[1] == height and frames.shape[2] == width:
        return frames
    out = torch.empty((frames.shape[0], height, width, frames.shape[3]), dtype=torch.float32)
    for i in range(0, frames.shape[0], max(1, chunk)):
        x = frames[i:i + chunk].movedim(-1, 1).float()
        out[i:i + chunk] = _resize_bchw(x, width, height, method).movedim(1, -1).clamp(0.0, 1.0)
    return out


def upscale_frames(frames: torch.Tensor, width: int, height: int, upscale_model=None, method: str = "lanczos",
                   chunk: int = 4) -> torch.Tensor:
    """Upscale a clip to an exact size. With an UPSCALE_MODEL (ESRGAN class) frames go through the model
    first (in chunks, through the core ImageUpscaleWithModel node so its OOM-tiling logic is reused) and
    are then resized to the exact target; otherwise a plain resize (Lanczos by default)."""
    if upscale_model is None:
        return resize_frames(frames, width, height, method, chunk=max(chunk, 8))
    from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel  # lazy
    node = ImageUpscaleWithModel()
    out = torch.empty((frames.shape[0], height, width, frames.shape[3]), dtype=torch.float32)
    for i in range(0, frames.shape[0], max(1, chunk)):
        up = node.upscale(upscale_model, frames[i:i + chunk])[0]
        out[i:i + chunk] = resize_frames(up.to("cpu", torch.float32), width, height, method, chunk=chunk)
    return out


def pad_frames_to(frames: torch.Tensor, n: int) -> torch.Tensor:
    """Repeat the last frame until the clip has `n` frames (grid alignment), never truncates."""
    t = frames.shape[0]
    if t >= n:
        return frames
    last = frames[-1:].expand(n - t, -1, -1, -1)
    return torch.cat([frames, last], dim=0)


def encode_existing_video(vae, frames: torch.Tensor, info, tiled_vae: bool = True) -> tuple[dict, int]:
    """Frames [T,H,W,3] -> clean latent dict on the model grid (H3: with a silent audio track). Returns (latent, original T)."""
    frames = frames.to("cpu", torch.float32)[..., :3]
    T = int(frames.shape[0])
    T_valid = snap_frames(T, info.family, "up", info.temporal)
    if T_valid != T:
        frames = pad_frames_to(frames, T_valid)
    video = encode_frames(vae, frames, VaeTiling(tiled_vae)).to("cpu", torch.float32)
    if info.family == Family.H3:
        audio = torch.zeros((1, 32, 2, h3_audio_t(T_valid)), dtype=torch.float32)
        return {"samples": make_nested([video, audio])}, T
    return {"samples": video}, T
