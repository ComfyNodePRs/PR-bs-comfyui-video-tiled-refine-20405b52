# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Helpers for ComfyUI joint audio-video latents (`comfy.nested_tensor.NestedTensor`).

A NestedTensor holds `.tensors = [video, audio, ...]` and `.is_nested = True`. The sampler packs it into
one flat tensor (`comfy.utils.pack_latents`) and the model unpacks it again from `latent_shapes`.
Only the VIDEO stream is ever tiled by this pack; audio travels whole.
Mirrors core `LTXVSeparateAVLatent` / `LTXVConcatAVLatent` for the latent-dict split / join.
"""
from __future__ import annotations

from typing import Optional

import torch


def is_nested(x) -> bool:
    return bool(getattr(x, "is_nested", False)) and hasattr(x, "tensors")


def streams(x) -> list[torch.Tensor]:
    return list(x.tensors) if is_nested(x) else [x]


def video_of(x) -> torch.Tensor:
    return streams(x)[0]


def audio_of(x) -> Optional[torch.Tensor]:
    s = streams(x)
    return s[1] if len(s) > 1 else None


def make_nested(tensors: list[torch.Tensor]):
    """Build a comfy NestedTensor (single tensor passthrough when only one stream is given)."""
    if len(tensors) == 1:
        return tensors[0]
    from comfy.nested_tensor import NestedTensor  # lazy: only needed on a real ComfyUI
    return NestedTensor(list(tensors))


def latent_shapes(x) -> list[torch.Size]:
    return [t.shape for t in streams(x)]


def split_latent(latent: dict) -> tuple[dict, Optional[dict]]:
    """(video_latent, audio_latent | None) latent dicts, keeping `noise_mask` per stream."""
    samples = latent["samples"]
    if not is_nested(samples):
        return latent, None
    parts = streams(samples)
    video = dict(latent)
    video["samples"] = parts[0]
    audio = dict(latent)
    audio["samples"] = parts[1]
    mask = latent.get("noise_mask", None)
    if mask is not None:
        masks = streams(mask)
        video["noise_mask"] = masks[0]
        if len(masks) > 1:
            audio["noise_mask"] = masks[1]
        else:
            audio.pop("noise_mask", None)
    return video, audio


def join_latent(video: dict, audio: Optional[dict]) -> dict:
    """Re-join the streams into one AV latent dict (video first)."""
    if audio is None:
        return video
    out = {}
    out.update(audio)
    out.update(video)
    out["samples"] = make_nested([video["samples"], audio["samples"]])
    vm = video.get("noise_mask", None)
    am = audio.get("noise_mask", None)
    if vm is not None or am is not None:
        if vm is None:
            vm = torch.ones_like(video["samples"])
        if am is None:
            am = torch.ones_like(audio["samples"])
        out["noise_mask"] = make_nested([vm, am])
    else:
        out.pop("noise_mask", None)
    return out


def av_noise_mask(video: torch.Tensor, audio: Optional[torch.Tensor], video_mask: Optional[torch.Tensor],
                  audio_denoise: float):
    """Per-stream denoise mask: the video mask (or all ones) and a constant `audio_denoise` for audio.
    On MiniMax H3 a mask value m runs a row at sigma = m * sigma, so 0 pins the pass-1 audio exactly
    (the "audio lock" of the community latent upscalers) and 1 lets the model remix it."""
    vm = video_mask if video_mask is not None else torch.ones_like(video)
    if audio is None:
        return vm
    am = torch.full_like(audio, float(max(0.0, min(1.0, audio_denoise))))
    return make_nested([vm, am])
