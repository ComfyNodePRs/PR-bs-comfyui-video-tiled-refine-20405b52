# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Refine stages on disk: run two refine stages (for example two different models) as SEPARATE prompts.

ComfyUI keeps every loader output of the running prompt cached, so one workflow that holds two big models
keeps both in system RAM even after `unload_all_models` frees the VRAM. The only way to have one model
fully gone before the other starts is two prompts: stage 1 saves its frames (plus the original audio, the
fps and the report) to `<output>/bs_refine_stages/<name>.safetensors`, stage 2 loads them in another
workflow. When the second prompt starts, ComfyUI evicts the cache entries of nodes that are not in it
(the first stage's loaders) and garbage-collects the models.

Frames are stored as float16 by default (2560x1440 x 120 frames = 2.6 GB) or float32 on request.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Optional

import torch

log = logging.getLogger("BS_Video_Tiled_Refine")

STAGE_SUFFIX = ".safetensors"
STAGE_FORMAT = 1
PRECISIONS = ["fp16", "fp32"]

# Folder overrides, empty in normal use (the tests point them at a temporary folder).
STAGE_DIR = ""
DEBUG_DIR = ""


def stage_dir() -> str:
    """ComfyUI's output folder / bs_refine_stages (./output/bs_refine_stages outside ComfyUI)."""
    d = STAGE_DIR
    if not d:
        try:
            import folder_paths  # lazy: ComfyUI
            d = os.path.join(folder_paths.get_output_directory(), "bs_refine_stages")
        except Exception:
            d = os.path.join(os.getcwd(), "output", "bs_refine_stages")
    os.makedirs(d, exist_ok=True)
    return d


def debug_dir(sub: str = "") -> str:
    """`<output>/bs_refine_debug[/sub]`."""
    base = DEBUG_DIR
    if not base:
        try:
            import folder_paths  # lazy: ComfyUI
            base = os.path.join(folder_paths.get_output_directory(), "bs_refine_debug")
        except Exception:
            base = os.path.join(os.getcwd(), "output", "bs_refine_debug")
    d = os.path.join(base, safe_name(sub)) if sub else base
    os.makedirs(d, exist_ok=True)
    return d


def safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip()).strip("._")
    return name or "stage"


def stage_path(name: str) -> str:
    return os.path.join(stage_dir(), safe_name(name) + STAGE_SUFFIX)


def list_stages() -> list[str]:
    d = stage_dir()
    return sorted(f[:-len(STAGE_SUFFIX)] for f in os.listdir(d) if f.endswith(STAGE_SUFFIX))


def stage_signature(name: str) -> str:
    """Cheap change detector for IS_CHANGED: mtime + size of the file (or 'missing')."""
    p = stage_path(name)
    try:
        st = os.stat(p)
        return f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return "missing"


def save_stage(name: str, frames: torch.Tensor, audio: Optional[dict] = None, audio_latent: Optional[dict] = None,
               fps: float = 24.0, report: str = "", precision: str = "fp16", extra: Optional[dict] = None) -> tuple[str, str]:
    """Write frames [T,H,W,3] (+ AUDIO dict, + audio LATENT dict) to one safetensors file. -> (path, summary)."""
    from safetensors.torch import save_file  # lazy: ComfyUI dependency
    path = stage_path(name)
    frames = frames.detach().to("cpu")[..., :3].contiguous()
    T, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    dtype = torch.float16 if precision == "fp16" else torch.float32
    tensors = {"frames": frames.to(dtype).contiguous()}
    meta = {"format": str(STAGE_FORMAT), "frames": str(T), "height": str(H), "width": str(W), "fps": repr(float(fps)),
            "precision": precision, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "report": str(report or "")}
    if audio is not None and isinstance(audio, dict) and audio.get("waveform", None) is not None:
        wav = audio["waveform"].detach().to("cpu", torch.float32).contiguous()
        tensors["audio_waveform"] = wav
        meta["sample_rate"] = str(int(audio.get("sample_rate", 44100)))
    if audio_latent is not None and isinstance(audio_latent, dict) and audio_latent.get("samples", None) is not None:
        tensors["audio_latent"] = audio_latent["samples"].detach().to("cpu", torch.float32).contiguous()
    for k, v in (extra or {}).items():
        meta[str(k)] = str(v)
    save_file(tensors, path, metadata=meta)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    summary = (f"stage '{safe_name(name)}': {T} frames {W}x{H} ({precision}), fps {float(fps):g}, "
               f"audio {'yes' if 'audio_waveform' in tensors else 'no'}, audio latent {'yes' if 'audio_latent' in tensors else 'no'}, "
               f"{size_mb:,.0f} MB -> {path}")
    log.info("[BS Video Refine Stage Save] %s", summary)
    return path, summary


def load_stage(name: str) -> tuple[torch.Tensor, Optional[dict], Optional[dict], float, str]:
    """-> (frames float32 [T,H,W,3], AUDIO dict | None, audio LATENT dict | None, fps, info text)."""
    from safetensors import safe_open  # lazy
    path = stage_path(name)
    if not os.path.isfile(path):
        avail = list_stages()
        raise FileNotFoundError(f"stage '{safe_name(name)}' not found in {stage_dir()}" +
                                (f"; available: {', '.join(avail)}" if avail else "; no stages saved yet"))
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        frames = f.get_tensor("frames").to(torch.float32)
        audio = None
        if "audio_waveform" in keys:
            audio = {"waveform": f.get_tensor("audio_waveform").to(torch.float32), "sample_rate": int(meta.get("sample_rate", "44100"))}
        audio_latent = {"samples": f.get_tensor("audio_latent").to(torch.float32)} if "audio_latent" in keys else None
    fps = float(meta.get("fps", "24.0"))
    info = (f"stage '{safe_name(name)}' saved {meta.get('saved', '?')}: {frames.shape[0]} frames {frames.shape[2]}x{frames.shape[1]} "
            f"({meta.get('precision', '?')}), fps {fps:g}, audio {'yes' if audio is not None else 'no'}, "
            f"audio latent {'yes' if audio_latent is not None else 'no'}")
    if meta.get("report"):
        info += "\n--- stage report ---\n" + meta["report"]
    log.info("[BS Video Refine Stage Load] %s", info.splitlines()[0])
    return frames, audio, audio_latent, fps, info


def stage_info_json(name: str) -> str:
    from safetensors import safe_open  # lazy
    with safe_open(stage_path(name), framework="pt", device="cpu") as f:
        return json.dumps(f.metadata() or {}, indent=1)
