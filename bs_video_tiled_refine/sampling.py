# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Per-tile sampling through the stock ComfyUI sampling stack.

Every tile is sampled exactly like `SamplerCustomAdvanced` would: `guider.sample(noise, latent, sampler,
sigmas, denoise_mask=...)`. ComfyUI applies the model's `noise_scaling` once at `sigmas[0]` (the
CONST-safe hand-off: no manual pre-noise, no double rescale) and `inverse_noise_scaling` at the end.
Nested audio-video latents are packed / unpacked by the guider itself.

Also here: the VRAM diagnostics that tell the user *why* a tile is slow (ComfyUI's activation reservation
leaving no room for the weights, torch.compile warming up, weights streamed from RAM).
"""
from __future__ import annotations

import copy
import logging
from typing import Callable, Optional

import torch

log = logging.getLogger("BS_Video_Tiled_Refine")

MB = 1024 * 1024


def build_guider(model, positive, negative, cfg: float):
    import comfy.samplers  # lazy
    guider = comfy.samplers.CFGGuider(model)
    guider.set_conds(positive, negative)
    guider.set_cfg(float(cfg))
    return guider


def guider_with_conds(guider, transform: Callable[[list], list]):
    """Shallow-copy a guider and rewrite its stored conditioning through `transform` (per cond key).

    Core guiders keep `original_conds` as converted cond lists (list of dicts that still carry the
    original keys such as minimax_keyframes / concat_latent_image), so the per-tile transform can
    operate on those dicts directly, for any CFGGuider subclass (Basic, CFG, DualCFG, custom).
    """
    g = copy.copy(guider)
    oc = getattr(guider, "original_conds", None)
    if oc is None:
        raise ValueError("custom_guider has no original_conds; only comfy.samplers.CFGGuider based guiders are supported")
    g.original_conds = {k: transform(v) for k, v in oc.items()}
    return g


def make_noise(samples, seed: int):
    import comfy.sample  # lazy
    return comfy.sample.prepare_noise(samples, int(seed))


def make_callback(model, steps: int, on_step: Optional[Callable[[int, int], None]] = None, preview: bool = True):
    """Live latent preview like the stock samplers (when `preview`), plus an optional per-step hook. A node that shows its own
    video previews turns the latent preview off: the frontend shows the step still INSTEAD of the node's outputs while it exists."""
    inner = None
    if preview:
        try:
            import latent_preview  # lazy
            inner = latent_preview.prepare_callback(model, steps)
        except Exception:
            inner = None

    def cb(step, x0, x, total_steps):
        if inner is not None:
            inner(step, x0, x, total_steps)
        if on_step is not None:
            on_step(step, total_steps)
    return cb


def sample_latent(guider, latent: dict, sampler, sigmas: torch.Tensor, seed: int, preview: bool = True,
                  on_step: Optional[Callable[[int, int], None]] = None, noise: Optional[torch.Tensor] = None):
    """Sample one latent dict (`samples` + optional `noise_mask`) and return the refined samples.

    `noise`: an explicit noise tensor (same shape as the samples). Temporal sections of one clip pass their slice of a
    single clip-wide field so that overlapping frames start from the SAME noise and follow the same trajectory."""
    import comfy.model_management  # lazy
    samples = latent["samples"]
    if noise is None:
        noise = make_noise(samples, seed)
    callback = make_callback(guider.model_patcher, int(sigmas.shape[-1]) - 1, on_step, preview) if (preview or on_step is not None) else None
    out = guider.sample(noise, samples, sampler, sigmas, denoise_mask=latent.get("noise_mask", None),
                        callback=callback, disable_pbar=True, seed=int(seed))
    return out.to(comfy.model_management.intermediate_device())


def free_vram_between_tiles():
    import comfy.model_management  # lazy
    comfy.model_management.throw_exception_if_processing_interrupted()
    comfy.model_management.soft_empty_cache()


# ----------------------------------------------------------------------------- VRAM diagnostics
def free_vram_mb(device=None) -> Optional[float]:
    """Free VRAM as ComfyUI sees it (MB), or None when it cannot be measured (CPU / fake stack)."""
    try:
        import comfy.model_management as mm  # lazy
        dev = device if device is not None else mm.get_torch_device()
        if getattr(dev, "type", "cpu") == "cpu":
            return None
        return float(mm.get_free_memory(dev)) / MB
    except Exception:
        return None


def flush_vram() -> tuple[Optional[float], Optional[float]]:
    """Unload every model from the GPU (weights go back to their offload device). Used when a pass switches to
    another model family so the previous DiT (e.g. 20 GB of MiniMax H3) does not sit next to the new one.
    System RAM is not freed: ComfyUI keeps the loader outputs cached for the running prompt.
    Returns (free MB before, free MB after) when measurable."""
    import gc
    import comfy.model_management as mm  # lazy
    before = free_vram_mb()
    mm.unload_all_models()
    cleanup = getattr(mm, "cleanup_models", None)
    if callable(cleanup):
        try:
            cleanup()
        except Exception:
            pass
    gc.collect()
    try:
        mm.soft_empty_cache(True)
    except TypeError:
        mm.soft_empty_cache()
    after = free_vram_mb()
    if before is not None and after is not None:
        log.info("[BS Video Tiled Refine] VRAM flush: %.0f MB free -> %.0f MB free", before, after)
    return before, after


def is_compiled(model) -> bool:
    """True when the patcher carries a torch.compile wrapper (core TorchCompileModel) or a compiled diffusion model."""
    try:
        def has_compile_key(d, depth=0) -> bool:
            if not isinstance(d, dict) or depth > 3:
                return False
            for k, v in d.items():
                if "compile" in str(k).lower():
                    return True
                if has_compile_key(v, depth + 1):
                    return True
            return False
        if has_compile_key(getattr(model, "wrappers", {})):
            return True
        if has_compile_key(getattr(model, "model_options", {})):
            return True
        dm = getattr(getattr(model, "model", None), "diffusion_model", None)
        return "OptimizedModule" in type(dm).__name__
    except Exception:
        return False


def has_lora(model) -> bool:
    """True when the patcher carries weight patches (a LoRA / LyCORIS is applied)."""
    try:
        patches = getattr(model, "patches", None)
        if isinstance(patches, dict) and len(patches) > 0:
            return True
        get = getattr(model, "get_key_patches", None)
        return bool(get and len(get()) > 0)
    except Exception:
        return False


def weights_placement(model) -> Optional[str]:
    """Where the weights of a (classic) ModelPatcher currently live: 'x of y MB on the GPU, n lowvram patches'."""
    try:
        total = float(model.model_size()) / MB
        loaded = float(model.loaded_size()) / MB
        patches = int(model.lowvram_patch_counter()) if hasattr(model, "lowvram_patch_counter") else 0
        dynamic = bool(model.is_dynamic()) if hasattr(model, "is_dynamic") else False
        if total <= 0:
            return None
        how = "dynamic VRAM loading (weights paged on demand)" if dynamic else (
            f"{patches} layers streamed from RAM per forward" if loaded < total * 0.98 else "fully resident")
        return f"weights on the GPU: {loaded:,.0f} of {total:,.0f} MB, {how}"
    except Exception:
        return None


def vram_budget_note(model, latent_shape, label: str = "") -> Optional[str]:
    """Explain, before sampling, how ComfyUI will place the weights for a tile of `latent_shape` ([B,C,T,h,w]).

    ComfyUI reserves its activation estimate (`BaseModel.memory_required`, batch 2 for cond + uncond) and loads
    as many weights as fit in what is left; a big tile on a 14B model can leave 0 MB for weights, and then every
    layer streams from system RAM on every step (10-50x slower). Returns a human readable note or None."""
    try:
        import comfy.model_management as mm  # lazy
        base = getattr(model, "model", None)
        if base is None or not hasattr(base, "memory_required"):
            return None
        dev = getattr(model, "load_device", None)
        if dev is None or getattr(dev, "type", "cpu") == "cpu":
            return None
        shape = [int(x) for x in latent_shape]
        est_one = float(base.memory_required([shape[0]] + shape[1:])) / MB
        est_two = float(base.memory_required([shape[0] * 2] + shape[1:])) / MB
        weights = float(model.model_size()) / MB
        free = float(mm.get_free_memory(dev)) / MB
        reserved = float(mm.extra_reserved_memory()) / MB if hasattr(mm, "extra_reserved_memory") else 0.0
        min_inf = float(mm.minimum_inference_memory()) / MB if hasattr(mm, "minimum_inference_memory") else 0.0
        dynamic = bool(model.is_dynamic()) if hasattr(model, "is_dynamic") else False
        budget = free - max(min_inf, est_one + reserved)
        name = label or type(base).__name__
        tile = f"{shape[4] * 8}x{shape[3] * 8}px-ish latent {shape[2]}x{shape[3]}x{shape[4]}"
        head = (f"VRAM budget for {name} on a tile of latent {shape[2]}x{shape[3]}x{shape[4]}: {free:,.0f} MB free, ComfyUI reserves "
                f"~{est_one:,.0f} MB for activations ({est_two:,.0f} MB with cond+uncond), weights are {weights:,.0f} MB")
        del tile
        if dynamic:
            return head + " -> dynamic VRAM loading pages the weights on demand into the remaining space"
        if budget <= 0:
            return (head + f" -> 0 MB left for weights: EVERY layer streams from system RAM on every step (10-50x slower). "
                    f"Reduce the tile size / frames per chunk (activations scale with tokens = frames x tile area), use the fp8 checkpoint, "
                    f"or bypass TorchCompileModel so the model can use dynamic VRAM loading")
        if budget < weights:
            return (head + f" -> only ~{budget:,.0f} MB of the weights fit ({100.0 * budget / weights:.0f}%), the rest streams from RAM "
                    f"(slower). Smaller tiles / shorter chunks or the fp8 checkpoint let more weights stay resident")
        return head + f" -> the weights fit (~{budget - weights:,.0f} MB spare)"
    except Exception:
        return None
