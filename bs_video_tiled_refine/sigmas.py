# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Refine-schedule handling for flow / CONST video models with a high sigma shift.

The trap (spec D.4): for CONST models `noise_scaling(sigma) = sigma*noise + (1-sigma)*latent`, so a
schedule that starts at sigma 1.0 gives the source clip ZERO weight, and with shift ~12 a "denoise"
fraction maps very non-linearly to the starting sigma. This module therefore treats `start_sigma` as the
primary control: the incoming schedule (normally a full 1 -> 0 schedule from any scheduler node, so it is
already shift-aware) is truncated to the steps strictly below start_sigma and start_sigma is prepended
exactly. ComfyUI then applies `noise_scaling` ONCE internally when the sampler starts, so there is no
manual re-noise hand-off and no double-rescale checkerboard.
"""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("BS_Video_Tiled_Refine")


def percent_for_sigma(model_sampling, sigma: float) -> float:
    """Trajectory fraction p in [0, 1] at which the model's own schedule reaches `sigma`
    (percent_to_sigma(0) is full noise, percent_to_sigma(1) is 0). Binary search, monotonic decreasing."""
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if float(model_sampling.percent_to_sigma(mid)) > sigma:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


MODEL_CURVE = "model_curve"
DISTILLED = {"distilled_8": 8, "distilled_4": 4}
CORE_SCHEDULERS = ["simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "ddim_uniform", "linear_quadratic", "kl_optimal"]


def available_schedulers() -> list[str]:
    """Every scheduler this ComfyUI can build, asked at import time: `comfy.samplers.SCHEDULER_NAMES` also contains the ones
    custom packs register (RES4LYF's beta57 and friends), so they show up in the combos without a release here."""
    try:
        import comfy.samplers  # lazy: absent in the CPU test stack
        names = [str(n) for n in (getattr(comfy.samplers, "SCHEDULER_NAMES", None) or [])]
        if names:
            return names
    except Exception:
        pass
    return list(CORE_SCHEDULERS)


SCHEDULER_CHOICES = [MODEL_CURVE, "distilled_8", "distilled_4"] + available_schedulers()


def distilled_schedule(model_sampling, start_sigma: float, steps: int, n: int) -> torch.Tensor:
    """The tail of an n-step distillation grid (turbo / distilled LoRAs are trained on the "simple" n-step schedule:
    timesteps k/n). Few-step LoRAs sampled with many SMALL steps at low sigma tend to leave a grainy, screen-door
    texture; landing exactly on their grid avoids that. `steps` = how many grid points to use (the last ones);
    start_sigma only caps the grid (H3 shift 12, distilled_8: steps 1 = [0.632, 0], steps 2 = [0.8, 0.632, 0])."""
    grid = [float(model_sampling.percent_to_sigma(1.0 - k / n)) for k in range(n, 0, -1)]   # 1.0 ... smallest
    if start_sigma > 0:
        capped = [g for g in grid if g <= float(start_sigma) + 1e-6]
        grid = capped if capped else grid[-1:]
    k = max(1, min(int(steps), len(grid)))
    return torch.tensor(grid[-k:] + [0.0], dtype=torch.float32)


def build_refine_schedule(model_sampling, start_sigma: float, steps: int, scheduler: str = MODEL_CURVE) -> torch.Tensor:
    """`steps` sampling steps from start_sigma down to 0.

    scheduler "model_curve" (default): uniform in timestep along the MODEL's own sigma curve (shift aware),
    i.e. the "simple" scheduler restricted to the tail below start_sigma. With MiniMax H3 (shift 12) only
    ~8% of a full schedule lies below sigma 0.5, which is why a 12-step "simple" schedule truncated at 0.5
    leaves a single step; this builds the requested number instead.
    Any other name: that ComfyUI scheduler's shape (karras, beta, sgm_uniform...) restricted to the same tail:
    a dense schedule is computed, the sigmas below start_sigma are kept and resampled to `steps`.
    """
    steps = int(steps)
    if steps < 1:
        raise ValueError("refine_steps must be >= 1")
    if not (0.0 < start_sigma < 1.0):
        raise ValueError("refine_steps needs a start_sigma strictly between 0 and 1")
    if scheduler in DISTILLED:
        return distilled_schedule(model_sampling, start_sigma, steps, DISTILLED[scheduler])
    if scheduler and scheduler != MODEL_CURVE:
        import comfy.samplers  # lazy
        dense = comfy.samplers.calculate_sigmas(model_sampling, scheduler, 400).detach().float().flatten().cpu()
        tail = dense[dense < float(start_sigma) - 1e-6]
        tail = tail[tail > 0]
        if tail.numel() >= steps - 1 and steps > 1:
            idx = [int(round(k * (tail.numel() - 1) / (steps - 1))) for k in range(steps - 1)]
            # idx spans the tail from its start (just below start_sigma) to its end (just above 0), evenly
            picks = [float(tail[i]) for i in idx][1:] if steps > 2 else []
            inner = [float(tail[idx[0]])] + picks if steps > 1 else []
            inner = sorted(set(inner), reverse=True)[:steps - 1]
            out = [float(start_sigma)] + inner + [0.0]
            return torch.tensor(out, dtype=torch.float32)
        log.warning("[BS Video Tiled Refine] scheduler %s has too few sigmas below %.3f; using the model curve", scheduler, start_sigma)
    p0 = percent_for_sigma(model_sampling, float(start_sigma))
    out = [float(start_sigma)]
    for i in range(1, steps):
        p = p0 + (1.0 - p0) * (i / steps)
        out.append(min(out[-1], max(0.0, float(model_sampling.percent_to_sigma(p)))))
    out.append(0.0)
    return torch.tensor(out, dtype=torch.float32)


def resolve_refine_sigmas(sigmas, start_sigma: float, is_const: bool = True, min_steps: int = 1,
                          model_sampling=None, refine_steps: int = 0, scheduler: str = MODEL_CURVE,
                          from_denoise: bool = False) -> torch.Tensor:
    """`from_denoise`: the start sigma was derived from a KSampler-style denoise on the model's own curve (a high
    shift makes it look large: shift 11 turns denoise 0.2 into sigma 0.73); no hires-fix warning in that case."""
    if refine_steps and refine_steps > 0:
        if model_sampling is None:
            raise ValueError("refine_steps needs the model (model_sampling) to build the schedule")
        out = build_refine_schedule(model_sampling, start_sigma, refine_steps, scheduler)
        if out[0].item() > 0.6 and not from_denoise:
            log.warning("[BS Video Tiled Refine] start sigma %.3f is high: expect per-tile hallucination / seams. "
                        "0.45-0.55 is the recommended range for a hires-fix pass.", out[0].item())
        return out
    if sigmas is None:
        raise ValueError("connect a SIGMAS schedule or set refine_steps > 0")
    s = torch.as_tensor(sigmas).detach().float().flatten().cpu()
    if s.numel() < 2:
        raise ValueError("sigmas must contain at least two values (one sampling step)")
    if start_sigma > 0.0:
        if start_sigma >= 1.0:
            raise ValueError("start_sigma must be below 1.0 for a refine pass")
        keep = s[s < start_sigma - 1e-6]
        if keep.numel() < min_steps:
            raise ValueError(
                f"the schedule has no steps below start_sigma={start_sigma:.3f} (schedule spans "
                f"{s[0].item():.4f} -> {s[-1].item():.4f}). Feed a full 1.0 -> 0.0 schedule with more steps, or "
                f"raise start_sigma.")
        out = torch.cat([torch.tensor([float(start_sigma)]), keep])
    else:
        out = s
    if is_const and out[0].item() >= 1.0 - 1e-6:
        raise ValueError(
            "the refine schedule starts at sigma 1.0: on a CONST flow model (MiniMax H3) that discards the source "
            "clip entirely. Set start_sigma (0.45-0.55 recommended) or feed a schedule whose first sigma is < 1.")
    if out[0].item() > 0.6 and not from_denoise:
        log.warning("[BS Video Tiled Refine] start sigma %.3f is high: expect per-tile hallucination / seams. "
                    "0.45-0.55 is the recommended range for a hires-fix pass.", out[0].item())
    return out


def describe_schedule(sigmas: torch.Tensor) -> str:
    s = torch.as_tensor(sigmas).flatten()
    return f"{s.numel() - 1} steps, sigma {s[0].item():.4f} -> {s[-1].item():.4f}"


def start_sigma_from_denoise(model_sampling, denoise: float) -> float:
    """Shift-aware convenience: the sigma at which a KSampler-style `denoise` fraction would start."""
    denoise = float(max(0.0, min(1.0, denoise)))
    if denoise >= 1.0:
        return 1.0
    if denoise <= 0.0:
        return 0.0
    return float(model_sampling.percent_to_sigma(1.0 - denoise))


def denoise_fraction_from_start_sigma(model_sampling, start_sigma: float) -> float:
    """Inverse helper for logging: which fraction of the model's own schedule a start sigma corresponds to."""
    try:
        sig = model_sampling.sigmas  # ascending sigma table of the model schedule
        idx = int(torch.searchsorted(sig.float().cpu(), torch.tensor(float(start_sigma))).item())
        return max(0.0, min(1.0, idx / max(1, sig.numel())))
    except Exception:
        return float("nan")
