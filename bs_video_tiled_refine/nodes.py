# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""ComfyUI node classes (classic V1 schema: INPUT_TYPES / RETURN_TYPES / FUNCTION)."""
from __future__ import annotations

import logging
import os

import torch

from .adapters import COND_MODES, detect
from .colorfix import COLOR_FIX_MODES
from .detect import describe_info
from .families import FAMILY_CHOICES, family_from_string
from .frame_grid import latent_t_for_frames
from .latent_upscale import LATENT_METHODS, upscale_conditioning_for_latents, upscale_video_latent
from .phase import TARGET_CHOICES, TILE_SHAPES, PhaseParams, phase_passes, resolve_target, run_phase
from .sections import CONTINUITY_MODES, TEMPORAL_MODES, VRAM_BUDGET_CHOICES, WINDOW_MODES, SectionParams, run_sectioned
from .bridge import BRIDGE_SCHEDULERS, CONTEXT_CHOICES, GUIDE_MODES, REF_MODES, BridgeParams, context_preset_key, run_bridge
from .extend import (EXTEND_CONTEXT_CHOICES, REF_ORDERS, REF_SETS_TYPE, XREF_MODES, ExtendParams, make_conditioning_set, make_reference_set,
                     run_extend)
from .preview import PREVIEW_MODES, make_preview_sink
from .stream import CODEC_CHOICES, StreamParams, run_stream, video_source_path
from .seedvr2 import COLOR_MODES as SEEDVR2_COLOR_MODES, SeedVR2Params, run_seedvr2
from .seedvr2_stream import SeedVR2StreamParams, run_seedvr2_stream
from .extend_ltx import LTX_CONTEXT_CHOICES, LTX_CONTEXT_PRESETS, ExtendLTXParams, run_extend_ltx
from .nested import av_noise_mask, is_nested, streams
from .planning import DEFAULT_SECONDS_PER_UNIT, fmt_seconds
from .sampling import build_guider, make_callback
from .seam_fix import SEAM_FIX_MODES
from .sigmas import SCHEDULER_CHOICES, describe_schedule, resolve_refine_sigmas
from .stages import PRECISIONS, debug_dir, list_stages, load_stage, save_stage, stage_dir, stage_signature
from .split_merge import (merge_frames, merge_temporal_latent, merge_video_latent, split_frames, split_temporal_latent,
                          split_video_latent)
from .tier1_refine import LATENT_OUTPUT_MODES, MODE_TYPES, UPSCALE_METHODS, RefineParams, VideoTiledRefiner
from .tier2_sampler import latent_tile_units, patch_model_with_tiling
from .weights import FUSE_METHODS

log = logging.getLogger("BS_Video_Tiled_Refine")

CATEGORY = "Bone-Studio/video/tiled_refine"          # root of the pack's submenus
CAT_REFINE = CATEGORY + "/refine"
CAT_SEEDVR2 = CATEGORY + "/seedvr2"
CAT_GENERATE = CATEGORY + "/generate"
CAT_ADVANCED = CATEGORY + "/advanced"
MAX_RES = 16384
PLAN_T = "BS_VIDEO_TILE_PLAN"
TPLAN_T = "BS_VIDEO_TEMPORAL_PLAN"
INFO_T = "BS_VIDEO_MODEL_INFO"

_FAMILY_TIP = ("auto detects MiniMax H3 / LTX-Video from the loaded model, VAE and latent. "
               "Override only if detection is wrong (check with the Video Model Detect node).")
_START_SIGMA_TIP = ("Noise level the refine pass starts from, 0.45-0.55 recommended (0.3 = light polish, 0.7 = per-tile "
                    "hallucination). On CONST / flow models the start latent is start_sigma*noise + (1-start_sigma)*source. "
                    "Never 1.0 on MiniMax H3: the source clip would get zero weight. With refine_steps 0 the incoming "
                    "sigmas are cut at this value (0 = use them exactly as given, first sigma must then be < 1).")
def _progress_sender(unique_id):
    """callable(text) that shows `text` on the node while it runs (ComfyUI progress_text channel), or None."""
    if not unique_id:
        return None
    try:
        from server import PromptServer  # lazy
        srv = PromptServer.instance
    except Exception:
        return None

    def send(text: str) -> None:
        try:
            srv.send_progress_text(text, unique_id)
        except Exception:
            pass
    return send


_LATENT_METHOD_TIP = ("How the latent is brought to the new size. vae_roundtrip (default): one decode, pixel resize, one encode of the whole "
                      "clip - exact, needs the VAE input. bislerp: latent-space, norm preserving (fast). nearest-exact: exact token copies, "
                      "blocky. bicubic / bilinear / area: componentwise mixing that pushes MiniMax H3 tokens off-manifold and gives a "
                      "frosted-glass result after refining; avoid on H3. To enlarge the pixels instead, resize the decoded frames with "
                      "Lanczos before the refine and leave upscale_by at 1.0.")
_REFINE_STEPS_TIP = ("Number of sampling steps from start_sigma down to 0, built on the model's own (sigma-shift aware) "
                     "schedule; the sigmas input is then ignored. 0 = use the connected sigmas cut at start_sigma instead. "
                     "Recommended: 6-8. Note that with H3 (shift 12) only ~8% of a normal schedule lies below sigma 0.5, "
                     "so a 12-step scheduler cut at 0.5 leaves a single step; refine_steps avoids that.")


class BSVideoTiledRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Video diffusion model (MiniMax H3 or LTX-Video)."}),
                "vae": ("VAE", {"tooltip": "Video VAE matching the model (H3 video VAE or LTX VAE)."}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "sampler": ("SAMPLER", {"tooltip": "Sampler object (KSamplerSelect etc.)."}),
                "upscale_by": ("FLOAT", {"default": 1.9, "min": 1.0, "max": 4.0, "step": 0.05,
                                         "tooltip": "Pixel upscale factor before refining. 1344x768 -> 2560x1472 uses 1.9 (the canvas is snapped to the model alignment). Ignored when width and height are set."}),
                "tile_width": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32, "tooltip": "Tile width in pixels (snapped to the model alignment). Each tile is a full clip sampled by the video model."}),
                "tile_height": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32, "tooltip": "Tile height in pixels."}),
                "tile_overlap": ("INT", {"default": 96, "min": 0, "max": 512, "step": 16, "tooltip": "Overlap between neighbouring tiles in pixels (snapped to the alignment). Raise it first if seams show."}),
                "mask_blur": ("INT", {"default": 0, "min": 0, "max": 512, "tooltip": "Feather ramp (pixels) of the blend at tile seams. 0 = the whole overlap (recommended: the softest possible crossfade); otherwise capped at tile_overlap."}),
                "tile_padding": ("INT", {"default": 32, "min": 0, "max": 256, "tooltip": "Extra context around each tile that is sampled but discarded on paste (pixels, snapped to the alignment)."}),
                "start_sigma": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.999, "step": 0.005, "tooltip": _START_SIGMA_TIP}),
                "refine_steps": ("INT", {"default": 6, "min": 0, "max": 200, "tooltip": _REFINE_STEPS_TIP}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "CFG scale for the refine pass (ignored when a custom_guider is connected)."}),
                "seam_fix_mode": (SEAM_FIX_MODES, {"default": "none", "tooltip": "Extra pass over the seams after the main tiles (USDU semantics). half_tile roughly doubles the sampling time; none relies on overlap + feather only."}),
                "seam_fix_start_sigma": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 0.999, "step": 0.005, "tooltip": "Start sigma for the seam-fix regions (0 = same as start_sigma). Lower than the main pass keeps the seam fix subtle."}),
                "mode_type": (MODE_TYPES, {"default": "linear", "tooltip": "Tile order. chess samples every other tile first so the rest see refined neighbours in their context padding."}),
                "model_family": (FAMILY_CHOICES, {"default": "auto", "tooltip": _FAMILY_TIP}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Per-tile seeds are seed + chunk*10000 + tile index (seam-fix regions add 5000)."}),
            },
            "optional": {
                "width": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "Exact output width in pixels (0 = use upscale_by); snapped to the alignment."}),
                "height": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "Exact output height in pixels (0 = use upscale_by)."}),
                "sigmas": ("SIGMAS", {"tooltip": "Only used when refine_steps is 0: the schedule is cut at start_sigma (feed a FULL denoise-1.0 schedule with MANY steps, e.g. 60-80 on H3, or a partial one with start_sigma 0)."}),
                "image": ("IMAGE", {"tooltip": "Source clip as frames (either image or latent is required). On H3 the audio track is then silent-locked; feed the AV latent to keep the audio."}),
                "latent": ("LATENT", {"tooltip": "Source clip as a latent (H3 joint audio-video latents are supported: only the video is tiled, the audio is locked and re-joined)."}),
                "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Optional ESRGAN-class model for the pixel upscale (otherwise Lanczos)."}),
                "custom_guider": ("GUIDER", {"tooltip": "Optional guider (CFGGuider / DualCFGGuider ...) replacing model + positive + negative + cfg. Its conditioning is still cropped per tile."}),
                "temporal_frames": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "0 = every tile spans the whole clip. Otherwise the clip is split into chunks of this many frames (snapped down to the model grid: H3 17k+5, LTX 8n+1)."}),
                "temporal_overlap": ("INT", {"default": 22, "min": 0, "max": 1024, "tooltip": "Frames shared by consecutive chunks (crossfaded). Snapped to a valid clip length (H3: 5, 22, 39; LTX: 1, 9, 17) so chunks start on latent block boundaries."}),
                "cond_mode": (COND_MODES, {"default": "rescale", "tooltip": "How clip-level conditioning becomes tile conditioning. rescale: resize + crop the aligned latents (H3 keyframes). rebuild: decode / upscale / crop / re-encode H3 keyframes (slower, sharper). drop: refine with text conditioning only."}),
                "audio_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "H3 / LTX-2 audio stream: 0 locks the pass-1 audio exactly (recommended), 1 lets every tile remix it (the last tile's audio is kept). Avoid values in between."}),
                "tiled_vae": ("BOOLEAN", {"default": True, "tooltip": "Use tiled VAE encode / decode (VRAM safety)."}),
                "decode_tiles": ("BOOLEAN", {"default": True, "tooltip": "Decode every refined tile to pixels (needed for the IMAGE output, seam-fix and chess context). Off = latent-only result, image output is the plain upscale."}),
                "latent_output": (LATENT_OUTPUT_MODES, {"default": "auto", "tooltip": "auto: composite the refined tiles in latent space (free) whenever the chunks line up, else re-encode the final frames. encode: always re-encode. none: placeholder latent."}),
                "upscale_method": (UPSCALE_METHODS, {"default": "lanczos"}),
                "denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "0 = use start_sigma. > 0 = KSampler-style denoise fraction instead, converted on this model's own curve (e.g. on a shift-5 flow model 0.2 = sigma 0.56; on shift 11: 0.73). A light clean-up: 0.1-0.25 with 3-4 refine_steps."}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "model_curve", "tooltip": "Shape of the refine schedule: model_curve = uniform in timestep along the model's own sigma curve, or any ComfyUI scheduler restricted to the tail below the start sigma."}),
                "color_fix": (COLOR_FIX_MODES, {"default": "wavelet", "tooltip": _COLOR_FIX_TIP}),
                "color_fix_radius": ("INT", {"default": 32, "min": 4, "max": 256, "tooltip": "Low-pass radius (px) of the wavelet colour fix: what counts as 'colour / exposure' vs 'detail'. 32 at 2K; raise it if tiles still differ in tone, lower it to let the model change more."}),
                "debug_tiles": ("BOOLEAN", {"default": False, "tooltip": "Write PNGs of the middle frame of every tile of the first chunk (crop in / raw out / fixed out / diff) to <output>/bs_refine_debug/tiled_refine/."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "STRING")
    RETURN_NAMES = ("image", "latent", "report")
    FUNCTION = "refine"
    CATEGORY = CAT_REFINE
    DESCRIPTION = ("Generative hires-fix for video models on a 24 GB GPU: decodes / upscales the clip, re-samples overlapping "
                   "spatial tiles (each a full clip, so the video model keeps temporal coherence) at low denoise and blends them "
                   "back with feathered masks. MiniMax H3 (audio locked) and LTX-Video 2.x.")

    def refine(self, model, vae, positive, negative, sampler, upscale_by, tile_width, tile_height, tile_overlap, mask_blur,
               tile_padding, start_sigma, refine_steps, cfg, seam_fix_mode, seam_fix_start_sigma, mode_type, model_family, seed,
               width=0, height=0, sigmas=None, image=None, latent=None, upscale_model=None, custom_guider=None, temporal_frames=0,
               temporal_overlap=22, cond_mode="rescale", audio_denoise=0.0, tiled_vae=True, decode_tiles=True, latent_output="auto",
               upscale_method="lanczos", denoise=0.0, scheduler="model_curve", color_fix="wavelet", color_fix_radius=32, debug_tiles=False,
               unique_id=None):
        params = RefineParams(upscale_by=upscale_by, width=width, height=height, tile_width=tile_width, tile_height=tile_height, tile_overlap=tile_overlap,
                              mask_blur=mask_blur, tile_padding=tile_padding, start_sigma=start_sigma, refine_steps=refine_steps, cfg=cfg,
                              seam_fix_mode=seam_fix_mode, seam_fix_start_sigma=seam_fix_start_sigma, mode_type=mode_type, seed=seed,
                              temporal_frames=temporal_frames, temporal_overlap=temporal_overlap, cond_mode=cond_mode,
                              audio_denoise=audio_denoise, tiled_vae=tiled_vae, decode_tiles=decode_tiles, latent_output=latent_output,
                              upscale_method=upscale_method, progress_text=_progress_sender(unique_id), denoise=denoise, scheduler=scheduler,
                              color_fix=color_fix, color_fix_radius=color_fix_radius, debug_dir=debug_dir("tiled_refine") if debug_tiles else "")
        refiner = VideoTiledRefiner(model, vae, positive, negative, sampler, sigmas, params, image=image, latent=latent,
                                    upscale_model=upscale_model, custom_guider=custom_guider, model_family=model_family)
        frames, out_latent, report = refiner.run()
        return (frames, out_latent, report)


class BSTiledVideoModelPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_width": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 16, "tooltip": "Window width in PIXELS (converted to latent cells with the model's compression, rounded to the DiT patch)."}),
                "tile_height": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 16}),
                "tile_overlap": ("INT", {"default": 128, "min": 0, "max": 2048, "step": 16, "tooltip": "Window overlap in pixels. MultiDiffusion averages the window predictions over the overlap every step."}),
                "temporal_tile": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "0 = every window spans the whole clip. Otherwise temporal windows of this many FRAMES (LTX-Video; H3 latents are block structured and stay whole in time)."}),
                "temporal_overlap": ("INT", {"default": 16, "min": 0, "max": 1024, "tooltip": "Temporal window overlap in frames."}),
                "fuse_method": (FUSE_METHODS, {"default": "pyramid", "tooltip": "Weights used to average overlapping windows: pyramid (FreeNoise, core context windows default), gaussian (Mixture of Diffusers), overlap-linear, flat."}),
                "model_family": (FAMILY_CHOICES, {"default": "auto", "tooltip": _FAMILY_TIP}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Optional, only used to read the exact spatial compression."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = CAT_ADVANCED
    DESCRIPTION = ("Installs the MultiDiffusion tiled context handler on the model: every sampling step runs on overlapping "
                   "spatial (and optional temporal) windows of the latent and fuses the predictions. Use with any sampler "
                   "(SamplerCustomAdvanced etc.) on a latent that does not fit in VRAM in one pass.")

    def patch(self, model, tile_width, tile_height, tile_overlap, temporal_tile, temporal_overlap, fuse_method, model_family, vae=None):
        info = detect(model, vae, None, model_family)
        tw, th = latent_tile_units(tile_width, info), latent_tile_units(tile_height, info)
        ov = max(0, int(round(tile_overlap / max(1, info.spatial))))
        tt = latent_t_for_frames(temporal_tile, info.family, info.temporal) if temporal_tile > 0 else 0
        to = latent_t_for_frames(temporal_overlap, info.family, info.temporal) - 1 if temporal_overlap > 0 else 0
        m, handler = patch_model_with_tiling(model, info, tw, th, ov, tt, max(0, to), fuse_method)
        log.info("[BS Tiled Video Sampler] %s | window %dx%d cells, overlap %d, temporal %s/%s, fuse=%s", info.describe(), tw, th, ov, tt, to, fuse_method)
        return (m,)


class BSTiledVideoSampler:
    @classmethod
    def INPUT_TYPES(cls):
        base = BSTiledVideoModelPatch.INPUT_TYPES()["required"]
        req = {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "sampler": ("SAMPLER",),
            "latent": ("LATENT", {"tooltip": "Clean pass-1 latent (H3 AV latents supported). It is upscaled in latent space inside this node by upscale_by / width+height; set upscale_by to 1.0 if it is already at the target size (e.g. resized beforehand)."}),
            "noise": ("NOISE", {"tooltip": "Noise generator (RandomNoise). One global noise field is shared by all windows."}),
            "upscale_by": ("FLOAT", {"default": 1.9, "min": 0.25, "max": 8.0, "step": 0.05, "tooltip": "Upscale factor on the pixel size, snapped to the model alignment (1344x768 x1.9 -> 2560x1472). 1.0 = no upscale. Ignored when width and height are set."}),
            "latent_upscale_method": (LATENT_METHODS, {"default": "vae_roundtrip", "tooltip": _LATENT_METHOD_TIP}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "start_sigma": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.999, "step": 0.005, "tooltip": _START_SIGMA_TIP}),
            "refine_steps": ("INT", {"default": 6, "min": 0, "max": 200, "tooltip": _REFINE_STEPS_TIP}),
        }
        for k in ("tile_width", "tile_height", "tile_overlap", "temporal_tile", "temporal_overlap", "fuse_method", "model_family"):
            req[k] = base[k]
        req["tile_width"] = ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16, "tooltip": "Window width in PIXELS (converted to latent cells). MultiDiffusion runs every window at every step, so fewer, larger windows are faster: 1024 with overlap 64 gives 6 windows at 2560x1472 on H3."})
        req["tile_height"] = ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16})
        req["tile_overlap"] = ("INT", {"default": 64, "min": 0, "max": 2048, "step": 16, "tooltip": "Window overlap in pixels. Small overlaps are enough here: the windows are fused at every step, not once at the end."})
        return {"required": req,
                "optional": {"width": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "Exact output width in pixels (0 = use upscale_by); snapped to the alignment."}),
                             "height": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "Exact output height in pixels (0 = use upscale_by)."}),
                             "sigmas": ("SIGMAS", {"tooltip": "Only used when refine_steps is 0: cut at start_sigma."}),
                             "vae": ("VAE", {"tooltip": "Needed for the vae_roundtrip upscale method (and to read the exact geometry)."}),
                             "audio_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "H3 / LTX-2 audio stream: 0 locks the input audio, 1 remixes it."})},
                "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search
    DESCRIPTION = "Tiled Video Sampler (MultiDiffusion): samples a latent through overlapping windows fused at every step. Seamless, VRAM bounded by the window."

    def sample(self, model, positive, negative, sampler, latent, noise, upscale_by, latent_upscale_method, cfg, start_sigma, refine_steps,
               tile_width, tile_height, tile_overlap, temporal_tile, temporal_overlap, fuse_method, model_family,
               width=0, height=0, sigmas=None, vae=None, audio_denoise=0.0, unique_id=None):
        import time
        import comfy.model_management  # lazy
        info = detect(model, vae, latent, model_family)
        send = _progress_sender(unique_id)
        t0 = time.time()
        if abs(float(upscale_by) - 1.0) > 1e-6 or (width > 0 and height > 0):
            source = latent
            latent, desc = upscale_video_latent(latent, info, upscale_by, latent_upscale_method, width, height, vae=vae)
            positive = upscale_conditioning_for_latents(positive, info, source, latent, latent_upscale_method, True)
            negative = upscale_conditioning_for_latents(negative, info, source, latent, latent_upscale_method, True)
            log.info("[BS Tiled Video Sampler] latent upscale: %s", desc)
        m = BSTiledVideoModelPatch().patch(model, tile_width, tile_height, tile_overlap, temporal_tile, temporal_overlap, fuse_method, model_family, vae)[0]
        sig = resolve_refine_sigmas(sigmas, start_sigma, info.is_const, model_sampling=m.get_model_object("model_sampling"), refine_steps=refine_steps)
        log.info("[BS Tiled Video Sampler] schedule (%s): %s", f"{refine_steps} steps on the model schedule" if refine_steps > 0 else "incoming sigmas cut", describe_schedule(sig))
        guider = build_guider(m, positive, negative, cfg)
        samples = latent["samples"]
        mask = latent.get("noise_mask", None)
        if is_nested(samples):
            parts = streams(samples)
            vm = streams(mask)[0] if mask is not None else None
            mask = av_noise_mask(parts[0], parts[1], vm, audio_denoise)
        noise_t = noise.generate_noise(latent)

        def on_step(step, total):
            if send is None:
                return
            el = time.time() - t0
            per = el / (step + 1)
            send(f"MultiDiffusion step {step + 1}/{total} · elapsed {fmt_seconds(el)}, ETA {fmt_seconds(per * (total - step - 1))}")
        callback = make_callback(guider.model_patcher, int(sig.shape[-1]) - 1, on_step)
        out = guider.sample(noise_t, samples, sampler, sig, denoise_mask=mask, callback=callback, disable_pbar=False, seed=noise.seed)
        if send is not None:
            send(f"done in {fmt_seconds(time.time() - t0)}")
        result = dict(latent)
        result.pop("noise_mask", None)
        result["samples"] = out.to(comfy.model_management.intermediate_device())
        return (result,)


PASSES_T = "BS_REFINE_PASSES"
_COLOR_FIX_TIP = ("Per-tile colour / exposure fix against the source crop. wavelet (recommended): the low frequencies (exposure, colour, "
                  "large shading) of every tile come from the source, only the re-synthesised detail from the model, so tiles never differ "
                  "in brightness and the result cannot be 'burned'. mean_std: match per-channel mean / std. none: raw tiles.")


class BSVideoRefineStageSave:
    """Stage 1 ends here: frames (+ audio, fps, report) go to disk so stage 2 can run as a SEPARATE prompt with the first model gone."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The frames to hand over (e.g. the image output of Video Refine Phase)."}),
            "stage_name": ("STRING", {"default": "stage1_h3_2k", "tooltip": "File name under <output>/bs_refine_stages/ (overwritten). Use the same name in Video Refine Stage Load."}),
            "precision": (PRECISIONS, {"default": "fp16", "tooltip": "fp16 halves the file (2560x1440 x 120 frames = 2.6 GB) with ~11-bit precision; fp32 is exact."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "Frame rate to carry to stage 2 (wire the fps of GetVideoComponents)."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "Original soundtrack (GetVideoComponents) or decoded H3 / LTX audio; stored with the frames."}),
            "audio_latent": ("LATENT", {"tooltip": "An H3 / LTX-2 audio latent to store with the frames, if you prefer to decode it in stage 2."}),
            "report": ("STRING", {"forceInput": True, "tooltip": "The report of the stage (kept in the file metadata)."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CAT_REFINE
    DESCRIPTION = ("Saves the frames, audio, fps and report of a refine stage to one .safetensors file in the ComfyUI output folder "
                   "(bs_refine_stages/). Run the next stage as another prompt from Video Refine Stage Load: ComfyUI then drops the "
                   "models of this prompt from RAM and VRAM before the second model loads.")

    def save(self, image, stage_name, precision, fps, audio=None, audio_latent=None, report=""):
        path, summary = save_stage(stage_name, image, audio, audio_latent, fps, report or "", precision)
        return {"ui": {"text": [summary]}, "result": (path,)}


class BSVideoRefineStageLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "stage_name": ("STRING", {"default": "stage1_h3_2k", "tooltip": "Name given to Video Refine Stage Save. Files live in <output>/bs_refine_stages/."}),
        }}

    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "STRING")
    RETURN_NAMES = ("image", "audio", "audio_latent", "fps", "info")
    FUNCTION = "load"
    CATEGORY = CAT_REFINE
    DESCRIPTION = ("Loads a stage saved by Video Refine Stage Save: frames for the next refine pass (image input of Video Refine "
                   "Phase / Video Tiled Refine), the original audio and fps for CreateVideo, the audio latent if one was stored. "
                   "audio / audio_latent are None when the stage has none. Re-executes automatically when the file changes.")

    @classmethod
    def IS_CHANGED(cls, stage_name):
        return stage_signature(stage_name)

    def load(self, stage_name):
        frames, audio, audio_latent, fps, info = load_stage(stage_name)
        others = list_stages()
        info += "\nstages in " + stage_dir() + ": " + (", ".join(others) if others else "(none)")
        return {"ui": {"text": [info.splitlines()[0]]}, "result": (frames, audio, audio_latent, fps, info)}


class BSVideoRefinePhase:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The ONE model of this phase (MiniMax H3 or LTX-Video, with its LoRA), already patched."}),
            "vae": ("VAE",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "sampler": ("SAMPLER",),
            "image": ("IMAGE", {"tooltip": "Frames in (LoadVideo -> GetVideoComponents, or Video Refine Stage Load of the previous phase)."}),
            "target": (TARGET_CHOICES, {"default": "2K (2560 long edge)", "tooltip": "Final size of this phase. Presets are by long edge with the aspect kept; 'same size' = refine / clean-up only; 'native canvas' = H3's 768p canvas for the aspect; custom = target_width / target_height below."}),
            "target_width": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "custom target only. 0 = derive from target_height and the aspect."}),
            "target_height": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "custom target only. 0 = derive from target_width and the aspect."}),
            "max_jump": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.05, "tooltip": "Largest upscale factor per pass; the phase chains as many passes as needed (864x480 -> 2560x1440 = x2.96 = 3 passes at x1.5)."}),
            "start_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.005, "tooltip": "Refine strength as a sigma on the model curve, same on every pass. 0 = auto: 0.55 on the first jump down to 0.35 on the last (0.45 for a same-size pass). Ignored when denoise > 0."}),
            "denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "KSampler-style strength instead of start_sigma (converted on THIS model's curve). A light clean-up: 0.1-0.25. 0 = use start_sigma."}),
            "steps": ("INT", {"default": 6, "min": 1, "max": 100, "tooltip": "Refine steps per pass (H3 turbo 6-8)."}),
            "tile_size": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 32, "tooltip": "Tile size in px. 0 = family default (H3 768, LTX 1024). Smaller = less VRAM, more tiles."}),
            "tile_overlap": ("INT", {"default": 0, "min": 0, "max": 512, "step": 16, "tooltip": "0 = family default (96 / 128). The feather always spans the whole overlap."}),
            "temporal_frames": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Frames per temporal chunk. 0 = family default (H3 124, LTX 121); snapped to the model grid."}),
            "temporal_overlap": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "Frames shared by consecutive chunks (crossfade). 0 = family default (H3 22, LTX 24 -> 25)."}),
            "color_fix": (COLOR_FIX_MODES, {"default": "wavelet", "tooltip": _COLOR_FIX_TIP}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "scheduler": (SCHEDULER_CHOICES, {"default": "model_curve"}),
            "native_first_pass": ("BOOLEAN", {"default": True, "tooltip": "H3 only: a source below the 768p canvas first gets a whole-frame regeneration at the native canvas (sigma 0.65, 8 steps) before the jumps."}),
            "flush_models_first": ("BOOLEAN", {"default": True, "tooltip": "Unload every model from VRAM before the phase starts, so the previous phase's model never shares the card with this one."}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "On: print the passes, tiles, chunks and ETA in the report and return the input frames unchanged (nothing is sampled)."}),
            "model_family": (FAMILY_CHOICES, {"default": "auto", "tooltip": _FAMILY_TIP}),
        }, "optional": {
            "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Optional ESRGAN-class model for the pixel upscale between passes (otherwise Lanczos)."}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "color_fix_radius": ("INT", {"default": 32, "min": 4, "max": 256}),
            "seconds_per_unit": ("FLOAT", {"default": DEFAULT_SECONDS_PER_UNIT, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "Speed estimate for the ETA (use the 'measured' value of a previous run)."}),
            "debug_tiles": ("BOOLEAN", {"default": False, "tooltip": "Write PNGs of the middle frame of every tile of the first chunk to <output>/bs_refine_debug/<phase>_passN/: 1_crop_in (what the model got), 2_raw_out (model + VAE, before the colour fix), 3_fixed_out (what was pasted), 4_diff_x4. Open them to see WHERE an artifact appears."}),
            "debug_name": ("STRING", {"default": "phase", "tooltip": "Folder name prefix for debug_tiles."}),
            "upscale_method": (UPSCALE_METHODS, {"default": "lanczos", "tooltip": "Pixel resampler for the jump between passes (no latent is ever interpolated in a phase: frames are resized in pixel space, then every tile is VAE-encoded). lanczos is sharpest but rings on already-sharp input; bicubic / bislerp are softer and ring-free: try them if a pass comes out grainy."}),
            "tile_shape": (TILE_SHAPES, {"default": "square", "tooltip": "square: tile_size x tile_size. native canvas: on H3 every tile is a full 768p canvas of the target aspect (1344x768 for 16:9), i.e. exactly what the model was trained on, with large overlaps; 2048x1152 = 2x2 tiles, 2560x1408 = 2x2, 3840x2176 = 3x4. tile_size is ignored."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "STRING", PASSES_T, "INT", "INT")
    RETURN_NAMES = ("image", "report", "passes", "width", "height")
    FUNCTION = "run"
    CATEGORY = CAT_REFINE
    DESCRIPTION = ("One refine PHASE on one model: frames in, frames out, to an explicit target size (presets by long edge, native canvas, "
                   "same size, or custom). Chains as many tiled pixel passes as the max_jump needs, with temporal chunks and the per-tile "
                   "colour fix. Chain phases through Video Refine Stage Save / Load and run them as separate prompts: one model at a time, "
                   "every intermediate result on disk.")

    def run(self, model, vae, positive, negative, sampler, image, target, target_width, target_height, max_jump, start_sigma, denoise, steps,
            tile_size, tile_overlap, temporal_frames, temporal_overlap, color_fix, seed, cfg, scheduler, native_first_pass, flush_models_first,
            dry_run, model_family, upscale_model=None, tiled_vae=True, color_fix_radius=32, seconds_per_unit=DEFAULT_SECONDS_PER_UNIT,
            debug_tiles=False, debug_name="phase", upscale_method="lanczos", tile_shape="square", unique_id=None):
        info = detect(model, vae, None, model_family)
        src_w, src_h = int(image.shape[2]), int(image.shape[1])
        tw, th = resolve_target(target, src_w, src_h, target_width, target_height, info)
        passes = phase_passes(src_w, src_h, tw, th, info, max_jump, start_sigma, denoise, steps, tile_size, tile_overlap, temporal_frames,
                              temporal_overlap, color_fix, color_fix_radius, native_first_pass, tile_shape=tile_shape, upscale_method=upscale_method)
        params = PhaseParams(seed=seed, cfg=cfg, scheduler=scheduler, model_family=model_family, tiled_vae=tiled_vae, flush_first=flush_models_first,
                             dry_run=dry_run, seconds_per_unit=seconds_per_unit, progress_text=_progress_sender(unique_id),
                             debug_tiles=debug_tiles, debug_name=debug_name)
        res = run_phase(model, vae, positive, negative, sampler, image, passes, info, params, upscale_model=upscale_model)
        return (res.frames, res.report, res.passes, res.width, res.height)


class BSVideoSectionedRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "sampler": ("SAMPLER",),
            "image": ("IMAGE", {"tooltip": "Frames at the FINAL size (resize them first, e.g. Upscale Image to 2560x1440 / 1920x1088: multiples of 32)."}),
            "section_frames": ("INT", {"default": 124, "min": 5, "max": 4096, "tooltip": "Frames per temporal section, snapped down to the model grid (H3: 124 = its training length; 362 max). Shorter sections = smaller forwards = faster, but less temporal context."}),
            "section_overlap": ("INT", {"default": 22, "min": 0, "max": 1024, "tooltip": "Frames shared with the previous section (H3: 22 = 7 latent frames; LTX: 25). With 'lock overlap' they are the continuation context, not a crossfade."}),
            "continuity": (CONTINUITY_MODES, {"default": CONTINUITY_MODES[0], "tooltip": "Sequential sections only. lock overlap: the overlap frames are the previous section's refined output, locked with a temporal noise mask, and the new frames are denoised as their continuation (no seam). crossfade: independent sections blended over the overlap. none: hard cut."}),
            "vram_budget": (VRAM_BUDGET_CHOICES, {"default": VRAM_BUDGET_CHOICES[2], "tooltip": "Risk level = tokens per DiT forward (latent frames x window patches), what really drives VRAM and speed. The fewest windows that fit are used. Got an OOM? pick the level below. 'unlimited' = the whole frame is one window (fastest per step, largest activations)."}),
            "window_mode": (WINDOW_MODES, {"default": WINDOW_MODES[0], "tooltip": "fewest windows: biggest windows that fit the budget (fastest). native canvas: H3's 768p canvas windows (the shape it was trained on, more windows)."}),
            "min_overlap": ("INT", {"default": 128, "min": 0, "max": 512, "step": 32, "tooltip": "Minimum overlap between spatial windows (px) when more than one is needed."}),
            "denoise": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "KSampler-style strength on this model's curve (H3: 0.6 = sigma 0.947, the recipe for real footage). 0 = use start_sigma."}),
            "start_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.999, "step": 0.005, "tooltip": "Used when denoise is 0."}),
            "steps": ("INT", {"default": 5, "min": 1, "max": 100, "tooltip": "With the turbo LoRA + distilled_8: 5 (0.95 -> 0.63 -> 0). Base model: 12 on model_curve."}),
            "scheduler": (SCHEDULER_CHOICES, {"default": "model_curve", "tooltip": "distilled_8 with the 8-step turbo LoRA (steps = grid points from the end), model_curve with the base model."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "fuse_method": (FUSE_METHODS, {"default": "pyramid", "tooltip": "pyramid = Mixture of Diffusers weights; overlap-linear = MultiDiffusion."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "model_family": (FAMILY_CHOICES, {"default": "auto"}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print sections, windows, tokens per forward and ETA without sampling."}),
        }, "optional": {
            "sigmas": ("SIGMAS", {"tooltip": "Explicit schedule (cut at the start sigma) instead of steps + scheduler."}),
            "stage_prefix": ("STRING", {"default": "", "tooltip": "If set, every finished section is also written to <output>/bs_refine_stages/<prefix>_secNN.safetensors."}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "seconds_per_unit": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "Speed at 16k tokens per forward (0.15 = a 24 GB GPU with H3 int8). The ETA scales it with the tokens of the chosen windows."}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True, "tooltip": "Unload every model before each section's VAE encode / decode so the VAE gets the whole card (a 4K frame OOMs otherwise while the DiT pages sit in VRAM). The DiT pages back in seconds."}),
            "overlap_blend": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "How many frames at the END of the overlap the crossfade spans. 0 = the whole overlap (smoothest; with shared_noise both versions are nearly identical there, so it reads as stable content, not as a dissolve). Set 4-8 if you ever see a ghosted dissolve: the change then happens in a few frames instead."}),
            "shared_noise": ("BOOLEAN", {"default": True, "tooltip": "One noise field for the whole clip, sliced per section: the frames two sections share start from the SAME noise, so both produce nearly the same picture there and the crossfade is invisible. Off = independent noise per section (the old behaviour)."}),
            "h3_guide_frames": ("INT", {"default": 5, "min": 0, "max": 1024, "tooltip": "How many of the overlap frames the H3 guide clip covers, taken from the END of the overlap (snapped to a valid 17k+5 length on a block boundary; 0 = all of them). Condition tokens are added to EVERY forward: 22 frames are 7 tokens (~19% more tokens per forward on a 124-frame section, ~40% more time), 5 frames are 2 tokens (~5%). The guide only needs to anchor the frames next to the new content."}),
            "h3_guide": ("BOOLEAN", {"default": True, "tooltip": "H3 + lock overlap: the previous section's refined overlap frames also enter the next section as a clean keyframe guide clip (fl2v conditioning) the model sees at every step. Stops identity / hair jumps between sections at high denoise; the noise-mask lock alone is as noisy as the new frames in the early steps."}),
            "temporal_mode": (TEMPORAL_MODES, {"default": TEMPORAL_MODES[0], "tooltip": "joint windows (recommended): the clip is denoised ONCE and its temporal windows are fused at EVERY step, exactly like the spatial ones, so there is no join to hide at any denoise, and continuity / overlap_blend / shared_noise / h3_guide are not used. sequential sections: one sampling per section chained through the overlap (for clips too long to hold as one latent). section_frames / section_overlap size the temporal window in both modes."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "STRING", "INT", "INT")
    RETURN_NAMES = ("image", "report", "sections", "windows")
    FUNCTION = "refine"
    CATEGORY = CAT_REFINE
    DESCRIPTION = ("Joint (Mixture of Diffusers) refine of a clip of ANY length at its final size: temporal sections of section_frames, "
                   "each denoised as one latent with all spatial windows fused at every step, chained through a locked overlap "
                   "(temporal inpainting) so there is no seam in time. Windows are the fewest that fit the chosen VRAM budget.")

    def refine(self, model, vae, positive, negative, sampler, image, section_frames, section_overlap, continuity, vram_budget, window_mode,
               min_overlap, denoise, start_sigma, steps, scheduler, cfg, fuse_method, seed, model_family, flush_models_first, dry_run,
               sigmas=None, stage_prefix="", tiled_vae=True, seconds_per_unit=0.15, free_vram_before_vae=True, shared_noise=True, h3_guide=True,
               overlap_blend=0, h3_guide_frames=5, temporal_mode=TEMPORAL_MODES[0], unique_id=None):
        info = detect(model, vae, None, model_family)
        params = SectionParams(section_frames=section_frames, section_overlap=section_overlap, temporal_mode=temporal_mode, continuity=continuity,
                               vram_budget=vram_budget,
                               window_mode=window_mode, min_overlap=min_overlap, denoise=denoise, start_sigma=start_sigma, steps=steps,
                               scheduler=scheduler, cfg=cfg, fuse_method=fuse_method, seed=seed, model_family=model_family, tiled_vae=tiled_vae,
                               flush_first=flush_models_first, dry_run=dry_run, stage_prefix=stage_prefix, seconds_per_unit=seconds_per_unit,
                               progress_text=_progress_sender(unique_id), free_vram_before_vae=free_vram_before_vae, h3_guide=h3_guide,
                               shared_noise=shared_noise, overlap_blend=overlap_blend, h3_guide_frames=h3_guide_frames)
        res = run_sectioned(model, vae, positive, negative, sampler, image, info, params, sigmas=sigmas)
        return (res.frames, res.report, res.sections, res.windows)


class BSVideoBridge:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3 ref2va (references) or fl2va checkpoint, LoRA optional. cfg is 1 on H3."}),
            "vae": ("VAE", {"tooltip": "H3 video VAE."}),
            "sampler": ("SAMPLER", {"tooltip": "sa_solver_pece / euler."}),
            "video_a": ("IMAGE", {"tooltip": "The clip BEFORE the gap: its last frames are the context, and the whole clip is returned untouched in front of the fill."}),
            "video_b": ("IMAGE", {"tooltip": "The clip AFTER the gap: its first frames are the context, returned untouched after the fill."}),
            "width": ("INT", {"default": 1344, "min": 32, "max": MAX_RES, "step": 32, "tooltip": "Inference size. Both clips must be this size (or switch auto_resize on). 1344x768 is H3's native 16:9 canvas, where generation from noise is most reliable."}),
            "height": ("INT", {"default": 768, "min": 32, "max": MAX_RES, "step": 32}),
            "auto_resize": ("BOOLEAN", {"default": False, "tooltip": "OFF: clips of another size are an error. ON: both clips are rescaled (lanczos) to width x height, and returned at that size."}),
            "context": (CONTEXT_CHOICES, {"default": CONTEXT_CHOICES[1], "tooltip": "How many frames of each clip the model sees around the gap, locked. ALWAYS whole 17-frame VAE clips: A = the last 17k frames of A, B = the first 17k+5 frames of B (the trailing 5-frame pair is a clip of its own). A context that ends or starts in the middle of a clip is ignored by the DiT (it shows as a cut or a held frame). normal (17 / 22) is the sweet spot; custom uses context_frames_a / _b."}),
            "context_frames_a": ("INT", {"default": 17, "min": 17, "max": 340, "step": 17, "tooltip": "custom context: last frames of A, whole 17-frame clips (17, 34, 51...; snapped down)."}),
            "context_frames_b": ("INT", {"default": 22, "min": 5, "max": 345, "step": 17, "tooltip": "custom context: first frames of B, 17k+5 (5, 22, 39...; snapped down)."}),
            "generation_frames": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17, "tooltip": "The H3 generation length in frames at 24 fps, like a normal generation (124 = 5 s, 277, 362 = the trained maximum; snapped up to the 17k+5 grid). The contexts come OUT of it: 124 with 22 + 22 of context = 80 new frames. The report prints the split."}),
            "steps": ("INT", {"default": 12, "min": 1, "max": 100, "tooltip": "Base model: 12-20 on simple. With a 4-step LoRA: 4; with the 8-step LoRA: 8."}),
            "scheduler": (BRIDGE_SCHEDULERS, {"default": "simple", "tooltip": "Full sigma 1 -> 0 schedule (the fill is generated from pure noise). simple = what few-step LoRAs are trained on."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "1.0 on H3 (the negative is then never evaluated)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "vram_budget": (VRAM_BUDGET_CHOICES, {"default": VRAM_BUDGET_CHOICES[2], "tooltip": "Tokens per DiT forward you allow. At 1344x768 a bridge of ~100 frames is ~30k tokens: one window on any level. Bigger sizes get the fewest fused windows that fit."}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print the layout (contexts, fill, tokens, audio, windows, ETA) without sampling; the fill is then a crossfade between A's last frame and B's first."}),
        }, "optional": {
            "positive": ("CONDITIONING", {"tooltip": "Optional: your own conditioning (e.g. MiniMax H3 Reference to Video with your references). Leave it unconnected and connect clip + write the prompt below: the node then builds the conditioning itself, cutting the reference frames from the two clips (reference_mode)."}),
            "negative": ("CONDITIONING", {"tooltip": "Only evaluated when cfg > 1. Left unconnected the positive is reused."}),
            "clip": ("CLIP", {"tooltip": "The MiniMax CLIP (Qwen3-VL) when the node builds the conditioning itself (positive unconnected)."}),
            "audio_vae": ("VAE", {"tooltip": "H3 audio VAE. With it (and the soundtracks) the gap's audio is generated as a continuation of A's tail and B's head, and the audio output is A + gap + B. Without it the audio output is None."}),
            "audio_a": ("AUDIO", {"tooltip": "Soundtrack of video_a (aligned to its frames)."}),
            "audio_b": ("AUDIO", {"tooltip": "Soundtrack of video_b."}),
            "sigmas": ("SIGMAS", {"tooltip": "Explicit schedule instead of steps + scheduler; must start at 1.0."}),
            "h3_guide": (GUIDE_MODES, {"default": GUIDE_MODES[2], "tooltip": "off (the NKD bridge recipe): the contexts are anchored by the noise-mask lock and the references only. on: they also enter as keyframe guide clips (clean condition rows at every step). auto: guide clips only on cores that re-noise locked rows."}),
            "join_blend": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "0 = exact cut on the token boundary, the original frames untouched (the design). N = also crossfade N frames on each side between the originals and the model's own decode of them, a safety net if a junction ever shows a VAE-level step."}),
            "window_mode": (WINDOW_MODES, {"default": WINDOW_MODES[0]}),
            "min_overlap": ("INT", {"default": 128, "min": 0, "max": 512, "step": 32}),
            "fuse_method": (FUSE_METHODS, {"default": "pyramid"}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True}),
            "stage_prefix": ("STRING", {"default": "", "tooltip": "If set, the working clip (contexts + fill) and the audio are written to <output>/bs_refine_stages/<prefix>_bridge.safetensors."}),
            "seconds_per_unit": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 100.0, "step": 0.01}),
            "model_family": (FAMILY_CHOICES, {"default": "auto"}),
            "decoded_edge": ("INT", {"default": 17, "min": 0, "max": 64, "tooltip": "Frames of each context taken from the model's DECODE instead of the originals (capped at the context length). The NKD bridge recipe outputs the whole decode; the H3 VAE decoder crossfades consecutive 17-frame clips over 5 frames, so the joins are smooth inside the decode. VAE round trip on those frames ~0.01. 0 = the originals, switched exactly on the clip boundary."}),
            "context_flex": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.9, "step": 0.05, "tooltip": "0 = hard lock of the context tokens (the NKD bridge recipe). > 0 = the noise-mask value of those tokens: they run at that fraction of each step's sigma and may drift to meet the fill, and the output crossfades each context from the originals to the model's version over its whole length."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Used when positive is unconnected: describe the continuous camera move that joins the two clips. The node appends the sentence that names the reference tags (<Picture 1>, <Picture 2>, <Video 1>) unless you name them yourself."}),
            "reference_mode": (REF_MODES, {"default": REF_MODES[2], "tooltip": "Used when positive is unconnected: the reference material the node cuts from the two clips and feeds MiniMax H3 Reference to Video. A's last frame and B's first frame show the picture at each end of the gap; A's tail as a reference VIDEO gives the camera's real speed and look (what the NKD bridge recipe relies on, there with the whole clip A)."}),
            "ref_tail_frames": ("INT", {"default": 56, "min": 5, "max": 362, "step": 17, "tooltip": "Length of the A tail reference clip (17k+5, capped at the clip). 56 frames = 17 tokens on every forward, about half a 124-frame bridge; the whole clip A costs as much as the bridge itself."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("image", "audio", "fill", "bridge_clip", "report", "fill_frames")
    FUNCTION = "bridge"

    @classmethod
    def VALIDATE_INPUTS(cls, context):
        # the combo text of an older release (a node saved on the canvas) is accepted: matched on its first word
        if context_preset_key(context) is None:
            return f"context must be one of {CONTEXT_CHOICES}"
        return True
    CATEGORY = CAT_GENERATE
    DESCRIPTION = ("Join two clips with generated frames on MiniMax H3 (ref2va / fl2va): ONE generation of generation_frames frames = [tail of A | new | head of B], "
                   "the conditioning built by the node from clip + prompt with the reference frames cut from the two clips (or your own positive), "
                   "the A and B frames (whole 17-frame VAE clips) locked AND fed as keyframe guide clips (clean anchors at every step), references pass through, "
                   "the gap's audio is generated to continue both soundtracks, and the output is A + fill + B with the original frames untouched.")

    def bridge(self, model, vae, sampler, video_a, video_b, width, height, auto_resize, context, context_frames_a, context_frames_b,
               generation_frames, steps, scheduler, cfg, seed, vram_budget, flush_models_first, dry_run, positive=None, negative=None, audio_vae=None, audio_a=None,
               audio_b=None, sigmas=None, h3_guide=GUIDE_MODES[2], join_blend=0, window_mode=WINDOW_MODES[0], min_overlap=128,
               fuse_method="pyramid", tiled_vae=True, free_vram_before_vae=True, stage_prefix="", seconds_per_unit=0.15, model_family="auto",
               decoded_edge=17, context_flex=0.0, clip=None, prompt="", reference_mode=REF_MODES[2], ref_tail_frames=56, unique_id=None):
        info = detect(model, vae, None, model_family)
        params = BridgeParams(width=width, height=height, auto_resize=auto_resize, context=context, context_frames_a=context_frames_a,
                              context_frames_b=context_frames_b, generation_frames=generation_frames, steps=steps, scheduler=scheduler, cfg=cfg, seed=seed,
                              vram_budget=vram_budget, window_mode=window_mode, min_overlap=min_overlap, fuse_method=fuse_method, h3_guide=h3_guide,
                              join_blend=join_blend, decoded_edge=decoded_edge, context_flex=context_flex, prompt=prompt, reference_mode=reference_mode,
                              ref_tail_frames=ref_tail_frames, tiled_vae=tiled_vae, flush_first=flush_models_first,
                              free_vram_before_vae=free_vram_before_vae, dry_run=dry_run, stage_prefix=stage_prefix, seconds_per_unit=seconds_per_unit,
                              progress_text=_progress_sender(unique_id))
        res = run_bridge(model, vae, positive, negative, sampler, video_a, video_b, info, params, audio_vae=audio_vae, audio_a=audio_a,
                         audio_b=audio_b, sigmas=sigmas, clip=clip)
        return (res.frames, res.audio, res.fill, res.bridge, res.report, int(res.plan.fill))


class BSVideoBridgeRefs:
    """The reference material the NKD bridge recipe feeds MiniMax H3 Reference to Video, cut from the two clips."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_a": ("IMAGE", {"tooltip": "The clip BEFORE the gap (the same video_a as Video Bridge)."}),
            "video_b": ("IMAGE", {"tooltip": "The clip AFTER the gap."}),
            "tail_frames": ("INT", {"default": 56, "min": 5, "max": 362, "step": 17, "tooltip": "Length of the a_tail / b_head reference clips (17k+5, snapped down, capped at the clip length). 56 frames = 17 tokens = about half the cost of a 124-frame bridge; the whole clip A as a reference (the NKD workflow) costs as much as the bridge itself."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("a_last", "b_first", "a_tail", "b_head")
    FUNCTION = "cut"
    CATEGORY = CAT_ADVANCED
    DESCRIPTION = ("Reference material for a Video Bridge, cut from the two clips: A's last frame and B's first frame (reference IMAGES: the "
                   "picture at each end of the gap, <Picture 1> / <Picture 2>) and the last frames of A / first frames of B (a SHORT reference "
                   "VIDEO, <Video 1>: the camera's real speed and look). Wire them to MiniMax H3 Reference to Video.")

    def cut(self, video_a, video_b, tail_frames):
        a = video_a[..., :3]
        b = video_b[..., :3]
        n = max(5, int(tail_frames))
        n_a = ((min(n, int(a.shape[0])) - 5) // 17) * 17 + 5 if a.shape[0] >= 5 else int(a.shape[0])
        n_b = ((min(n, int(b.shape[0])) - 5) // 17) * 17 + 5 if b.shape[0] >= 5 else int(b.shape[0])
        return (a[-1:].contiguous(), b[:1].contiguous(), a[-n_a:].contiguous(), b[:n_b].contiguous())


class BSH3ReferenceSet:
    """One set of reference material (images, videos with their soundtracks, audios, an optional prompt) for one pass of Video Continue.
    Chain several: the passes use them one after another, at random or shuffled."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "previous": (REF_SETS_TYPE, {"tooltip": "The sets before this one (chain the nodes: pass 1 uses the first set of the chain)."}),
            "image_1": ("IMAGE", {"tooltip": "Reference images (<Picture 1>, <Picture 2>, ...): what the shot looks at; one frame each (the first of a batch). ALL the material of this node goes to the SAME pass; chain nodes (previous) for different passes."}),
            "image_2": ("IMAGE",),
            "image_3": ("IMAGE",),
            "video_1": ("IMAGE", {"tooltip": "Reference videos (<Video 1>, <Video 2>, ...): frames at 24 fps, cropped by the core node to the pass length and 17k+5. A video costs its tokens on EVERY forward: keep them short (56 frames = 17 tokens) or lower ref_video_scale."}),
            "video_2": ("IMAGE",),
            "video_audio_1": ("AUDIO", {"tooltip": "Soundtrack of video_1 (<Audio 1> before <Video 1>)."}),
            "video_audio_2": ("AUDIO",),
            "audio_1": ("AUDIO", {"tooltip": "Standalone reference audios (<Audio j>), style references for the generated sound."}),
            "audio_2": ("AUDIO",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional prompt for the passes that use THIS set (name its tags: <Picture 1>, <Video 1>, <Audio 1>...). Empty = the Video Continue prompt."}),
            "image_4": ("IMAGE",),
            "image_5": ("IMAGE",),
            "image_6": ("IMAGE",),
            "video_3": ("IMAGE",),
            "video_audio_3": ("AUDIO",),
            "audio_3": ("AUDIO",),
        }}

    RETURN_TYPES = (REF_SETS_TYPE,)
    RETURN_NAMES = ("ref_sets",)
    FUNCTION = "make"
    CATEGORY = CAT_GENERATE
    DESCRIPTION = ("A set of references for one pass of Video Continue: images, videos (with their soundtracks), audios and an optional prompt of "
                   "its own, exactly what MiniMax H3 Reference to Video accepts. Chain the nodes (previous) to hand several sets to Video Continue, "
                   "which deals them to its passes sequentially, at random or shuffled; without sets it uses its own references.")

    def make(self, previous=None, image_1=None, image_2=None, image_3=None, video_1=None, video_2=None, video_audio_1=None, video_audio_2=None,
             audio_1=None, audio_2=None, prompt="", image_4=None, image_5=None, image_6=None, video_3=None, video_audio_3=None, audio_3=None):
        rs = make_reference_set(prompt, [image_1, image_2, image_3, image_4, image_5, image_6], [video_1, video_2, video_3],
                                [video_audio_1, video_audio_2, video_audio_3], [audio_1, audio_2, audio_3])
        return (list(previous or []) + [rs],)


class BSH3ConditioningSet:
    """A ready conditioning (the positive of the core MiniMax H3 Reference to Video node, references included) as one set for one pass."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING", {"tooltip": "The positive of a MiniMax H3 Reference to Video node (prompt + up to 9 reference images, 3 videos with their soundtracks, 3 audios), or any H3 conditioning. Used as it is by the passes this set is dealt to."}),
        }, "optional": {
            "previous": (REF_SETS_TYPE, {"tooltip": "The sets before this one (chain Conditioning Set and Reference Set nodes freely)."}),
            "label": ("STRING", {"default": "", "tooltip": "A name for the report."}),
        }}

    RETURN_TYPES = (REF_SETS_TYPE,)
    RETURN_NAMES = ("ref_sets",)
    FUNCTION = "make"
    CATEGORY = CAT_GENERATE
    DESCRIPTION = ("Use a ready conditioning as one reference set of Video Continue: build it with the core MiniMax H3 Reference to Video node "
                   "(its own prompt and references) and chain as many as passes you want to vary. The clip's current tail and the motion "
                   "reference are then added at the DiT level, unnamed (a ready conditioning cannot be re-tokenized); with Reference Set nodes "
                   "the node tokenizes them itself and names them in the prompt.")

    def make(self, conditioning, previous=None, label=""):
        return (list(previous or []) + [make_conditioning_set(conditioning, label)],)


class BSVideoContinue:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3 ref2va (references) or fl2va checkpoint, LoRA optional. cfg is 1 on H3."}),
            "vae": ("VAE", {"tooltip": "H3 video VAE."}),
            "sampler": ("SAMPLER", {"tooltip": "sa_solver_pece / euler."}),
            "width": ("INT", {"default": 1344, "min": 32, "max": MAX_RES, "step": 32, "tooltip": "Inference size. The clip must be this size (or switch auto_resize on). 1344x768 is H3's native 16:9 canvas."}),
            "height": ("INT", {"default": 768, "min": 32, "max": MAX_RES, "step": 32}),
            "auto_resize": ("BOOLEAN", {"default": False, "tooltip": "OFF: a clip of another size is an error. ON: it is rescaled (lanczos) to width x height."}),
            "context": (EXTEND_CONTEXT_CHOICES, {"default": EXTEND_CONTEXT_CHOICES[0], "tooltip": "How many frames of the clip so far every pass sees, locked: whole 17-frame VAE clips. 17 (5 tokens) is the cheapest and joins fine; 34 / 51 when the motion needs more history. custom uses context_frames."}),
            "context_frames": ("INT", {"default": 17, "min": 17, "max": 340, "step": 17, "tooltip": "custom context: whole 17-frame clips (17, 34, 51...; snapped down)."}),
            "generation_frames": ("INT", {"default": 124, "min": 22, "max": 3600, "step": 17, "tooltip": "Frames H3 generates per pass (17k+5; 124 = 5 s, 277, 362 = the trained maximum). Each pass adds generation_frames - context new frames; fewer, longer passes = fewer joins but slower per pass (attention is quadratic in frames)."}),
            "total_seconds": ("FLOAT", {"default": 60.0, "min": 0.0, "max": 3600.0, "step": 0.5, "tooltip": "Target length of the OUTPUT (source + continuation) in seconds at 24 fps. The node plans the passes, shortens the last one to land on it and crops to it. 60 s from a 5 s clip = 13 passes of 124 frames with 17 of context."}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 100, "tooltip": "4 with the 4-step LoRA, 12-20 with the base model."}),
            "scheduler": (BRIDGE_SCHEDULERS, {"default": "simple", "tooltip": "Full sigma 1 -> 0 schedule (each pass generates from pure noise). Wire your own SIGMAS instead if you have a curve you trust."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "1.0 on H3."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Pass k uses seed + k * 100000."}),
            "vram_budget": (VRAM_BUDGET_CHOICES, {"default": VRAM_BUDGET_CHOICES[2], "tooltip": "Tokens per DiT forward you allow: the fewest spatial windows that fit are used (one at 1344x768 with 124 frames on any level)."}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print the pass plan (frames, joins, tokens, references, ETA) without sampling; the output is then the source with its last frame held."}),
        }, "optional": {
            "video": ("IMAGE", {"tooltip": "Optional: the clip to continue (its last frames are the context of the first pass; the whole clip is returned in front of the continuation). Leave it unconnected and the first pass generates the shot FROM SCRATCH from the prompt and the references, the passes after it continue it."}),
            "positive": ("CONDITIONING", {"tooltip": "Optional: your own conditioning (e.g. MiniMax H3 Reference to Video with your references), shared by every pass. Leave it unconnected and connect clip + write the prompt: the node builds it (reference_mode); with reference sets the sets are used instead."}),
            "negative": ("CONDITIONING", {"tooltip": "Only evaluated when cfg > 1. Left unconnected the positive is reused."}),
            "clip": ("CLIP", {"tooltip": "The MiniMax CLIP (Qwen3-VL) when the node builds the conditioning itself (positive unconnected)."}),
            "audio_vae": ("VAE", {"tooltip": "H3 audio VAE. With it the soundtrack is continued pass by pass (the context's audio locked, the rest generated); the audio output is the source's soundtrack + the generated continuation. Without it the audio output is None."}),
            "audio": ("AUDIO", {"tooltip": "The clip's soundtrack (aligned to its frames)."}),
            "sigmas": ("SIGMAS", {"tooltip": "Explicit schedule instead of steps + scheduler; must start at 1.0."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Used when positive is unconnected: describe the continuous shot (what the camera keeps doing). One prompt for every pass. The node appends the sentence naming the reference tags (<Picture 1>, <Video 1>) unless you name them yourself."}),
            "reference_mode": (XREF_MODES, {"default": XREF_MODES[2], "tooltip": "Used when positive is unconnected: the reference material the node cuts ONCE from the source and feeds MiniMax H3 Reference to Video for every pass. The source's last frame shows the picture where the continuation starts; the source's tail as a reference VIDEO gives the camera's real speed and look (what keeps a long shot consistent)."}),
            "ref_tail_frames": ("INT", {"default": 56, "min": 5, "max": 362, "step": 17, "tooltip": "Length of the source tail reference clip (17k+5, capped at the clip). 56 frames = 17 tokens on every forward of every pass."}),
            "h3_guide": (GUIDE_MODES, {"default": GUIDE_MODES[2], "tooltip": "off: the context is anchored by the noise-mask lock and the references. on: it also enters as a keyframe guide clip. auto: guide only on cores that re-noise locked rows."}),
            "decoded_edge": ("INT", {"default": 17, "min": 0, "max": 64, "tooltip": "Context frames replaced by the pass's own decode of them (capped at the context). The whole context by default: every join then lives inside one decode (the VAE decoder crossfades consecutive clips)."}),
            "context_flex": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.9, "step": 0.05, "tooltip": "0 = hard lock of the context tokens. > 0 = their noise-mask value: they may drift a little to meet the new frames; the replaced context frames are then faded from the originals into the decode."}),
            "window_mode": (WINDOW_MODES, {"default": WINDOW_MODES[0]}),
            "min_overlap": ("INT", {"default": 128, "min": 0, "max": 512, "step": 32}),
            "fuse_method": (FUSE_METHODS, {"default": "pyramid"}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True}),
            "stage_prefix": ("STRING", {"default": "", "tooltip": "If set, the clip after every pass is written to <output>/bs_refine_stages/<prefix>_passNN.safetensors (resume material if a long run dies)."}),
            "seconds_per_unit": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 100.0, "step": 0.01}),
            "model_family": (FAMILY_CHOICES, {"default": "auto"}),
            "reference_sets": (REF_SETS_TYPE, {"tooltip": "Optional: a chain of Video Continue Reference Set nodes. With sets the passes use them one per pass (reference_order) instead of the node's own references; needs clip."}),
            "reference_order": (REF_ORDERS, {"default": REF_ORDERS[0], "tooltip": "How the reference sets are dealt to the passes: sequential = set 1, 2, ... then 1 again (round robin); random = one set per pass, seeded from seed + pass; shuffle = every set once, in a seeded order, before repeating."}),
            "add_current_tail": ("BOOLEAN", {"default": True, "tooltip": "Every pass also gets the clip's CURRENT tail (ref_tail_frames) as its last reference video, rebuilt per pass: the camera's speed and look the model sees as a reference are always the previous pass's, not the source's from a minute ago. 17 tokens per forward and one text-encoder run per pass. Applies to reference sets and to the node's own tail reference."}),
            "motion_video": ("IMAGE", {"tooltip": "Optional LONG reference video that drives the motion (a 3D previz of the camera move, a long shot of the same kind). With motion_sync every pass receives the reference frames that sit on its own output frames, so the reference is continuous but changes along the clip; needs clip. It costs its frames' tokens on every forward (a pass-length segment = as many as the pass itself)."}),
            "motion_sync": ("BOOLEAN", {"default": True, "tooltip": "ON: the motion reference is SLICED to the timeline (pass k gets reference frames [start, start + generation) of ITS output frames, context included, so the overlap matches too); shorter reference = it loops, longer = only what is needed is used. OFF: every pass gets the reference from its start, as in a plain H3 inference."}),
            "motion_start": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Reference frame that sits on OUTPUT frame 0 (motion_sync) or the first frame given to every pass (not synced). Use it when the reference does not start where the source clip starts."}),
            "motion_scale": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "The motion reference is handed to the model at this fraction of its size (multiples of 32 px). Its rows on every forward scale with the SQUARE: 0.5 = a quarter of the tokens (672x384 for a 1344x768 reference). The core keeps a reference video at its own size when it is smaller than the 768p canvas."}),
            "ref_video_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "The same multiplier for the OTHER reference videos: the sets' videos and the clip's current tail."}),
            "live_preview": (PREVIEW_MODES, {"default": PREVIEW_MODES[0], "tooltip": "After every pass an MP4 is written to ComfyUI's temp folder and shown on this node while the run goes on: this pass's clip (context + new, so the join is visible) or the whole clip so far. Cancel the prompt if it goes wrong: the clip so far is then saved to the output folder (and as a stage file)."}),
            "loop": ("BOOLEAN", {"default": False, "tooltip": "Seamless LOOP: the last pass is a bridge from the clip's tail to its head ([tail locked | loop_fill new | head locked]), so the last frame leads straight into frame 0. The head is replaced by that pass's decode, so the loop point lives inside one decode like every other join. The output keeps total_seconds (the normal passes stop loop_fill frames earlier)."}),
            "loop_fill": ("INT", {"default": 51, "min": 17, "max": 340, "step": 17, "tooltip": "New frames of the loop's bridge pass (whole 17-frame clips). 51 = 2 s: enough for the camera to arrive back at its starting move; more when the tail and the head are far apart."}),
            "loop_head": ("INT", {"default": 22, "min": 5, "max": 345, "step": 17, "tooltip": "Frames of the clip's head locked at the end of the bridge pass (17k+5): 22 = one clip + the trailing pair."}),
            "motion_init": ("BOOLEAN", {"default": False, "tooltip": "Video to video inside the continuation: the NEW frames of every pass start from the motion_video's own frames (resized to the generation size, synced to the timeline) noised to motion_init_denoise, instead of pure noise. The camera move then comes from the reference's latent, by construction; the prompt and the references give the look; the context stays locked. Needs motion_video."}),
            "motion_init_denoise": ("FLOAT", {"default": 0.9, "min": 0.3, "max": 1.0, "step": 0.005, "round": 0.001, "tooltip": "KSampler-style strength of that init on the model's curve. H3's curve (shift 12) is steep here: 0.9 = sigma 0.991 keeps a 3D previz's layout closely; 0.95 = 0.9956, 0.97 = 0.9974, 0.99 = 0.9992. Too much of the reference's look showing through: raise it (or blur the init); the move drifting away from the reference: lower it. 1.0 = pure noise = off."}),
            "motion_init_blur": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 512.0, "step": 0.5, "tooltip": "Gaussian blur (sigma in px) of the init frames before they are encoded: the reference then lends its masses and its camera move, not its textures or its grid. It is in PIXELS of the generation size, so scale it with the resolution: 32 at 608x352 is about 70 at 1344x768 and 100 at 1920x1088 for the same effect. Large values are computed on a reduced frame (cheap). 0 = off."}),
            "motion_init_gray": ("BOOLEAN", {"default": False, "tooltip": "Luminance-only init: the previz's colours cannot be copied either, only its light and dark masses and their move. On with a checker-textured previz."}),
            "motion_reference": ("BOOLEAN", {"default": True, "tooltip": "The motion video ALSO enters as a <Video k> reference (its look and speed shown to the model). Off: it only initialises the frames (motion_init), the model never sees it as a reference, so its look cannot leak through that door. Turn it off when motion_init is on and the previz look shows up in new content."}),
            "motion_init_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.9999, "step": 0.0001, "round": 0.0001, "tooltip": "The start sigma of the init DIRECTLY, instead of motion_init_denoise (0 = use the denoise). What it means: the first step's input is (1 - sigma) x the init frames + sigma x noise, so 0.9990 keeps 0.10 % of the init, 0.9995 keeps 0.05 %, 0.9999 keeps 0.01 %; H3 (shift 12) still reads the camera move from that much, and the previz's look stops showing somewhere in that range (the denoise scale is useless here: 0.99 = 0.9992, 0.995 = 0.9996). Higher = less of the previz, weaker motion; lower = stronger motion, more previz. The report prints the start sigma and the signal %."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("image", "audio", "new_frames", "report", "passes")
    FUNCTION = "extend"
    CATEGORY = CAT_GENERATE
    DESCRIPTION = ("Continue a clip seamlessly on MiniMax H3 (ref2va / fl2va) up to a target duration, in ONE prompt: every pass generates "
                   "generation_frames frames whose first context frames are the clip's tail (whole 17-frame VAE clips, locked), the pass's "
                   "decode replaces the tail so every join lives inside one decode, and the next pass continues from the new tail. One "
                   "prompt and one set of references (cut once from the source: its last frame and its tail as a short reference video) for "
                   "every pass; the soundtrack is continued the same way; spatial windows by the VRAM budget.")

    @classmethod
    def VALIDATE_INPUTS(cls, context):
        from .extend import EXTEND_CONTEXT_PRESETS
        word = str(context).split(":")[0].strip().lower()
        if context in EXTEND_CONTEXT_PRESETS or any(k.split(":")[0].strip().lower() == word for k in EXTEND_CONTEXT_PRESETS):
            return True
        return f"context must be one of {EXTEND_CONTEXT_CHOICES}"

    def extend(self, model, vae, sampler, width, height, auto_resize, context, context_frames, generation_frames, total_seconds, steps,
               scheduler, cfg, seed, vram_budget, flush_models_first, dry_run, video=None, positive=None, negative=None, clip=None, audio_vae=None, audio=None,
               sigmas=None, prompt="", reference_mode=XREF_MODES[2], ref_tail_frames=56, h3_guide=GUIDE_MODES[2], decoded_edge=17, context_flex=0.0,
               window_mode=WINDOW_MODES[0], min_overlap=128, fuse_method="pyramid", tiled_vae=True, free_vram_before_vae=True, stage_prefix="",
               seconds_per_unit=0.15, model_family="auto", reference_sets=None, reference_order=REF_ORDERS[0], add_current_tail=True,
               motion_video=None, motion_sync=True, motion_start=0, motion_scale=0.5, ref_video_scale=1.0, live_preview=PREVIEW_MODES[0],
               loop=False, loop_fill=51, loop_head=22, motion_init=False, motion_init_denoise=0.9, motion_init_blur=0.0, motion_init_gray=False, motion_reference=True,
               motion_init_sigma=0.0, unique_id=None):
        info = detect(model, vae, None, model_family)
        params = ExtendParams(width=width, height=height, auto_resize=auto_resize, context=context, context_frames=context_frames,
                              generation_frames=generation_frames, total_seconds=total_seconds, steps=steps, scheduler=scheduler, cfg=cfg, seed=seed,
                              vram_budget=vram_budget, window_mode=window_mode, min_overlap=min_overlap, fuse_method=fuse_method, h3_guide=h3_guide,
                              decoded_edge=decoded_edge, context_flex=context_flex, prompt=prompt, reference_mode=reference_mode,
                              ref_tail_frames=ref_tail_frames, reference_order=reference_order, add_current_tail=add_current_tail,
                              motion_sync=motion_sync, motion_start=motion_start, motion_scale=motion_scale, ref_video_scale=ref_video_scale,
                              live_preview=live_preview, preview_sink=make_preview_sink(unique_id, stage_prefix or "bs_continue"),
                              loop=loop, loop_fill=loop_fill, loop_head=loop_head, motion_init=motion_init, motion_init_denoise=motion_init_denoise,
                              motion_init_blur=motion_init_blur, motion_init_gray=motion_init_gray, motion_reference=motion_reference,
                              motion_init_sigma=motion_init_sigma,
                              tiled_vae=tiled_vae, flush_first=flush_models_first,
                              free_vram_before_vae=free_vram_before_vae, dry_run=dry_run, stage_prefix=stage_prefix, seconds_per_unit=seconds_per_unit,
                              progress_text=_progress_sender(unique_id))
        res = run_extend(model, vae, positive, negative, sampler, video, info, params, audio_vae=audio_vae, audio=audio, sigmas=sigmas, clip=clip,
                         ref_sets=reference_sets, motion_video=motion_video)
        result = (res.frames, res.audio, res.new_frames, res.report, len(res.plan.passes))
        entries = [{k: v for k, v in e.items() if k != "path"} for e in getattr(params.preview_sink, "entries", [])]
        if entries:
            return {"ui": {"images": entries, "animated": (True,)}, "result": result}   # the previews stay on the node after the run
        return result


class BSVideoSectionedRefineFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE",),
            "positive": ("CONDITIONING", {"tooltip": "Describe the footage (H3 refines every window guided by it); ref2va references pass through."}),
            "sampler": ("SAMPLER",),
            "width": ("INT", {"default": 2560, "min": 32, "max": MAX_RES, "step": 32, "tooltip": "TARGET size (multiples of 32): 2560x1440, 1920x1088, 3840x2176. Every section is upscaled to it before the refine."}),
            "height": ("INT", {"default": 1440, "min": 32, "max": MAX_RES, "step": 32}),
            "upscale_method": (UPSCALE_METHODS, {"default": "lanczos", "tooltip": "Pixel upscale of the source frames (an UPSCALE_MODEL runs first when connected)."}),
            "section_frames": ("INT", {"default": 124, "min": 22, "max": 3600, "step": 17, "tooltip": "Frames per section, ONE latent each (17k+5; 124 = H3's training length; 277 / 362 = fewer joins, slower sections). The first section is whole, the next ones start with `context` frames of the previous refined output."}),
            "context": (EXTEND_CONTEXT_CHOICES, {"default": EXTEND_CONTEXT_CHOICES[0], "tooltip": "Frames of the previous section's REFINED output at the start of every section, locked: whole 17-frame VAE clips (17 / 34 / 51)."}),
            "context_frames": ("INT", {"default": 17, "min": 17, "max": 340, "step": 17, "tooltip": "custom context (17k)."}),
            "denoise": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "KSampler-style strength on this model's curve (H3: 0.6 = sigma 0.947, the recipe for real footage). 0 = use start_sigma."}),
            "start_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.999, "step": 0.005, "tooltip": "Used when denoise is 0."}),
            "steps": ("INT", {"default": 5, "min": 1, "max": 100, "tooltip": "With the turbo LoRA + distilled_8: 5. Base model: 12 on model_curve."}),
            "scheduler": (SCHEDULER_CHOICES, {"default": "model_curve", "tooltip": "distilled_8 with the 8-step turbo LoRA, model_curve with the base model."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Section k uses seed + k * 100000."}),
            "vram_budget": (VRAM_BUDGET_CHOICES, {"default": VRAM_BUDGET_CHOICES[2], "tooltip": "Tokens per DiT forward you allow: the fewest spatial windows that fit are used. OOM? pick the level below."}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print the source info, the section plan, the windows and the ETA without decoding or writing anything."}),
        }, "optional": {
            "video": ("VIDEO", {"tooltip": "The source video from LoadVideo (a file on disk; a trimmed VIDEO is honoured). Or give video_path."}),
            "video_path": ("STRING", {"default": "", "tooltip": "Full path of the source video file, used when video is not connected."}),
            "negative": ("CONDITIONING",),
            "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Optional ESRGAN-class model applied to every section before the resize to the target."}),
            "sigmas": ("SIGMAS", {"tooltip": "Explicit schedule (cut at the start sigma) instead of steps + scheduler."}),
            "h3_guide": (GUIDE_MODES, {"default": GUIDE_MODES[2], "tooltip": "off: the context is anchored by the noise-mask lock. on: also as a keyframe guide clip."}),
            "context_flex": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.9, "step": 0.05, "tooltip": "0 = hard lock of the context tokens; > 0 = they may drift a little to meet the new frames."}),
            "window_mode": (WINDOW_MODES, {"default": WINDOW_MODES[0]}),
            "min_overlap": ("INT", {"default": 128, "min": 0, "max": 512, "step": 32}),
            "fuse_method": (FUSE_METHODS, {"default": "pyramid"}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True, "tooltip": "Unload every model before each section's VAE encode / decode (a 4K frame needs the whole card for the VAE)."}),
            "output_prefix": ("STRING", {"default": "video/BS_refined", "tooltip": "Output file name prefix inside ComfyUI's output folder (a counter is appended). The file is written section by section as the run goes on."}),
            "codec": (CODEC_CHOICES, {"default": "h264", "tooltip": "h264 (libx264) or hevc (libx265), MP4 container, yuv420p."}),
            "crf": ("INT", {"default": 16, "min": 0, "max": 51, "tooltip": "Quality (lower = better, bigger). 16 is visually lossless for most footage; 12 for a master."}),
            "keep_audio": ("BOOLEAN", {"default": True, "tooltip": "Copy the source's soundtrack into the output untouched (an upscale keeps its audio). Not possible for a trimmed VIDEO input."}),
            "live_preview": (PREVIEW_MODES, {"default": PREVIEW_MODES[0], "tooltip": "Show every refined section on the node while the run goes on (an MP4 in the temp folder). Cancel if it goes wrong: the output file keeps every section written so far."}),
            "max_sections": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "0 = the whole video. n = stop after n sections: a quick test of the settings on the first seconds of a long video."}),
            "seconds_per_unit": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 100.0, "step": 0.01}),
            "model_family": (FAMILY_CHOICES, {"default": "auto"}),
            "images": ("IMAGE", {"tooltip": "The frames themselves instead of a file (the image output of Video Continue: one prompt from the generation to the 2K file). They are handed over section by section; the result still goes to disk as it comes."}),
            "audio": ("AUDIO", {"tooltip": "With images: this soundtrack (Video Continue's audio output) is encoded into the output file (aac). A file source copies its own audio."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("VIDEO", "STRING", "STRING", "INT")
    RETURN_NAMES = ("video", "path", "report", "sections")
    FUNCTION = "refine"
    CATEGORY = CAT_REFINE
    DESCRIPTION = ("Upscale + refine a video of ANY length in streaming: the source file is decoded section by section (never loaded whole), every "
                   "section is upscaled to the target size and refined as one latent with its spatial windows fused at every step, the first "
                   "context frames of every section are the previous section's refined output (locked, whole 17-frame VAE clips, the join inside "
                   "one decode), and the result is encoded into the output file as it comes, the original soundtrack copied in. A minute of 2K "
                   "no longer needs 250 GB of RAM.")

    @classmethod
    def VALIDATE_INPUTS(cls, context):
        from .extend import EXTEND_CONTEXT_PRESETS
        word = str(context).split(":")[0].strip().lower()
        if context in EXTEND_CONTEXT_PRESETS or any(k.split(":")[0].strip().lower() == word for k in EXTEND_CONTEXT_PRESETS):
            return True
        return f"context must be one of {EXTEND_CONTEXT_CHOICES}"

    def refine(self, model, vae, positive, sampler, width, height, upscale_method, section_frames, context, context_frames, denoise, start_sigma,
               steps, scheduler, cfg, seed, vram_budget, flush_models_first, dry_run, video=None, video_path="", negative=None, upscale_model=None,
               sigmas=None, h3_guide=GUIDE_MODES[2], context_flex=0.0, window_mode=WINDOW_MODES[0], min_overlap=128, fuse_method="pyramid",
               tiled_vae=True, free_vram_before_vae=True, output_prefix="video/BS_refined", codec="h264", crf=16, keep_audio=True,
               live_preview=PREVIEW_MODES[0], max_sections=0, seconds_per_unit=0.15, model_family="auto", images=None, audio=None, unique_id=None):
        if images is None and video is None and not str(video_path).strip():
            raise ValueError("connect images (frames), a VIDEO (LoadVideo) or give video_path")
        if images is not None:
            source, start_time, duration = "", 0.0, 0.0
        else:
            source, start_time, duration = video_source_path(video if video is not None else str(video_path).strip())
        info = detect(model, vae, None, model_family)
        out_path, ui_entry = self._output_path(output_prefix, codec, int(width), int(height))
        params = StreamParams(width=width, height=height, upscale_method=upscale_method, section_frames=section_frames, context=context,
                              context_frames=context_frames, denoise=denoise, start_sigma=start_sigma, steps=steps, scheduler=scheduler, cfg=cfg,
                              seed=seed, vram_budget=vram_budget, window_mode=window_mode, min_overlap=min_overlap, fuse_method=fuse_method,
                              h3_guide=h3_guide, context_flex=context_flex, tiled_vae=tiled_vae, flush_first=flush_models_first,
                              free_vram_before_vae=free_vram_before_vae, dry_run=dry_run, output_path=out_path, codec=codec, crf=crf,
                              keep_audio=keep_audio, live_preview=live_preview, max_sections=max_sections, seconds_per_unit=seconds_per_unit,
                              progress_text=_progress_sender(unique_id), preview_sink=make_preview_sink(unique_id, "bs_refine_file"))
        res = run_stream(model, vae, positive, negative, sampler, source, info, params, start_time=start_time, duration=duration,
                         upscale_model=upscale_model, sigmas=sigmas, frames=images, audio=audio)
        out_video = None
        if not dry_run:
            try:
                from comfy_api.latest import InputImpl  # lazy
                out_video = InputImpl.VideoFromFile(res.path)
            except Exception:
                out_video = None
        result = (out_video, res.path, res.report, res.sections)
        if not dry_run and ui_entry is not None:
            return {"ui": {"images": [ui_entry], "animated": (True,)}, "result": result}
        return result

    @staticmethod
    def _output_path(prefix: str, codec: str, width: int, height: int):
        """The output file in ComfyUI's output folder (with its counter) and the UI entry that previews it; a plain path elsewhere."""
        from .stream import CODECS
        ext = CODECS.get(codec, CODECS["h264"])[1]
        try:
            import folder_paths  # lazy: ComfyUI only
            full, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix or "video/BS_refined", folder_paths.get_output_directory(), width, height)
            file = f"{filename}_{counter:05}_.{ext}"
            return os.path.join(full, file), {"filename": file, "subfolder": subfolder, "type": "output"}
        except Exception:
            base = os.path.abspath(prefix or "BS_refined")
            return f"{base}.{ext}", None


class BSSeedVR2Refine:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "SeedVR2 checkpoint from UNETLoader (seedvr2_7b_int8_convrot.safetensors recommended)."}),
            "vae": ("VAE", {"tooltip": "seedvr2_ema_vae_fp16.safetensors."}),
            "sampler": ("SAMPLER", {"tooltip": "KSamplerSelect euler (one step)."}),
            "image": ("IMAGE", {"tooltip": "Frames at the resolution you want to keep. No upscale happens here."}),
            "pre_blur": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 6.0, "step": 0.05, "tooltip": "Gaussian blur (sigma in px) of the frames the MODEL sees. SeedVR2 rebuilds detail far better on a softened base than on compression grain; the right value is per clip (0.6-1.5 typical, 0 = off). The colour fix and the strength blend use the unblurred source."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Blend of the restored frames over the source: 1 = full SeedVR2, 0.5 = half way (a light refine that keeps skin and grain natural)."}),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "1.0 = the trained one-step regime (pure noise + the clip as condition), as the official template. Lower values start from a mix of noise and the source latent and keep more of the source (softer)."}),
            "color_correction": (SEEDVR2_COLOR_MODES, {"default": "wavelet", "tooltip": "Per-window colour / exposure match to the source: wavelet (ours, robust on tiles), lab / adain (core SeedVR2 transfers), none."}),
            "section_frames": ("INT", {"default": 33, "min": 5, "max": 4096, "step": 4, "tooltip": "Frames per temporal section (4n+1). ~33 = SeedVR2's temporal window (30): longer sections add VRAM, not context."}),
            "section_overlap": ("INT", {"default": 4, "min": 0, "max": 64, "tooltip": "Frames shared by consecutive sections: the previous output primes them and they are crossfaded."}),
            "vram_budget_gb": ("FLOAT", {"default": 22.0, "min": 2.0, "max": 200.0, "step": 0.5, "tooltip": "Your card: total VRAM you allow. Windows are the fewest whose activations (core's 0.55 GiB per megapixel x latent frame) fit in budget - reserved. OOM? lower it."}),
            "reserved_gb": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Weights + staging + torch overhead kept out of the activation budget (7B int8 ~ 8 GB -> 10; 3B -> 8.5)."}),
            "min_overlap": ("INT", {"default": 128, "min": 0, "max": 512, "step": 16, "tooltip": "Minimum overlap between spatial windows (px), feathered over its whole width."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print sections, windows, VRAM per step and the ETA without running the model."}),
        }, "optional": {
            "stage_prefix": ("STRING", {"default": "", "tooltip": "If set, every finished section is written to <output>/bs_refine_stages/<prefix>_secNN.safetensors."}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "color_fix_radius": ("INT", {"default": 32, "min": 4, "max": 256}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True, "tooltip": "Empty the card before every VAE encode / decode (the SeedVR2 VAE at 4K needs it)."}),
            "seconds_per_unit": ("FLOAT", {"default": 0.05, "min": 0.001, "max": 10.0, "step": 0.001, "tooltip": "Seconds per megapixel x frame of one SeedVR2 step, for the ETA; the report prints the measured value."}),
            "preview_blur_only": ("BOOLEAN", {"default": False, "tooltip": "ON: run nothing, just output the first preview_frames frames blurred with pre_blur on blur_preview (image passes through untouched). Wire blur_preview to a Preview Image node, tune pre_blur, then switch OFF."}),
            "preview_frames": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Frames shown on blur_preview (always available, also on a full run)."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "STRING", "INT", "INT", "IMAGE")
    RETURN_NAMES = ("image", "report", "sections", "windows", "blur_preview")
    FUNCTION = "refine"
    CATEGORY = CAT_SEEDVR2
    DESCRIPTION = ("SeedVR2 (native ComfyUI model) as a same-resolution clean-up: one Euler step per window, Gaussian pre-blur of the "
                   "model input, spatial windows chosen by a VRAM budget (4K on 24 GB), 4n+1 temporal sections primed with the previous "
                   "output and crossfaded, per-window colour match and a strength blend against the unblurred source.")

    def refine(self, model, vae, sampler, image, pre_blur, strength, denoise, color_correction, section_frames, section_overlap, vram_budget_gb,
               reserved_gb, min_overlap, seed, flush_models_first, dry_run, stage_prefix="", tiled_vae=True, color_fix_radius=32,
               free_vram_before_vae=True, seconds_per_unit=0.05, preview_blur_only=False, preview_frames=1, unique_id=None):
        params = SeedVR2Params(pre_blur=pre_blur, strength=strength, denoise=denoise, color_correction=color_correction, color_fix_radius=color_fix_radius,
                               section_frames=section_frames, section_overlap=section_overlap, vram_budget_gb=vram_budget_gb, reserved_gb=reserved_gb,
                               min_overlap=min_overlap, seed=seed, tiled_vae=tiled_vae, flush_first=flush_models_first,
                               free_vram_before_vae=free_vram_before_vae, dry_run=dry_run, stage_prefix=stage_prefix, seconds_per_unit=seconds_per_unit,
                               progress_text=_progress_sender(unique_id), preview_only=preview_blur_only, preview_frames=preview_frames)
        res = run_seedvr2(model, vae, sampler, image, params)
        preview = res.blur_preview if res.blur_preview is not None else image[:1]
        return (res.frames, res.report, res.sections, res.windows, preview)


class BSSeedVR2RefineFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "SeedVR2 checkpoint from UNETLoader (seedvr2_7b_int8_convrot.safetensors recommended)."}),
            "vae": ("VAE", {"tooltip": "seedvr2_ema_vae_fp16.safetensors."}),
            "sampler": ("SAMPLER", {"tooltip": "KSamplerSelect euler (one step)."}),
            "pre_blur": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 6.0, "step": 0.05, "tooltip": "Gaussian blur (sigma in px) of the frames the MODEL sees; the colour fix and the strength blend use the unblurred source. 0.6-1.5 typical, 0 = off."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Blend of the restored frames over the source: 1 = full SeedVR2, 0.5 = a light refine."}),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "1.0 = the trained one-step regime. Lower values keep more of the source (softer)."}),
            "color_correction": (SEEDVR2_COLOR_MODES, {"default": "wavelet"}),
            "section_frames": ("INT", {"default": 33, "min": 5, "max": 4096, "step": 4, "tooltip": "Frames per section (4n+1). ~33 = SeedVR2's temporal window; longer sections add VRAM, not context."}),
            "section_overlap": ("INT", {"default": 4, "min": 0, "max": 64, "tooltip": "Frames shared by consecutive sections: the previous OUTPUT primes them in the next section's input and the two outputs are crossfaded. Only these frames wait between sections."}),
            "vram_budget_gb": ("FLOAT", {"default": 22.0, "min": 2.0, "max": 200.0, "step": 0.5, "tooltip": "Total VRAM you allow; the fewest spatial windows whose activations fit in budget - reserved are used. OOM? lower it."}),
            "reserved_gb": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Weights + staging + torch overhead kept out of the activation budget (7B int8 -> 10; 3B -> 8.5)."}),
            "min_overlap": ("INT", {"default": 128, "min": 0, "max": 512, "step": 16}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print the source info, the sections, the windows and the ETA without decoding or writing anything."}),
        }, "optional": {
            "video": ("VIDEO", {"tooltip": "The source video: LoadVideo, or the video output of Video Sectioned Refine (from file) (a file on disk; a trimmed VIDEO is honoured). Or give video_path or images."}),
            "video_path": ("STRING", {"default": "", "tooltip": "Full path of the source video file, used when video is not connected."}),
            "images": ("IMAGE", {"tooltip": "The frames themselves instead of a file, handed over section by section; the result still goes to disk as it comes."}),
            "audio": ("AUDIO", {"tooltip": "With images: this soundtrack is encoded into the output file (aac). A file source copies its own audio."}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "color_fix_radius": ("INT", {"default": 32, "min": 4, "max": 256}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True, "tooltip": "Empty the card before every VAE encode / decode (the SeedVR2 VAE at 4K needs it)."}),
            "output_prefix": ("STRING", {"default": "video/BS_seedvr2", "tooltip": "Output file name prefix inside ComfyUI's output folder (a counter is appended). The file is written section by section as the run goes on."}),
            "codec": (CODEC_CHOICES, {"default": "h264", "tooltip": "h264 (libx264) or hevc (libx265), MP4 container, yuv420p."}),
            "crf": ("INT", {"default": 16, "min": 0, "max": 51, "tooltip": "Quality (lower = better, bigger). 16 is visually lossless for most footage; 12 for a master."}),
            "keep_audio": ("BOOLEAN", {"default": True, "tooltip": "Copy the source file's soundtrack into the output untouched, or encode the audio input with images."}),
            "live_preview": (PREVIEW_MODES, {"default": PREVIEW_MODES[0], "tooltip": "Show every restored section on the node while the run goes on. Cancel if it goes wrong: the output file keeps every section written so far."}),
            "max_sections": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "0 = the whole video. n = stop after n sections: a quick test of pre_blur and strength on the first seconds."}),
            "seconds_per_unit": ("FLOAT", {"default": 0.05, "min": 0.001, "max": 10.0, "step": 0.001, "tooltip": "Seconds per megapixel x frame of one SeedVR2 step, for the ETA; the report prints the measured value."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("VIDEO", "STRING", "STRING", "INT")
    RETURN_NAMES = ("video", "path", "report", "sections")
    FUNCTION = "refine"
    CATEGORY = CAT_SEEDVR2
    DESCRIPTION = ("SeedVR2 same-resolution clean-up of a video of ANY length in streaming: the source file (or the frames) is taken one 4n+1 "
                   "section at a time, every section is restored by the one-step recipe of SeedVR2 Refine (pre-blur, spatial windows by the VRAM "
                   "budget, colour match, strength blend), consecutive sections share a few frames primed with the previous output and crossfaded, "
                   "and the result is encoded into the output file as it comes, the soundtrack copied or encoded in.")

    def refine(self, model, vae, sampler, pre_blur, strength, denoise, color_correction, section_frames, section_overlap, vram_budget_gb, reserved_gb,
               min_overlap, seed, flush_models_first, dry_run, video=None, video_path="", images=None, audio=None, tiled_vae=True, color_fix_radius=32,
               free_vram_before_vae=True, output_prefix="video/BS_seedvr2", codec="h264", crf=16, keep_audio=True, live_preview=PREVIEW_MODES[0],
               max_sections=0, seconds_per_unit=0.05, unique_id=None):
        if images is None and video is None and not str(video_path).strip():
            raise ValueError("connect images (frames), a VIDEO (LoadVideo or a from-file refine) or give video_path")
        if images is not None:
            source, start_time, duration = "", 0.0, 0.0
        else:
            source, start_time, duration = video_source_path(video if video is not None else str(video_path).strip())
        out_path, ui_entry = BSVideoSectionedRefineFile._output_path(output_prefix or "video/BS_seedvr2", codec, 0, 0)
        params = SeedVR2StreamParams(pre_blur=pre_blur, strength=strength, denoise=denoise, color_correction=color_correction,
                                     color_fix_radius=color_fix_radius, section_frames=section_frames, section_overlap=section_overlap,
                                     vram_budget_gb=vram_budget_gb, reserved_gb=reserved_gb, min_overlap=min_overlap, seed=seed, tiled_vae=tiled_vae,
                                     flush_first=flush_models_first, free_vram_before_vae=free_vram_before_vae, dry_run=dry_run, output_path=out_path,
                                     codec=codec, crf=crf, keep_audio=keep_audio, live_preview=live_preview, max_sections=max_sections,
                                     seconds_per_unit=seconds_per_unit, progress_text=_progress_sender(unique_id),
                                     preview_sink=make_preview_sink(unique_id, "bs_seedvr2_file"))
        res = run_seedvr2_stream(model, vae, sampler, source, params, start_time=start_time, duration=duration, frames=images, audio=audio)
        out_video = None
        if not dry_run:
            try:
                from comfy_api.latest import InputImpl  # lazy
                out_video = InputImpl.VideoFromFile(res.path)
            except Exception:
                out_video = None
        result = (out_video, res.path, res.report, res.sections)
        if not dry_run and ui_entry is not None:
            return {"ui": {"images": [ui_entry], "animated": (True,)}, "result": result}
        return result


class BSVideoContinueLTX:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "An LTX-2.x / 2.5 checkpoint (dev or distilled)."}),
            "vae": ("VAE", {"tooltip": "The LTX video VAE."}),
            "positive": ("CONDITIONING", {"tooltip": "From LTXVConditioning (or the text encoder directly: the node sets the frame rate itself)."}),
            "negative": ("CONDITIONING",),
            "sampler": ("SAMPLER", {"tooltip": "euler / euler_ancestral (the LTX-2.5 distilled template uses euler_ancestral)."}),
            "width": ("INT", {"default": 1280, "min": 64, "max": MAX_RES, "step": 32}),
            "height": ("INT", {"default": 704, "min": 64, "max": MAX_RES, "step": 32}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0, "step": 1.0, "tooltip": "LTX-2.5 works at 24 fps (LTX-2 at 25). Written into the conditioning's frame_rate and used for total_seconds."}),
            "context": (LTX_CONTEXT_CHOICES, {"default": LTX_CONTEXT_CHOICES[1], "tooltip": "Frames of the clip so far at the start of every pass, LOCKED (whole latent frames: 8m+1). 17 = 3 latent frames."}),
            "context_frames": ("INT", {"default": 17, "min": 1, "max": 1025, "step": 8, "tooltip": "custom context (8m+1)."}),
            "generation_frames": ("INT", {"default": 121, "min": 9, "max": 1025, "step": 8, "tooltip": "Frames of ONE LTX generation (8n+1; 121 = 5 s at 24 fps): the context + the new frames. Longer passes = fewer joins, more VRAM."}),
            "total_seconds": ("FLOAT", {"default": 30.0, "min": 0.5, "max": 3600.0, "step": 0.5, "tooltip": "Length of the OUTPUT, source included. The node plans the passes itself."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "1 for the distilled model, 3-4 for dev."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Pass k uses seed + k * 100000."}),
            "flush_models_first": ("BOOLEAN", {"default": True}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Print the pass plan, the schedule and the ETA without sampling."}),
        }, "optional": {
            "video": ("IMAGE", {"tooltip": "The clip to continue (its last frames become the first pass's context). Leave it unconnected to generate the shot from scratch."}),
            "first_frame": ("IMAGE", {"tooltip": "Without a video: the first frame of the shot (image-to-video for the first pass). Gives the look."}),
            "first_frame_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How hard the first frame is locked (LTXVImgToVideo strength)."}),
            "sigmas": ("SIGMAS", {"tooltip": "The schedule (LTXVScheduler, or the distilled model's sigmas). Without it the node builds the LTXV scheduler schedule from steps / max_shift / base_shift / terminal. With motion_init it is cut at motion_init_sigma."}),
            "steps": ("INT", {"default": 20, "min": 1, "max": 200, "tooltip": "Built-in LTXV scheduler steps (no sigmas connected)."}),
            "max_shift": ("FLOAT", {"default": 2.05, "min": 0.0, "max": 100.0, "step": 0.01}),
            "base_shift": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 100.0, "step": 0.01}),
            "terminal": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 0.99, "step": 0.01}),
            "motion_video": ("IMAGE", {"tooltip": "The motion reference (a previz, any length): with motion_init its frames initialise the NEW frames of every pass, synced to the timeline."}),
            "motion_sync": ("BOOLEAN", {"default": True, "tooltip": "The reference frames that sit on the pass's own output frames (loops when shorter). Off: from motion_start every pass."}),
            "motion_start": ("INT", {"default": 0, "min": 0, "max": 100000}),
            "motion_init": ("BOOLEAN", {"default": True, "tooltip": "Video to video inside the continuation: the new frames start from the motion video's own frames (resized, timeline-synced, optionally blurred / gray) noised to motion_init_sigma, instead of pure noise. The camera move comes from its latent by construction; the prompt (and the first frame) give the look; the context stays locked."}),
            "motion_init_sigma": ("FLOAT", {"default": 0.995, "min": 0.5, "max": 0.9999, "step": 0.0001, "round": 0.0001, "tooltip": "Start sigma of the init: the first step's input is (1 - sigma) x the init + sigma x noise (0.995 keeps 0.5 %, 0.999 keeps 0.1 %). Higher = less of the previz's look, weaker move; lower = firmer move, more previz. LTX's schedule is far less shifted than H3's, so start around 0.99-0.995 and sweep."}),
            "motion_init_blur": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 512.0, "step": 0.5, "tooltip": "Gaussian blur (px of the generation size) of the init frames: masses and move only, no texture or grid. Scale with the resolution (24 at 608x352 ~ 70 at 1344x768 ~ 100 at 1920x1088)."}),
            "motion_init_gray": ("BOOLEAN", {"default": False, "tooltip": "Luminance-only init: no colours to copy either."}),
            "decoded_edge": ("INT", {"default": 0, "min": 0, "max": 1025, "step": 8, "tooltip": "Context frames replaced by the pass's decode (the join then lives inside one decode). 0 = all of the context (recommended)."}),
            "context_flex": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.9, "step": 0.05, "tooltip": "0 = hard lock of the context; > 0 lets it drift a little to meet the new frames."}),
            "tiled_vae": ("BOOLEAN", {"default": True}),
            "free_vram_before_vae": ("BOOLEAN", {"default": True}),
            "stage_prefix": ("STRING", {"default": "", "tooltip": "If set, the clip so far is saved as a stage file after every pass (resume / inspect)."}),
            "live_preview": (PREVIEW_MODES, {"default": PREVIEW_MODES[0], "tooltip": "Show every pass (or the clip so far) as an MP4 on the node while the run goes on."}),
            "seconds_per_unit": ("FLOAT", {"default": 0.05, "min": 0.001, "max": 100.0, "step": 0.001, "tooltip": "Seconds per megapixel x frame x step, for the ETA; the report prints the measured value."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("image", "new_frames", "report", "passes")
    FUNCTION = "extend"
    CATEGORY = CAT_GENERATE
    DESCRIPTION = ("Video Continue for LTX-2.x / 2.5: a long clip in chained passes (8n+1 frames each, the first 8m+1 the LOCKED tail of the clip so "
                   "far, the way LTX's own image-to-video locks frames; every join inside one decode), generated from scratch (prompt + optional "
                   "first frame) or continuing a clip, with the camera move of a previz through the motion init: the new frames of every pass start "
                   "from the previz's frames noised to motion_init_sigma. Video only (no audio stream).")

    @classmethod
    def VALIDATE_INPUTS(cls, context):
        word = str(context).split(":")[0].strip().lower()
        if context in LTX_CONTEXT_PRESETS or any(k.split(":")[0].strip().lower() == word for k in LTX_CONTEXT_PRESETS):
            return True
        return f"context must be one of {LTX_CONTEXT_CHOICES}"

    def extend(self, model, vae, positive, negative, sampler, width, height, fps, context, context_frames, generation_frames, total_seconds, cfg, seed,
               flush_models_first, dry_run, video=None, first_frame=None, first_frame_strength=1.0, sigmas=None, steps=20, max_shift=2.05, base_shift=0.95,
               terminal=0.1, motion_video=None, motion_sync=True, motion_start=0, motion_init=True, motion_init_sigma=0.995, motion_init_blur=0.0,
               motion_init_gray=False, decoded_edge=0, context_flex=0.0, tiled_vae=True, free_vram_before_vae=True, stage_prefix="",
               live_preview=PREVIEW_MODES[0], seconds_per_unit=0.05, unique_id=None):
        info = detect(model, vae, None, "auto")
        sink = make_preview_sink(unique_id, stage_prefix or "bs_continue_ltx")
        params = ExtendLTXParams(width=width, height=height, fps=fps, context=context, context_frames=context_frames, generation_frames=generation_frames,
                                 total_seconds=total_seconds, cfg=cfg, seed=seed, steps=steps, max_shift=max_shift, base_shift=base_shift, terminal=terminal,
                                 first_frame_strength=first_frame_strength, decoded_edge=decoded_edge, context_flex=context_flex, tiled_vae=tiled_vae,
                                 flush_first=flush_models_first, free_vram_before_vae=free_vram_before_vae, dry_run=dry_run, stage_prefix=stage_prefix,
                                 live_preview=live_preview, seconds_per_unit=seconds_per_unit, motion_sync=motion_sync, motion_start=motion_start,
                                 motion_init=motion_init, motion_init_sigma=motion_init_sigma, motion_init_blur=motion_init_blur,
                                 motion_init_gray=motion_init_gray, progress_text=_progress_sender(unique_id), preview_sink=sink)
        res = run_extend_ltx(model, vae, positive, negative, sampler, video, info, params, sigmas=sigmas, first_frame=first_frame, motion_video=motion_video)
        result = (res.frames, res.new_frames, res.report, res.passes)
        if sink.entries:
            return {"ui": {"images": list(sink.entries), "animated": (True,)}, "result": result}
        return result


class BSVideoLatentUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "Clean video latent (plain 5D or H3 / LTX-2 audio-video latent: only the video stream is resized, audio and noise mask are kept)."}),
            "scale_by": ("FLOAT", {"default": 1.9, "min": 0.25, "max": 8.0, "step": 0.05, "tooltip": "Factor on the pixel size; the result is snapped to the model alignment (32 px on H3 / LTX), so the latent is never odd. Ignored when width and height are set."}),
            "upscale_method": (LATENT_METHODS, {"default": "vae_roundtrip", "tooltip": _LATENT_METHOD_TIP}),
            "model_family": (FAMILY_CHOICES, {"default": "auto", "tooltip": _FAMILY_TIP}),
        }, "optional": {
            "width": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "Exact target width in pixels (0 = use scale_by). Snapped to the alignment."}),
            "height": ("INT", {"default": 0, "min": 0, "max": MAX_RES, "step": 16, "tooltip": "Exact target height in pixels (0 = use scale_by)."}),
            "model": ("MODEL", {"tooltip": "Optional, improves family / geometry detection."}),
            "vae": ("VAE", {"tooltip": "Needed for vae_roundtrip; otherwise only reads the exact spatial compression."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "info")
    FUNCTION = "upscale"
    CATEGORY = CAT_ADVANCED
    DESCRIPTION = ("Resizes a clean video latent (vae_roundtrip by default, or in latent space with bislerp / nearest-exact), audio-video aware and snapped to the model "
                   "geometry. Feed the result to a sampler on a Tiled Video Model Patch (MultiDiffusion) with start_sigma ~0.5. Pair it with "
                   "Video Conditioning Upscale when the conditioning carries keyframes / references / concat latents.")

    def upscale(self, latent, scale_by, upscale_method, model_family, width=0, height=0, model=None, vae=None):
        info = detect(model, vae, latent, model_family)
        out, desc = upscale_video_latent(latent, info, scale_by, upscale_method, width, height, vae=vae)
        log.info("[BS Video Latent Upscale] %s | %s", desc, info.describe())
        return (out, desc)


class BSVideoConditioningUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "source_latent": ("LATENT", {"tooltip": "The pass-1 latent (grid the conditioning was built for)."}),
            "target_latent": ("LATENT", {"tooltip": "The upscaled latent (grid to move the conditioning to)."}),
            "upscale_method": (LATENT_METHODS, {"default": "bislerp", "tooltip": "Interpolator for the conditioning latents (vae_roundtrip maps to bislerp here)."}),
            "rescale_refs": ("BOOLEAN", {"default": True, "tooltip": "H3: also scale minimax_refs reference latents by the same factor so their size relative to the canvas is preserved (keyframes are always moved to the target grid)."}),
            "model_family": (FAMILY_CHOICES, {"default": "auto", "tooltip": _FAMILY_TIP}),
        }, "optional": {"model": ("MODEL",), "vae": ("VAE",)}}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "upscale"
    CATEGORY = CAT_ADVANCED
    DESCRIPTION = ("Moves clip-level conditioning to an upscaled latent grid: H3 keyframe latents (must share the target grid) and "
                   "references; LTX guide frames are stripped. Grids are read from the two latents, nothing to sync by hand.")

    def upscale(self, positive, negative, source_latent, target_latent, upscale_method, rescale_refs, model_family, model=None, vae=None):
        info = detect(model, vae, target_latent, model_family)
        pos = upscale_conditioning_for_latents(positive, info, source_latent, target_latent, upscale_method, rescale_refs)
        neg = upscale_conditioning_for_latents(negative, info, source_latent, target_latent, upscale_method, rescale_refs)
        return (pos, neg)


class BSVideoModelDetect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "model_family": (FAMILY_CHOICES, {"default": "auto"})},
                "optional": {"vae": ("VAE",), "latent": ("LATENT",), "image": ("IMAGE",)}}

    RETURN_TYPES = (INFO_T, "STRING")
    RETURN_NAMES = ("info", "description")
    FUNCTION = "detect"
    CATEGORY = CAT_ADVANCED
    OUTPUT_NODE = True
    DESCRIPTION = "Shows which video model family was detected and the geometry the tiled nodes will use (alignment, frame grid, sampling type, sigma shift)."

    def detect(self, model, model_family="auto", vae=None, latent=None, image=None):
        info = detect(model, vae, latent, model_family)
        frames = None
        if image is not None:
            frames = int(image.shape[0])
        elif latent is not None:
            from .frame_grid import frames_for_latent_t
            frames = frames_for_latent_t(int(streams(latent["samples"])[0].shape[2]), info.family, info.temporal)
        text = describe_info(info, frames)
        log.info("[BS Video Model Detect]\n%s", text)
        return {"ui": {"text": [text]}, "result": (info, text)}


class BSVideoTileSplitImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "tile_width": ("INT", {"default": 768, "min": 64, "max": MAX_RES, "step": 16}),
            "tile_height": ("INT", {"default": 768, "min": 64, "max": MAX_RES, "step": 16}),
            "tile_overlap": ("INT", {"default": 96, "min": 0, "max": 2048, "step": 16}),
            "mask_blur": ("INT", {"default": 32, "min": 0, "max": 512}),
            "align": ("INT", {"default": 32, "min": 1, "max": 256, "tooltip": "Pixel multiple for tile edges (32 for H3 / LTX). The canvas is padded up to it."}),
        }}

    RETURN_TYPES = ("IMAGE", PLAN_T)
    RETURN_NAMES = ("tiles", "plan")
    FUNCTION = "split"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search
    DESCRIPTION = "Splits a clip [T,H,W,C] into overlapping tiles stacked along the batch (tile 0 frames, tile 1 frames, ...)."

    def split(self, image, tile_width, tile_height, tile_overlap, mask_blur, align):
        stack, plan = split_frames(image.to(torch.float32), tile_width, tile_height, tile_overlap, align, mask_blur)
        log.info("[BS Video Tile Split] %s", plan.summary())
        return (stack, plan)


class BSVideoTileMergeImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tiles": ("IMAGE",), "plan": (PLAN_T,)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "merge"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search

    def merge(self, tiles, plan):
        return (merge_frames(tiles, plan),)


def _geometry(model, vae, latent, model_family):
    if model is None and vae is None and model_family == "auto":
        log.warning("[BS Video Tiled Refine] no model / vae connected and model_family=auto: geometry guessed from the latent channels")
    return detect(model, vae, latent, model_family)


class BSVideoTileSplitLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "tile_width": ("INT", {"default": 768, "min": 64, "max": MAX_RES, "step": 16, "tooltip": "In pixels; converted with the model's spatial compression."}),
            "tile_height": ("INT", {"default": 768, "min": 64, "max": MAX_RES, "step": 16}),
            "tile_overlap": ("INT", {"default": 96, "min": 0, "max": 2048, "step": 16}),
            "mask_blur": ("INT", {"default": 32, "min": 0, "max": 512}),
            "model_family": (FAMILY_CHOICES, {"default": "auto"}),
        }, "optional": {"model": ("MODEL",), "vae": ("VAE",)}}

    RETURN_TYPES = ("LATENT", PLAN_T)
    RETURN_NAMES = ("tiles", "plan")
    FUNCTION = "split"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search
    DESCRIPTION = "Splits a video latent into overlapping spatial tiles stacked along the batch. H3 AV latents: video only, audio carried in the plan."

    def split(self, latent, tile_width, tile_height, tile_overlap, mask_blur, model_family, model=None, vae=None):
        info = _geometry(model, vae, latent, model_family)
        stack, plan = split_video_latent(latent, info, tile_width, tile_height, tile_overlap, mask_blur)
        log.info("[BS Video Tile Split] %s", plan.summary())
        return (stack, plan)


class BSVideoTileMergeLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tiles": ("LATENT",), "plan": (PLAN_T,)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "merge"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search

    def merge(self, tiles, plan):
        return (merge_video_latent(tiles, plan),)


class BSVideoTemporalChunkSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "chunk_frames": ("INT", {"default": 73, "min": 1, "max": 4096, "tooltip": "Chunk length in pixel frames, snapped down to the model grid (H3 17k+5, LTX 8n+1)."}),
            "overlap_frames": ("INT", {"default": 22, "min": 0, "max": 1024, "tooltip": "Shared frames between chunks, snapped to a valid clip length so chunks start on latent block boundaries."}),
            "model_family": (FAMILY_CHOICES, {"default": "auto"}),
        }, "optional": {"model": ("MODEL",), "vae": ("VAE",)}}

    RETURN_TYPES = ("LATENT", TPLAN_T)
    RETURN_NAMES = ("chunks", "plan")
    FUNCTION = "split"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search
    DESCRIPTION = "Splits a video latent into overlapping temporal chunks (stacked along the batch). H3 AV latents: video only, audio carried in the plan."

    def split(self, latent, chunk_frames, overlap_frames, model_family, model=None, vae=None):
        info = _geometry(model, vae, latent, model_family)
        stack, plan = split_temporal_latent(latent, info, chunk_frames, overlap_frames)
        log.info("[BS Video Temporal Chunk Split] %d chunks: %s", len(plan.chunks), [(c.start, c.end, c.overlap_prev) for c in plan.chunks])
        return (stack, plan)


class BSVideoTemporalChunkMerge:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"chunks": ("LATENT",), "plan": (TPLAN_T,)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "merge"
    CATEGORY = CAT_ADVANCED
    DEPRECATED = True   # kept so saved graphs still load; hidden from the node search

    def merge(self, chunks, plan):
        return (merge_temporal_latent(chunks, plan),)


NODE_CLASS_MAPPINGS = {
    "BSVideoRefinePhase": BSVideoRefinePhase,
    "BSVideoSectionedRefine": BSVideoSectionedRefine,
    "BSVideoSectionedRefineFile": BSVideoSectionedRefineFile,
    "BSVideoBridge": BSVideoBridge,
    "BSVideoBridgeRefs": BSVideoBridgeRefs,
    "BSVideoContinue": BSVideoContinue,
    "BSVideoContinueLTX": BSVideoContinueLTX,
    "BSH3ReferenceSet": BSH3ReferenceSet,
    "BSH3ConditioningSet": BSH3ConditioningSet,
    "BSSeedVR2Refine": BSSeedVR2Refine,
    "BSSeedVR2RefineFile": BSSeedVR2RefineFile,
    "BSVideoRefineStageSave": BSVideoRefineStageSave,
    "BSVideoRefineStageLoad": BSVideoRefineStageLoad,
    "BSVideoTiledRefine": BSVideoTiledRefine,
    "BSTiledVideoSampler": BSTiledVideoSampler,
    "BSTiledVideoModelPatch": BSTiledVideoModelPatch,
    "BSVideoLatentUpscale": BSVideoLatentUpscale,
    "BSVideoConditioningUpscale": BSVideoConditioningUpscale,
    "BSVideoModelDetect": BSVideoModelDetect,
    "BSVideoTileSplitImage": BSVideoTileSplitImage,
    "BSVideoTileMergeImage": BSVideoTileMergeImage,
    "BSVideoTileSplitLatent": BSVideoTileSplitLatent,
    "BSVideoTileMergeLatent": BSVideoTileMergeLatent,
    "BSVideoTemporalChunkSplit": BSVideoTemporalChunkSplit,
    "BSVideoTemporalChunkMerge": BSVideoTemporalChunkMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSVideoRefinePhase": "BS Video Refine Phase (one model, frames -> target size)",
    "BSVideoSectionedRefine": "BS Video Sectioned Refine (long clips, joint windows, locked overlap)",
    "BSVideoSectionedRefineFile": "BS Video Sectioned Refine (from file: any length, streamed to disk)",
    "BSVideoBridge": "BS Video Bridge (H3 ref2va: generate the frames that join two clips)",
    "BSVideoBridgeRefs": "BS Video Bridge Reference Frames (A last / B first / short reference clips)",
    "BSVideoContinue": "BS Video Continue (H3 ref2va: extend a clip seamlessly to a duration, pass after pass)",
    "BSVideoContinueLTX": "BS Video Continue LTX (LTX-2.x / 2.5: long clip in passes, the camera move of a previz)",
    "BSH3ReferenceSet": "BS Video Continue Reference Set (images / videos / audios for one pass, chainable)",
    "BSH3ConditioningSet": "BS Video Continue Conditioning Set (a Reference to Video conditioning as one set, chainable)",
    "BSSeedVR2Refine": "BS SeedVR2 Refine (same resolution, pre-blur, windows + sections)",
    "BSSeedVR2RefineFile": "BS SeedVR2 Refine (from file: any length, streamed to disk)",
    "BSVideoRefineStageSave": "BS Video Refine Stage Save (to disk, run stages as separate prompts)",
    "BSVideoRefineStageLoad": "BS Video Refine Stage Load (from disk)",
    "BSVideoTiledRefine": "BS Video Tiled Refine (pixel)",
    "BSTiledVideoSampler": "BS Tiled Video Sampler (MultiDiffusion)",
    "BSTiledVideoModelPatch": "BS Tiled Video Model Patch (MultiDiffusion)",
    "BSVideoLatentUpscale": "BS Video Latent Upscale (AV aware)",
    "BSVideoConditioningUpscale": "BS Video Conditioning Upscale",
    "BSVideoModelDetect": "BS Video Model Detect",
    "BSVideoTileSplitImage": "BS Video Tile Split (image)",
    "BSVideoTileMergeImage": "BS Video Tile Merge (image)",
    "BSVideoTileSplitLatent": "BS Video Tile Split (latent)",
    "BSVideoTileMergeLatent": "BS Video Tile Merge (latent)",
    "BSVideoTemporalChunkSplit": "BS Video Temporal Chunk Split",
    "BSVideoTemporalChunkMerge": "BS Video Temporal Chunk Merge",
}
