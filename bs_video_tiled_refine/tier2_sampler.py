# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Tier 2: "Tiled Video Sampler (MultiDiffusion)" - per-step fusion of spatial (+ temporal) windows.

Instead of sampling tiles independently (Tier 1), the WHOLE latent follows one denoising trajectory:
at every sampler step the model is evaluated on overlapping windows of the 5D latent and the window
predictions are averaged with pyramid / gaussian / linear weights before the step continues
(MultiDiffusion, arXiv:2302.08113; Mixture of Diffusers, arXiv:2302.02412). All windows share the one
global noise field, so seams and flicker vanish; VRAM is bounded by the window size.

Integration: the handler plugs into the sampler's native `model_options["context_handler"]` slot
(`comfy/samplers.py::calc_cond_batch` -> `handler.execute(...)`), the same mechanism ComfyUI core uses
for temporal context windows, so cond / uncond batching, hooks and wrappers keep working. Per window the
conditioning is cloned and every spatially aligned cond tensor (concat latents, LTX denoise masks,
MiniMax H3 keyframe latents inside `minimax_payload`) is cropped to the window.

MiniMax H3: the sampler hands the handler the PACKED audio-video latent; it is unpacked with the
`latent_shapes` cond, the video stream is windowed, and with TEMPORAL windows the audio stream is sliced to the
same time span (the packed layout needs a coherent audio length for the window); with spatial-only windows the
audio rides whole through every
window (its predictions are averaged), and `latent_shapes` is patched per window. Temporal windows are
disabled for H3 (its latent is block structured, 5 tokens per 17 frames).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .adapters import VideoModelInfo, detect, resize_crop_latent
from .families import Family
from .frame_grid import frames_for_latent_t, h3_audio_range, h3_frames_covered_by_tokens
from .grid import compute_grid, snap_up
from .weights import FUSE_METHODS, window_weights

log = logging.getLogger("BS_Video_Tiled_Refine")


@dataclass(frozen=True)
class Window:
    t0: int
    t1: int
    y0: int
    y1: int
    x0: int
    x1: int
    row: int
    col: int
    tix: int
    first_t: bool
    last_t: bool

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.t1 - self.t0, self.y1 - self.y0, self.x1 - self.x0

    def sl(self):
        return (slice(None), slice(None), slice(self.t0, self.t1), slice(self.y0, self.y1), slice(self.x0, self.x1))


def _t_positions(length: int, tile: int, overlap: int) -> list[int]:
    if tile <= 0 or tile >= length:
        return [0]
    stride = max(1, tile - overlap)
    pos, p = [], 0
    while True:
        if p + tile >= length:
            p = length - tile
            if not pos or p != pos[-1]:
                pos.append(p)
            break
        pos.append(p)
        p += stride
    return pos


def plan_windows(T: int, H: int, W: int, tile_h: int, tile_w: int, overlap: int, patch: int,
                 temporal_tile: int = 0, temporal_overlap: int = 0) -> tuple[list[Window], int, int]:
    """Windows over a [T,H,W] latent grid. Spatial sizes are in latent cells aligned to the DiT patch.
    Odd latent edges (the DiTs pad them internally) are covered by clamping the last window to the true
    size, so the grid is laid out on the patch-rounded-up canvas."""
    grid = compute_grid(snap_up(W, patch), snap_up(H, patch), tile_w, tile_h, overlap, 0, patch)
    tpos = _t_positions(T, temporal_tile, temporal_overlap) if temporal_tile > 0 else [0]
    tlen = T if temporal_tile <= 0 or temporal_tile >= T else temporal_tile
    wins: list[Window] = []
    for ti, t0 in enumerate(tpos):
        for tile in grid.tiles:
            wins.append(Window(t0, min(T, t0 + tlen), tile.y0, min(H, tile.y1), tile.x0, min(W, tile.x1), tile.row, tile.col, ti,
                               ti == 0, ti == len(tpos) - 1))
    return wins, grid.rows, grid.cols


class SpatialTileContextHandler:
    """ContextHandlerABC-compatible handler (duck typed so it imports without ComfyUI)."""

    def __init__(self, info: VideoModelInfo, tile_w: int, tile_h: int, overlap: int, temporal_tile: int = 0,
                 temporal_overlap: int = 0, fuse_method: str = "pyramid", cond_hook: Optional[Callable] = None):
        if fuse_method not in FUSE_METHODS:
            raise ValueError(f"fuse_method must be one of {FUSE_METHODS}")
        self.info = info
        self.patch = max(1, int(info.patch_hw))
        self.tile_w = max(self.patch, int(tile_w))
        self.tile_h = max(self.patch, int(tile_h))
        self.overlap = max(0, int(overlap))
        self.temporal_tile = max(0, int(temporal_tile))
        self.temporal_overlap = max(0, int(temporal_overlap))
        self.fuse_method = fuse_method
        self.cond_hook = cond_hook
        self._layout_cache: dict = {}
        self._announced = False

    # ------------------------------------------------------------------ latent (un)packing
    @staticmethod
    def _latent_shapes(conds) -> Optional[list]:
        for cond_list in conds:
            if cond_list is None:
                continue
            for d in cond_list:
                mc = d.get("model_conds", {})
                if "latent_shapes" in mc:
                    return mc["latent_shapes"].cond
        return None

    def _unpack(self, x_in: torch.Tensor, shapes) -> list[torch.Tensor]:
        if shapes is not None and len(shapes) > 1:
            import comfy.utils
            return list(comfy.utils.unpack_latents(x_in, shapes))
        return [x_in]

    @staticmethod
    def _pack(parts: list[torch.Tensor]):
        if len(parts) == 1:
            return parts[0], [parts[0].shape]
        import comfy.utils
        return comfy.utils.pack_latents(parts)

    def _video_shape(self, conds, x_in: torch.Tensor) -> tuple[int, int, int]:
        v = self._unpack(x_in, self._latent_shapes(conds))[0]
        return int(v.shape[2]), int(v.shape[3]), int(v.shape[4])

    # ------------------------------------------------------------------ ContextHandlerABC API
    def should_use_context(self, model, conds, x_in, timestep, model_options) -> bool:
        T, H, W = self._video_shape(conds, x_in)
        need = H > self.tile_h or W > self.tile_w or (self.temporal_tile > 0 and T > self.temporal_tile)
        if not self._announced:
            self._announced = True
            if need:
                wins, rows, cols = plan_windows(T, H, W, self.tile_h, self.tile_w, self.overlap, self.patch, self.temporal_tile, self.temporal_overlap)
                log.info("[BS Tiled Video Sampler] latent %dx%dx%d (T,H,W): %d windows (%dx%d spatial x %d temporal), tile %dx%d overlap %d, fuse=%s",
                         T, H, W, len(wins), cols, rows, len(wins) // max(1, rows * cols), self.tile_w, self.tile_h, self.overlap, self.fuse_method)
            else:
                log.info("[BS Tiled Video Sampler] latent %dx%dx%d fits in one window: tiling disabled", T, H, W)
        return need

    def get_resized_cond(self, cond_in, x_in, window, device=None):
        return self._resize_cond(cond_in, window, None, None, None)

    def execute(self, calc_cond_batch, model, conds, x_in, timestep, model_options):
        shapes = self._latent_shapes(conds)
        parts = self._unpack(x_in, shapes)
        multimodal = len(parts) > 1
        video = parts[0]
        others = parts[1:]
        T, H, W = int(video.shape[2]), int(video.shape[3]), int(video.shape[4])
        wins, rows, cols = plan_windows(T, H, W, self.tile_h, self.tile_w, self.overlap, self.patch, self.temporal_tile, self.temporal_overlap)
        n_t = len(wins) // max(1, rows * cols)

        acc = [torch.zeros_like(video) for _ in conds]
        wsum = torch.zeros((1, 1, T, H, W), device=video.device, dtype=video.dtype)
        acc_others = [[torch.zeros_like(o) for o in others] for _ in conds]
        n_calls = 0

        audio_counts = [torch.zeros(int(o.shape[-1]), device=o.device, dtype=o.dtype) if self._slices_audio(n_t, oi) else None
                        for oi, o in enumerate(others)]
        for w in wins:
            try:
                import comfy.model_management
                comfy.model_management.throw_exception_if_processing_interrupted()
            except ImportError:
                pass
            sub_v = video[w.sl()]
            sub_others, a_range = self._window_others(others, w, T, n_t)
            sub_x, sub_shapes = self._pack([sub_v] + sub_others)
            audio_len = int(others[0].shape[-1]) if others else None
            sub_conds = [self._resize_cond(c, w, (T, H, W), sub_shapes if multimodal else None, conds, a_range, audio_len) for c in conds]
            outs = calc_cond_batch(model, sub_conds, sub_x, timestep, model_options)
            weight = window_weights(w.shape, self.fuse_method,
                                    overlaps=(self.temporal_overlap if n_t > 1 else 0, self.overlap, self.overlap),
                                    has_prev=(not w.first_t, w.row > 0, w.col > 0),
                                    has_next=(not w.last_t, w.row < rows - 1, w.col < cols - 1),
                                    device=video.device, dtype=video.dtype)
            for ci, o in enumerate(outs):
                o_parts = self._unpack(o, sub_shapes) if multimodal else [o]
                acc[ci][w.sl()] += o_parts[0] * weight
                for oi, op in enumerate(o_parts[1:]):
                    if a_range is not None and oi == 0:
                        acc_others[ci][oi][..., a_range[0]:a_range[1]] += op
                    else:
                        acc_others[ci][oi] += op
            if a_range is not None and audio_counts[0] is not None:
                audio_counts[0][a_range[0]:a_range[1]] += 1
            wsum[w.sl()] += weight
            n_calls += 1

        wsum = wsum.clamp(min=1e-8)
        result = []
        for ci in range(len(conds)):
            others_out = []
            for oi, a in enumerate(acc_others[ci]):
                cnt = audio_counts[oi] if oi < len(audio_counts) else None
                others_out.append(a / cnt.clamp(min=1).view(*([1] * (a.ndim - 1)), -1) if cnt is not None else a / float(max(1, n_calls)))
            fused = [acc[ci] / wsum] + others_out
            packed, _ = self._pack(fused)
            result.append(packed)
        return result

    def _slices_audio(self, n_t: int, other_index: int) -> bool:
        """The H3 audio stream (the first extra latent) is sliced in time when temporal windows are in use."""
        return n_t > 1 and other_index == 0 and self.info.family == Family.H3

    def window_frames(self, w: Window) -> tuple[int, int]:
        """Pixel-frame span of a temporal window. H3 tokens cover 1, 4, 4, 4, 4 frames in turn, so the frame a token starts at
        is the cumulative sum, NOT the clip formula 17k+5 (which only holds for whole clips, t = 5k+2)."""
        if self.info.family == Family.H3:
            return h3_frames_covered_by_tokens(int(w.t0)), h3_frames_covered_by_tokens(int(w.t1))
        f0 = frames_for_latent_t(int(w.t0), self.info.family, self.info.temporal) if w.t0 > 0 else 0
        return f0, frames_for_latent_t(int(w.t1), self.info.family, self.info.temporal)

    def _window_others(self, others: list, w: Window, T: int, n_t: int):
        """(streams for this window, audio range) - the audio is sliced to the window's time span."""
        if not others or not self._slices_audio(n_t, 0):
            return list(others), None
        a_full = others[0]
        f0, f1 = self.window_frames(w)
        a0, a1 = h3_audio_range(f0, f1)
        a1 = min(int(a1), int(a_full.shape[-1]))
        a0 = max(0, min(int(a0), a1 - 1))
        if a1 - a0 < 1:
            return list(others), None
        return [a_full[..., a0:a1]] + list(others[1:]), (a0, a1)

    # ------------------------------------------------------------------ cond cropping
    def _crop_tensor(self, t: torch.Tensor, w: Window, full: tuple[int, int, int]) -> Optional[torch.Tensor]:
        T, H, W = full
        if t.ndim == 5 and t.shape[-2] == H and t.shape[-1] == W:
            tt = t[:, :, w.t0:w.t1] if t.shape[2] == T and (w.t1 - w.t0) != T else t
            return tt[:, :, :, w.y0:w.y1, w.x0:w.x1]
        if t.ndim == 4 and t.shape[-2] == H and t.shape[-1] == W:
            return t[:, :, w.y0:w.y1, w.x0:w.x1]
        return None

    def _fit_keyframe(self, lat: torch.Tensor, w: Window, full: tuple[int, int, int]) -> torch.Tensor:
        """H3 keyframe latents must share the target grid: crop when they already do, otherwise resize them
        onto it first (keyframes left on the pass-1 grid by a plain latent upscale) and then crop."""
        c = self._crop_tensor(lat, w, full)
        if c is not None:
            return c
        if lat.ndim == 5:
            return resize_crop_latent(lat, full[1], full[2], (w.y0, w.y1, w.x0, w.x1))
        return lat

    def _crop_payload(self, payload: dict, w: Window, full: tuple[int, int, int], text_len: Optional[int], audio_t: Optional[int]) -> dict:
        """MiniMax H3 payload: crop keyframe latents to the window and rebuild the packed layout."""
        p = dict(payload)
        kfs = p.get("keyframes", None)
        if kfs:
            f0, f1 = self.window_frames(w) if (w.t1 - w.t0) != full[0] else (0, 10 ** 9)
            new_kfs = []
            for kf in kfs:
                idx = int(kf.get("resolved_frame_index", 0))
                if not (f0 <= idx < f1):
                    continue                      # this keyframe is outside the window's time span
                nk = dict(kf)
                nk["resolved_frame_index"] = idx - f0
                lat = kf.get("latent", None)
                if isinstance(lat, torch.Tensor):
                    nk["latent"] = self._fit_keyframe(lat, w, full)
                new_kfs.append(nk)
            p["keyframes"] = new_kfs
            # same order as model_base.MiniMaxH3.extra_conds: keyframe latents first, then reference latents (untouched)
            p["cond_video_latents"] = ([kf["latent"] for kf in new_kfs if kf.get("latent") is not None]
                                       + [r["latent"] for r in (p.get("refs") or []) if "latent" in r])
        p.pop("layout", None)
        if text_len is not None and audio_t is not None:
            key = (text_len, w.t1 - w.t0, w.y1 - w.y0, w.x1 - w.x0, audio_t, id(payload))
            layout = self._layout_cache.get(key)
            if layout is None:
                try:
                    from comfy.ldm.minimax.model import PackedLayout
                    t, h, ww = w.t1 - w.t0, w.y1 - w.y0, w.x1 - w.x0
                    layout = PackedLayout(text_len, t, (h + 1) // 2 * 2, (ww + 1) // 2 * 2, audio_t,
                                          keyframes=p.get("keyframes"), refs=p.get("refs"))
                    self._layout_cache[key] = layout
                except Exception as exc:  # the model rebuilds it itself when the signature mismatches
                    log.debug("[BS Tiled Video Sampler] layout not prebuilt: %s", exc)
                    layout = None
            if layout is not None:
                p["layout"] = layout
        return p

    def _resize_cond(self, cond_in, w: Window, full, sub_shapes, all_conds, audio_range=None, audio_len=None):
        if cond_in is None:
            return None
        out = []
        for d in cond_in:
            if "control" in d and d["control"] is not None:
                raise ValueError("Tiled Video Sampler: ControlNet conditioning is not supported in tiled (MultiDiffusion) mode; use Tier 1 or remove the ControlNet")
            nd = dict(d)
            mc = dict(d.get("model_conds", {}))
            text_len = None
            if "c_crossattn" in mc and hasattr(mc["c_crossattn"], "cond") and torch.is_tensor(mc["c_crossattn"].cond):
                text_len = int(mc["c_crossattn"].cond.shape[1])
            audio_t = None
            if sub_shapes is not None and len(sub_shapes) > 1:
                audio_t = int(sub_shapes[1][-1])
            for key, cv in list(mc.items()):
                if key == "latent_shapes" and sub_shapes is not None:
                    mc[key] = cv._copy_with(list(sub_shapes))
                elif key == "minimax_payload" and isinstance(getattr(cv, "cond", None), dict) and full is not None:
                    mc[key] = cv._copy_with(self._crop_payload(cv.cond, w, full, text_len, audio_t))
                elif full is not None and hasattr(cv, "cond") and torch.is_tensor(cv.cond) and key != "c_crossattn":
                    t = cv.cond
                    # audio-side conds (H3's audio_denoise_mask is [B,1,2,T_a]) follow the window's audio slice, not the
                    # video grid: the model multiplies its audio output by this mask, so a full-length one crashes
                    if audio_range is not None and audio_len and t.ndim <= 4 and int(t.shape[-1]) == int(audio_len):
                        mc[key] = cv._copy_with(t[..., audio_range[0]:audio_range[1]].contiguous())
                        continue
                    c = self._crop_tensor(t, w, full)
                    if c is not None:
                        mc[key] = cv._copy_with(c)
            nd["model_conds"] = mc
            if self.cond_hook is not None:
                nd = self.cond_hook(nd, w)
            out.append(nd)
        return out


# ---------------------------------------------------------------------- model patching
def _prepare_sampling_wrapper_factory(handler: SpatialTileContextHandler):
    def wrapper(executor, model, noise_shape, conds, *args, **kwargs):
        # budget VRAM for one window, like core context windows do (packed AV latents are left as is)
        shape = list(noise_shape)
        if len(shape) == 5:
            shape[-1] = min(shape[-1], handler.tile_w)
            shape[-2] = min(shape[-2], handler.tile_h)
            if handler.temporal_tile > 0:
                shape[2] = min(shape[2], handler.temporal_tile)
        return executor(model, shape, conds, *args, **kwargs)
    return wrapper


def patch_model_with_tiling(model, info: VideoModelInfo, tile_w: int, tile_h: int, overlap: int, temporal_tile: int,
                            temporal_overlap: int, fuse_method: str):
    """Clone the model and install the tiled context handler (+ VRAM estimation wrapper)."""
    m = model.clone()
    handler = SpatialTileContextHandler(info, tile_w, tile_h, overlap, temporal_tile, temporal_overlap, fuse_method)
    m.model_options["context_handler"] = handler
    try:
        import comfy.patcher_extension
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "BSVideoTiledRefine_prepare_sampling",
                               _prepare_sampling_wrapper_factory(handler))
    except Exception as exc:
        log.debug("[BS Tiled Video Sampler] prepare_sampling wrapper not installed: %s", exc)
    return m, handler


def latent_tile_units(px: int, info: VideoModelInfo) -> int:
    """Convert a pixel size to latent cells, rounded to the DiT patch."""
    cells = max(1, int(round(px / max(1, info.spatial))))
    p = max(1, info.patch_hw)
    return max(p, (cells // p) * p)
