# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Minimal stand-ins for the ComfyUI internals the package touches, so the whole pipeline can run on CPU
without a ComfyUI checkout. Behaviours mirror comfy master where it matters (NestedTensor, pack / unpack,
prepare_noise, the CFGGuider.sample contract)."""
from __future__ import annotations

import math
import sys
import types
from typing import Optional

import torch

# ----------------------------------------------------------------------------- comfy.nested_tensor
class NestedTensor:
    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True

    def unbind(self):
        return self.tensors

    @property
    def shape(self):
        return self.tensors[0].shape

    @property
    def device(self):
        return self.tensors[0].device

    @property
    def dtype(self):
        return self.tensors[0].dtype

    def to(self, *a, **k):
        return NestedTensor([t.to(*a, **k) for t in self.tensors])

    def clone(self):
        return NestedTensor([t.clone() for t in self.tensors])


# ----------------------------------------------------------------------------- comfy.utils
def pack_latents(latents):
    latent_shapes, tensors = [], []
    for tensor in latents:
        latent_shapes.append(tensor.shape)
        tensors.append(tensor.reshape(tensor.shape[0], 1, -1))
    return torch.cat(tensors, dim=-1), latent_shapes


def unpack_latents(combined_latent, latent_shapes):
    if len(latent_shapes) > 1:
        out = []
        for shape in latent_shapes:
            cut = math.prod(shape[1:])
            tens = combined_latent[:, :, :cut]
            combined_latent = combined_latent[:, :, cut:]
            out.append(tens.reshape([tens.shape[0]] + list(shape)[1:]))
        return out
    return [combined_latent]


def common_upscale(samples, width, height, upscale_method, crop):
    mode = {"nearest-exact": "nearest-exact", "bilinear": "bilinear", "area": "area"}.get(upscale_method, "bicubic")
    if mode in ("bilinear", "bicubic"):
        return torch.nn.functional.interpolate(samples, size=(height, width), mode=mode, align_corners=False)
    return torch.nn.functional.interpolate(samples, size=(height, width), mode=mode)


class ProgressBar:
    instances = []

    def __init__(self, total, node_id=None):
        self.total, self.current = total, 0
        ProgressBar.instances.append(self)

    def update_absolute(self, value, total=None, preview=None):
        if total is not None:
            self.total = total
        self.current = value


def repeat_to_batch_size(tensor, batch_size, dim=0):
    if tensor.shape[dim] > batch_size:
        return tensor.narrow(dim, 0, batch_size)
    if tensor.shape[dim] < batch_size:
        return tensor.repeat(dim * [1] + [math.ceil(batch_size / tensor.shape[dim])] + [1] * (len(tensor.shape) - 1 - dim)).narrow(dim, 0, batch_size)
    return tensor


# ----------------------------------------------------------------------------- comfy.sample
def prepare_noise(latent_image, seed, noise_inds=None):
    g = torch.manual_seed(seed)
    if getattr(latent_image, "is_nested", False):
        return NestedTensor([torch.randn(t.size(), dtype=torch.float32, generator=g) for t in latent_image.unbind()])
    return torch.randn(latent_image.size(), dtype=torch.float32, generator=g)


# ----------------------------------------------------------------------------- comfy.model_management
def intermediate_device():
    return torch.device("cpu")


def soft_empty_cache(force=False):
    pass


UNLOADS = []


def unload_all_models():
    UNLOADS.append(1)


def throw_exception_if_processing_interrupted():
    pass


# ----------------------------------------------------------------------------- comfy.conds
class CONDRegular:
    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return self.__class__(cond)


class CONDConstant(CONDRegular):
    pass


class CONDCrossAttn(CONDRegular):
    pass


# ----------------------------------------------------------------------------- comfy.model_sampling (names only)
class CONST:
    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        return sigma * noise + (1.0 - sigma) * latent_image

    def inverse_noise_scaling(self, sigma, latent):
        return latent / (1.0 - sigma)


class ModelSamplingDiscreteFlow:
    def __init__(self, shift=1.0):
        self.shift = shift
        self.multiplier = 1000
        self.sigmas = torch.linspace(0.001, 1.0, 1000)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        t = 1.0 - percent
        return self.shift * t / (1 + (self.shift - 1) * t)


class ModelSamplingAV(ModelSamplingDiscreteFlow):
    def __init__(self, shift=12.0, audio_shift=3.0):
        super().__init__(shift)
        self.audio_shift = audio_shift


class ModelSamplingH3(ModelSamplingAV, CONST):
    pass


class ModelSamplingFlow(ModelSamplingDiscreteFlow):
    pass


# ----------------------------------------------------------------------------- comfy.samplers.CFGGuider
SAMPLE_LOG: list[dict] = []


def _convert_cond(cond):
    out = []
    for emb, d in cond:
        nd = dict(d)
        nd["cross_attn"] = emb
        nd["model_conds"] = {"c_crossattn": CONDCrossAttn(emb)}
        out.append(nd)
    return out


class CFGGuider:
    def __init__(self, model_patcher):
        self.model_patcher = model_patcher
        self.model_options = model_patcher.model_options
        self.original_conds = {}
        self.cfg = 1.0

    def set_conds(self, positive, negative):
        self.inner_set_conds({"positive": positive, "negative": negative})

    def set_cfg(self, cfg):
        self.cfg = cfg

    def inner_set_conds(self, conds):
        for k in conds:
            self.original_conds[k] = _convert_cond(conds[k])

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
        SAMPLE_LOG.append({"conds": self.original_conds, "latent": latent_image, "mask": denoise_mask, "sigmas": sigmas,
                           "seed": seed, "cfg": self.cfg, "model": self.model_patcher, "noise": noise})
        steps = int(sigmas.shape[-1]) - 1
        if callback is not None:
            for i in range(steps):
                callback(i, latent_image, latent_image, steps)
        return sampler(latent_image, noise, denoise_mask)


# ----------------------------------------------------------------------------- fake model patcher
class _WrappersMP:
    PREPARE_SAMPLING = "prepare_sampling"


class FakeModelPatcher:
    def __init__(self, base_model, model_sampling):
        self.model = base_model
        self.model_options = {"transformer_options": {}}
        self._ms = model_sampling
        self.wrappers = {}
        self.load_device = torch.device("cpu")

    def clone(self):
        c = FakeModelPatcher(self.model, self._ms)
        c.model_options = dict(self.model_options)
        c.model_options["transformer_options"] = dict(self.model_options.get("transformer_options", {}))
        c.wrappers = dict(self.wrappers)
        return c

    def get_model_object(self, name):
        if name == "model_sampling":
            return self._ms
        raise KeyError(name)

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers[(wrapper_type, key)] = wrapper


def make_base_model(class_name: str, latent_format_name: str, channels: int, spatial: int, temporal: int, patch=(1, 2, 2)):
    lf = type(latent_format_name, (object,), {"latent_channels": channels, "spacial_downscale_ratio": spatial, "temporal_downscale_ratio": temporal})()
    dm = types.SimpleNamespace(patch_size=patch)
    bm = type(class_name, (object,), {})()
    bm.latent_format = lf
    bm.diffusion_model = dm
    return bm


def fake_h3_model():
    return FakeModelPatcher(make_base_model("MiniMaxH3", "MiniMaxH3AV", 32, 16, 4), ModelSamplingH3())


def fake_ltx_model():
    return FakeModelPatcher(make_base_model("LTXAV", "LTXAV", 128, 32, 8, patch=None), ModelSamplingFlow(shift=8.0))


def fake_generic_model():
    """An unknown 16-channel flow video model (8x spatial, 4x temporal): handled as the GENERIC family."""
    return FakeModelPatcher(make_base_model("GenericVideoModel", "GenericLatent16", 16, 8, 4), ModelSamplingFlow(shift=5.0))


def fake_generic48_model():
    """An unknown 48-channel flow video model (16x spatial, 4x temporal): handled as the GENERIC family."""
    return FakeModelPatcher(make_base_model("GenericVideoModel48", "GenericLatent48", 48, 16, 4), ModelSamplingFlow(shift=5.0))


def fake_unsupported_family_model():
    """A model of a family the pack recognises but does not support (auto-detection must refuse it)."""
    return FakeModelPatcher(make_base_model("WAN21", "Wan21", 16, 8, 4), ModelSamplingFlow(shift=5.0))


# ----------------------------------------------------------------------------- block-exact fake video VAE
H3_TOKEN_FRAMES = (1, 4, 4, 4, 4)


def h3_token_groups(frames: int) -> list[range]:
    """Frame index ranges covered by each latent token of an H3 clip (17k+5 frames -> 5k+2 tokens)."""
    groups, f, k = [], 0, 0
    while f < frames:
        n = H3_TOKEN_FRAMES[k % 5]
        groups.append(range(f, min(frames, f + n)))
        f += n
        k += 1
    return groups


def ltx_token_groups(frames: int, step: int = 8) -> list[range]:
    groups = [range(0, 1)]
    f = 1
    while f < frames:
        groups.append(range(f, min(frames, f + step)))
        f += step
    return groups


class FakeVideoVAE:
    """encode = block average (spatial s x s, temporal token groups), decode = nearest expansion.
    Block-constant clips round-trip exactly, which the pipeline tests rely on."""

    def __init__(self, spatial=16, channels=24, family="h3"):
        self.spatial, self.channels, self.family = spatial, channels, family
        self.encode_calls, self.decode_calls = 0, 0

    def spacial_compression_decode(self):
        return self.spatial

    def temporal_compression_decode(self):
        return 3 if self.family == "h3" else 8

    def groups(self, frames):
        return h3_token_groups(frames) if self.family == "h3" else ltx_token_groups(frames, 8 if self.family == "ltx" else 4)

    def encode(self, pixels):
        self.encode_calls += 1
        T, H, W, C = pixels.shape
        s = self.spatial
        x = pixels[..., :3].movedim(-1, 1).float()  # [T,3,H,W]
        x = torch.nn.functional.avg_pool2d(x, s)  # [T,3,H/s,W/s]
        toks = torch.stack([x[list(g)].mean(dim=0) for g in self.groups(T)], dim=0)  # [T',3,h,w]
        reps = self.channels // 3 + 1
        toks = toks.repeat(1, reps, 1, 1)[:, :self.channels]
        return toks.movedim(0, 1).unsqueeze(0)  # [1,C,T',h,w]

    def decode(self, latent):
        self.decode_calls += 1
        B, C, Tl, h, w = latent.shape
        s = self.spatial
        x = latent[0, :3].movedim(0, 1)  # [T',3,h,w]
        frames = self._frames_for_tokens(Tl)
        idx = []
        for k, g in enumerate(self.groups(frames)):
            idx += [k] * len(g)
        x = x[idx]
        x = torch.nn.functional.interpolate(x, scale_factor=s, mode="nearest")
        return x.movedim(1, -1).unsqueeze(0)  # [1,T,H,W,3] like comfy for video VAEs

    def _frames_for_tokens(self, Tl):
        if self.family == "h3":
            return max(1, (Tl - 2) // 5 * 17 + 5) if Tl > 1 else 1
        step = 8 if self.family == "ltx" else 4
        return (Tl - 1) * step + 1

    def decode_tiled(self, latent, **kw):
        return self.decode(latent)

    def encode_tiled(self, pixels, **kw):
        return self.encode(pixels)


class FakeAudioVAE:
    """H3-style audio VAE stand-in: encode = mean of every 40 Hz slice of a [1, L, C] waveform -> [1, 32, 2, T] (the stereo
    token value repeated in every latent channel), decode = nearest expansion back to [1, L, 2]. Token-constant stereo
    waveforms round-trip exactly."""
    audio_sample_rate = 24000     # 600 samples per audio latent frame (40 per second)

    def __init__(self):
        self.encode_calls, self.decode_calls = 0, 0

    @property
    def hop(self):
        return self.audio_sample_rate // 40

    def encode(self, wav):
        self.encode_calls += 1
        L, C = int(wav.shape[1]), int(wav.shape[2])
        T = L // self.hop
        x = wav[0, :T * self.hop].float()
        if C == 1:
            x = x.expand(-1, 2)
        x = x[:, :2].reshape(T, self.hop, 2).mean(dim=1)          # [T, 2]
        return x.t()[None, None].expand(1, 32, 2, T).clone()

    def decode(self, z):
        self.decode_calls += 1
        x = z[0, 0].float()                                        # [2, T]
        return x.repeat_interleave(self.hop, dim=1).t()[None]      # [1, L, 2]


def token_constant_audio(frames: int, sr: int = 24000, seed: int = 0) -> dict:
    """AUDIO dict of `frames` / 24 seconds whose stereo waveform is constant per 40 Hz token: exact under FakeAudioVAE."""
    g = torch.Generator().manual_seed(seed)
    L = int(round(frames / 24 * sr))
    hop = sr // 40
    toks = torch.rand((2, -(-L // hop)), generator=g) * 0.5 + 0.1
    wav = toks.repeat_interleave(hop, dim=1)[:, :L]
    return {"waveform": wav[None].contiguous(), "sample_rate": sr}


def block_constant_clip(frames: int, height: int, width: int, spatial: int = 16, family: str = "h3", seed: int = 0) -> torch.Tensor:
    """Random clip that is constant per (token group x spatial block): exact under FakeVideoVAE."""
    g = torch.Generator().manual_seed(seed)
    vae = FakeVideoVAE(spatial, 24, family)
    groups = vae.groups(frames)
    lat = torch.rand((len(groups), height // spatial, width // spatial, 3), generator=g)
    idx = []
    for k, gr in enumerate(groups):
        idx += [k] * len(gr)
    x = lat[idx].movedim(-1, 1)
    x = torch.nn.functional.interpolate(x, scale_factor=spatial, mode="nearest")
    return x.movedim(1, -1).contiguous()


# ----------------------------------------------------------------------------- install
def install():
    if "comfy" in sys.modules and getattr(sys.modules["comfy"], "_bs_fake", False):
        return
    comfy = types.ModuleType("comfy")
    comfy._bs_fake = True
    nt = types.ModuleType("comfy.nested_tensor")
    nt.NestedTensor = NestedTensor
    utils = types.ModuleType("comfy.utils")
    utils.pack_latents, utils.unpack_latents, utils.common_upscale = pack_latents, unpack_latents, common_upscale
    utils.ProgressBar, utils.repeat_to_batch_size = ProgressBar, repeat_to_batch_size
    sample = types.ModuleType("comfy.sample")
    sample.prepare_noise = prepare_noise
    mm = types.ModuleType("comfy.model_management")
    mm.intermediate_device, mm.soft_empty_cache = intermediate_device, soft_empty_cache
    mm.unload_all_models = unload_all_models
    mm.throw_exception_if_processing_interrupted = throw_exception_if_processing_interrupted
    conds = types.ModuleType("comfy.conds")
    conds.CONDRegular, conds.CONDConstant, conds.CONDCrossAttn = CONDRegular, CONDConstant, CONDCrossAttn
    ms = types.ModuleType("comfy.model_sampling")
    ms.CONST, ms.ModelSamplingDiscreteFlow, ms.ModelSamplingAV = CONST, ModelSamplingDiscreteFlow, ModelSamplingAV
    samplers = types.ModuleType("comfy.samplers")
    samplers.CFGGuider = CFGGuider
    pe = types.ModuleType("comfy.patcher_extension")
    pe.WrappersMP = _WrappersMP
    for name, mod in [("comfy", comfy), ("comfy.nested_tensor", nt), ("comfy.utils", utils), ("comfy.sample", sample),
                      ("comfy.model_management", mm), ("comfy.conds", conds), ("comfy.model_sampling", ms),
                      ("comfy.samplers", samplers), ("comfy.patcher_extension", pe)]:
        sys.modules[name] = mod
        if name != "comfy":
            setattr(comfy, name.split(".")[1], mod)
    _install_extra()


def calculate_sigmas(model_sampling, scheduler_name, steps):
    """Full 1 -> 0 schedule (a fake stand-in for comfy.samplers.calculate_sigmas)."""
    return torch.linspace(1.0, 0.0, int(steps) + 1)


def _install_extra():
    samplers = sys.modules.get("comfy.samplers")
    if samplers is not None:
        samplers.calculate_sigmas = calculate_sigmas
