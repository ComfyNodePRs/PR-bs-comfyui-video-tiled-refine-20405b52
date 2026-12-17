# SPDX-License-Identifier: GPL-3.0-only
"""Stage save / load (two-prompt workflows), the VRAM budget diagnostics and the denoise widget on Video Tiled Refine."""
import logging
import os

import pytest
import torch

from bs_video_tiled_refine import nodes, sampling
from bs_video_tiled_refine.stages import list_stages, load_stage, safe_name, save_stage, stage_path, stage_signature
from bs_video_tiled_refine.tier1_refine import RefineParams, VideoTiledRefiner


def identity_sampler(latent, noise, mask):
    return latent


def _cond():
    return [[torch.zeros(1, 4, 8), {}]]


@pytest.fixture
def stage_env(tmp_path, monkeypatch):
    monkeypatch.setattr("bs_video_tiled_refine.stages.STAGE_DIR", str(tmp_path / "stages"))
    return tmp_path / "stages"


def test_stage_roundtrip_with_audio_and_report(stage_env):
    frames = torch.rand(7, 32, 48, 3)
    audio = {"waveform": torch.rand(1, 2, 4410), "sample_rate": 44100}
    alat = {"samples": torch.rand(1, 32, 2, 12)}
    path, summary = save_stage("My stage/1", frames, audio, alat, 23.976, "pass 1 [x]\ndone", "fp16")
    assert path == stage_path("My stage/1") and os.path.isfile(path) and safe_name("My stage/1") == "My_stage_1"
    assert "7 frames 48x32 (fp16)" in summary and "audio yes" in summary and "audio latent yes" in summary
    out, a, al, fps, info = load_stage("My stage/1")
    assert out.shape == frames.shape and out.dtype == torch.float32 and (out - frames).abs().max().item() < 2e-3
    assert torch.equal(a["waveform"], audio["waveform"]) and a["sample_rate"] == 44100 and torch.equal(al["samples"], alat["samples"])
    assert fps == pytest.approx(23.976) and "stage report" in info and "pass 1 [x]" in info
    assert list_stages() == ["My_stage_1"]
    sig = stage_signature("My stage/1")
    assert sig != "missing" and stage_signature("nope") == "missing"
    # fp32 is exact, and a stage without audio loads with None for both audio outputs
    save_stage("plain", frames, None, None, 30.0, "", "fp32")
    out, a, al, fps, info = load_stage("plain")
    assert torch.equal(out, frames) and a is None and al is None and fps == 30.0 and "audio no" in info
    with pytest.raises(FileNotFoundError, match="available: My_stage_1, plain"):
        load_stage("missing")


def test_stage_nodes(stage_env, fake):
    frames = torch.rand(5, 16, 16, 3)
    res = nodes.BSVideoRefineStageSave().save(frames, "s1", "fp16", 24.0, audio={"waveform": torch.zeros(1, 1, 100), "sample_rate": 48000},
                                              report="hello")
    assert res["result"][0].endswith("s1.safetensors") and "5 frames" in res["ui"]["text"][0]
    out = nodes.BSVideoRefineStageLoad().load("s1")
    image, audio, alat, fps, info = out["result"]
    assert image.shape == (5, 16, 16, 3) and audio["sample_rate"] == 48000 and alat is None and fps == 24.0
    assert "hello" in info and "stages in" in info and "s1" in info
    assert nodes.BSVideoRefineStageLoad.IS_CHANGED("s1") == stage_signature("s1")
    spec = nodes.BSVideoRefineStageSave.INPUT_TYPES()
    assert spec["optional"]["report"][1]["forceInput"] is True and nodes.BSVideoRefineStageSave.OUTPUT_NODE is True
    assert nodes.BSVideoRefineStageLoad.RETURN_NAMES == ("image", "audio", "audio_latent", "fps", "info")


class _Base:
    """Minimal stand-in for a comfy BaseModel with ComfyUI's activation estimate."""
    def __init__(self, mb_per_token):
        self.mb_per_token = mb_per_token

    def memory_required(self, shape):
        b, c, t, h, w = shape
        return b * t * h * w * self.mb_per_token * 1024 * 1024


class _Patcher:
    def __init__(self, base, size_mb, dynamic=False, loaded_mb=0.0, patches=0):
        self.model = base
        self.load_device = torch.device("cuda", 0)
        self._size, self._dyn, self._loaded, self._patches = size_mb, dynamic, loaded_mb, patches
        self.wrappers, self.model_options = {}, {"transformer_options": {}}

    def model_size(self):
        return self._size * 1024 * 1024

    def loaded_size(self):
        return self._loaded * 1024 * 1024

    def lowvram_patch_counter(self):
        return self._patches

    def is_dynamic(self):
        return self._dyn


def test_vram_budget_note_explains_weight_placement(fake, monkeypatch):
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "get_free_memory", lambda dev: 23000 * 1024 * 1024, raising=False)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: 400 * 1024 * 1024, raising=False)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 1200 * 1024 * 1024, raising=False)
    # a 1056x1056 x 93-frame tile of a 16-channel 8x model: latent 24 x 132 x 132 = 418k tokens; ~0.046 MB per token -> ~19 GB of activations
    shape = [1, 16, 24, 132, 132]
    big = sampling.vram_budget_note(_Patcher(_Base(0.06), 27251), shape, label="GenericVideoModel")   # ~25 GB of activations > 23 GB free
    assert big and "0 MB left for weights" in big and "streams from system RAM" in big and "27,251 MB" in big
    small = sampling.vram_budget_note(_Patcher(_Base(0.046), 14000), [1, 16, 13, 96, 96])
    assert small and "the weights fit" in small
    partial = sampling.vram_budget_note(_Patcher(_Base(0.046), 14000), [1, 16, 24, 100, 100])
    assert partial and "rest streams from RAM" in partial and "%" in partial
    dyn = sampling.vram_budget_note(_Patcher(_Base(0.046), 27251, dynamic=True), shape)
    assert dyn and "dynamic VRAM loading" in dyn
    # no estimate available (fake models) -> silent
    assert sampling.vram_budget_note(fake.fake_generic_model(), shape) is None
    assert sampling.weights_placement(_Patcher(_Base(0.046), 14000, loaded_mb=3000, patches=400)) == \
        "weights on the GPU: 3,000 of 14,000 MB, 400 layers streamed from RAM per forward"
    assert "fully resident" in sampling.weights_placement(_Patcher(_Base(0.046), 14000, loaded_mb=14000))
    assert sampling.weights_placement(fake.fake_generic_model()) is None


def test_is_compiled_detection(fake):
    m = fake.fake_generic_model()
    assert not sampling.is_compiled(m)
    m.wrappers = {"diffusion_model": {"torch_compile": [lambda *a: None]}}
    assert sampling.is_compiled(m)
    m2 = fake.fake_generic_model()
    m2.model_options["transformer_options"]["wrappers"] = {"diffusion_model": {"TorchCompileModel": []}}
    assert sampling.is_compiled(m2)


def test_flush_vram_reports_numbers_when_measurable(fake, monkeypatch):
    import comfy.model_management as mm
    free = [1000 * 1024 * 1024]
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cuda", 0), raising=False)
    monkeypatch.setattr(mm, "get_free_memory", lambda dev: free[0], raising=False)

    def unload():
        free[0] = 23000 * 1024 * 1024
    monkeypatch.setattr(mm, "unload_all_models", unload)
    before, after = sampling.flush_vram()
    assert before == pytest.approx(1000.0) and after == pytest.approx(23000.0)


def test_tiled_refine_denoise_widget_and_progress_phases(fake, caplog):
    clip = fake.block_constant_clip(9, 64, 96, spatial=8, family="generic")
    model, vae = fake.fake_generic_model(), fake.FakeVideoVAE(8, 16, "generic")
    texts = []
    fake.SAMPLE_LOG.clear()
    with caplog.at_level(logging.WARNING, logger="BS_Video_Tiled_Refine"):
        image, latent, report = nodes.BSVideoTiledRefine().refine(
            model, vae, _cond(), _cond(), identity_sampler, 1.0, 64, 64, 16, 8, 0, 0.5, 3, 1.0, "none", 0.0, "linear", "auto", 0,
            image=clip, temporal_frames=0, tiled_vae=False, denoise=0.2, scheduler="simple")
    assert image.shape == (9, 64, 96, 3)
    assert "denoise 0.2 on this model's curve = start_sigma 0.5556" in report and "3 steps built on the simple schedule" in report
    assert all(e["sigmas"][0].item() == pytest.approx(1.0 / 1.8, abs=1e-3) for e in fake.SAMPLE_LOG)
    assert "is high" not in caplog.text  # a KSampler-style denoise never triggers the hires-fix sigma warning
    assert "first step took" in report
    # live progress text goes through every phase of a tile
    params = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=16, mask_blur=8, tile_padding=0, start_sigma=0.5,
                          refine_steps=2, tiled_vae=False, progress_text=texts.append, progress_prefix="pass 1/1 ")
    VideoTiledRefiner(model, vae, _cond(), _cond(), identity_sampler, None, params, image=clip).run()
    joined = "\n".join(texts)
    for phase in ("encoding tile", "sampling: loading weights, step 1", "step 2/2", "decoding tile", "pasting tile", "done in"):
        assert phase in joined, phase
    assert "[first step" in joined
