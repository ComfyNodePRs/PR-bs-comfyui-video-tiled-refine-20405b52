# SPDX-License-Identifier: GPL-3.0-only
"""Per-tile colour fix, whole-overlap feather, and the Video Refine Phase node (frames -> target size on one model)."""
import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.colorfix import color_fix, low_pass, mean_std_color_fix, wavelet_color_fix
from bs_video_tiled_refine.passes import RefinePass
from bs_video_tiled_refine.phase import (TARGET_CHOICES, TARGET_CUSTOM, TARGET_NATIVE, TARGET_SAME, PhaseParams, phase_passes, resolve_target,
                                         run_phase)
from bs_video_tiled_refine.tier1_refine import RefineParams, VideoTiledRefiner


def identity_sampler(latent, noise, mask):
    return latent


def _cond():
    return [[torch.zeros(1, 4, 8), {}]]


def test_wavelet_fix_transfers_exposure_and_keeps_detail():
    g = torch.Generator().manual_seed(1)
    src = torch.rand(3, 96, 128, 3, generator=g) * 0.5 + 0.25
    # the "refined" tile: the same detail but 0.2 brighter and colour-shifted (what a tile drift looks like)
    out = (src + torch.tensor([0.2, 0.1, -0.05])).clamp(0, 1)
    fixed = wavelet_color_fix(out, src, radius=8)
    assert fixed.shape == src.shape
    assert (low_pass(fixed, 8) - low_pass(src, 8)).abs().mean().item() < 0.02       # low frequencies follow the source
    assert (fixed - src).abs().mean().item() < 0.03                                   # the constant offset is gone
    # a tile that is identical to its source is unchanged
    assert torch.allclose(wavelet_color_fix(src, src, 8), src.clamp(0, 1), atol=1e-5)
    ms = mean_std_color_fix(out, src)
    assert torch.allclose(ms.mean(dim=(0, 1, 2)), src.mean(dim=(0, 1, 2)), atol=2e-3)
    assert color_fix(out, src, "none") is out
    with pytest.raises(ValueError):
        color_fix(out, src, "bogus")
    with pytest.raises(ValueError):
        wavelet_color_fix(out[:, :10], src, 8)


def test_tier1_colour_fix_removes_per_tile_exposure_steps(fake):
    """A sampler that brightens every tile by a different amount: with the wavelet fix the canvas stays at the source
    exposure and the seams are flat; with color_fix none the steps are visible."""
    clip = fake.block_constant_clip(21, 128, 192, spatial=8, family="generic") * 0.5
    model, vae = fake.fake_generic_model(), fake.FakeVideoVAE(8, 16, "generic")
    calls = {"n": 0}

    def drifting_sampler(latent, noise, mask):
        calls["n"] += 1
        return latent + 0.05 * calls["n"]  # each tile drifts more (block-exact VAE: +0.05 n in pixels)

    def run(mode):
        calls["n"] = 0
        params = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=32, mask_blur=0, tile_padding=0, start_sigma=0.5,
                              refine_steps=1, tiled_vae=False, latent_output="none", color_fix=mode, color_fix_radius=8)
        frames, _, report = VideoTiledRefiner(model, vae, _cond(), _cond(), drifting_sampler, None, params, image=clip).run()
        return frames, report

    fixed, rep_fixed = run("wavelet")
    raw, rep_raw = run("none")
    assert "feather ramp 32 px over a 32 px overlap (whole overlap)" in rep_fixed and "colour fix wavelet" in rep_fixed
    assert "colour fix off" in rep_raw
    assert (fixed.mean() - clip.mean()).abs().item() < 0.02          # exposure kept
    assert (raw.mean() - clip.mean()).item() > 0.1                     # raw tiles drifted brighter
    # column-to-column jumps across the canvas (max over rows of the mean absolute horizontal difference)
    def max_step(x):
        d = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(0, 1, 3))
        return d.max().item()
    assert max_step(fixed) < max_step(raw) * 0.5


def test_pass_defaults_and_validation():
    rp = RefinePass(upscale_by=1.5).validate()
    assert rp.mode == "pixel" and rp.color_fix == "wavelet" and rp.color_fix_radius == 32
    assert rp.mask_blur == 0  # whole-overlap feather by default
    with pytest.raises(ValueError):
        RefinePass(color_fix="bogus").validate()
    with pytest.raises(ValueError):
        RefinePass(mode="latent").validate()


def test_resolve_target_and_phase_passes(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    assert resolve_target("2K (2560 long edge)", 864, 480, 0, 0, info) == (2560, 1408)          # 2560 x 1422 -> snapped to 32
    assert resolve_target("4K UHD (3840 long edge)", 1080, 1920, 0, 0, info) == (2176, 3840)    # portrait: long edge is the height (2160 -> 2176)
    assert resolve_target(TARGET_SAME, 1000, 560, 0, 0, info) == (992, 576)
    assert resolve_target(TARGET_NATIVE, 864, 480, 0, 0, info) == (1376, 768)
    assert resolve_target(TARGET_CUSTOM, 864, 480, 1920, 0, info) == (1920, 1056)
    assert resolve_target(TARGET_CUSTOM, 864, 480, 0, 1080, info) == (1952, 1088)
    with pytest.raises(ValueError):
        resolve_target(TARGET_CUSTOM, 864, 480, 0, 0, info)
    assert TARGET_CHOICES[0] == TARGET_CUSTOM
    # 864x480 -> 2K on H3: native regen first, then x1.5 jumps from 1376x768 (x1.86 -> 2 passes), sigma ramp 0.55 -> 0.35
    passes = phase_passes(864, 480, 2560, 1408, info, 1.5)
    assert [p.label for p in passes] == ["native regen to 1376x768", "pixel 1/2 to 1888x1056", "pixel 2/2 to 2560x1408"] or \
           [p.label for p in passes][0] == "native regen to 1376x768" and len(passes) == 3
    assert passes[0].tile_width == 1376 and passes[0].tile_overlap == 0 and passes[0].start_sigma == 0.65
    assert passes[1].start_sigma == 0.55 and passes[2].start_sigma == 0.35 and passes[2].width == 2560
    assert all(p.tile_width == 768 and p.tile_overlap == 96 and p.temporal_frames == 124 and p.temporal_overlap == 22 for p in passes[1:])
    assert all(p.mask_blur == 0 and p.color_fix == "wavelet" for p in passes) and passes[0].tile_padding == 0 and passes[1].tile_padding == 32
    # target = native canvas: the native regeneration IS the phase (no extra same-size pass), user sigma / steps apply to it
    nat = phase_passes(864, 480, 1376, 768, info, 1.5, start_sigma=0.7, steps=10)
    assert len(nat) == 1 and nat[0].label == "native regen to 1376x768" and nat[0].start_sigma == 0.7 and nat[0].refine_steps == 10
    # same size on LTX: one clean-up pass with the LTX tiling defaults and the KSampler-style denoise
    ltx = detect(fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx"))
    clean = phase_passes(2560, 1440, 2560, 1440, ltx, 1.5, denoise=0.15, steps=3)
    assert len(clean) == 1 and clean[0].label == "clean-up at 2560x1440" and clean[0].denoise == 0.15 and clean[0].refine_steps == 3
    assert clean[0].tile_width == 1024 and clean[0].tile_overlap == 128 and clean[0].temporal_frames == 121 and clean[0].temporal_overlap == 24
    # explicit sigma and tiling win; a jump of x3 in one pass when max_jump allows it
    one = phase_passes(1376, 768, 3840, 2144, ltx, 3.0, start_sigma=0.4, tile=896, overlap=64, temporal_frames=81, temporal_overlap=9, native_first=False)
    assert len(one) == 1 and one[0].start_sigma == 0.4 and one[0].tile_width == 896 and one[0].tile_overlap == 64 and one[0].temporal_frames == 81
    # a source already above the target is not upscaled: one pass at the target size
    down = phase_passes(3000, 1700, 2560, 1440, ltx, 1.5, native_first=False)
    assert len(down) == 1 and (down[0].width, down[0].height) == (2560, 1440)


def test_run_phase_chains_pixel_passes_on_frames(fake):
    clip = fake.block_constant_clip(22, 64, 96)[:20]
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    passes = phase_passes(96, 64, 192, 128, info, 1.5, tile=64, overlap=16, temporal_frames=22, temporal_overlap=5, native_first=False)
    assert len(passes) == 2
    texts = []
    fake.UNLOADS.clear()
    res = run_phase(model, vae, _cond(), _cond(), identity_sampler, clip, passes, info, PhaseParams(seed=3, progress_text=texts.append))
    assert res.frames.shape == (20, 128, 192, 3) and (res.width, res.height) == (192, 128)
    assert "pass 1/2" in res.report and "pass 2/2" in res.report and "phase done" in res.report and "plan:" in res.report
    assert len(fake.UNLOADS) == 1 and "flushed every model" in res.report
    assert any(t.startswith("pass 2/2 ") for t in texts) and texts[-1].startswith("phase done")
    # dry run: same report header, frames untouched, nothing sampled
    fake.SAMPLE_LOG.clear()
    dry = run_phase(model, vae, _cond(), _cond(), identity_sampler, clip, passes, info, PhaseParams(dry_run=True, flush_first=False))
    assert torch.equal(dry.frames, clip) and "dry run" in dry.report and not fake.SAMPLE_LOG


def test_phase_node(fake):
    clip = fake.block_constant_clip(22, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    image, report, passes, w, h = nodes.BSVideoRefinePhase().run(
        model, vae, _cond(), _cond(), identity_sampler, clip, TARGET_CUSTOM, 192, 0, 1.5, 0.0, 0.0, 2, 64, 16, 22, 5, "wavelet", 0, 1.0,
        "model_curve", False, False, False, "auto")
    assert image.shape == (22, 128, 192, 3) and (w, h) == (192, 128) and len(passes) == 2 and "phase done" in report
    image, report, passes, w, h = nodes.BSVideoRefinePhase().run(
        model, vae, _cond(), _cond(), identity_sampler, clip, TARGET_SAME, 0, 0, 1.5, 0.4, 0.0, 2, 64, 16, 22, 5, "none", 0, 1.0,
        "model_curve", False, False, True, "auto")
    assert torch.equal(image, clip) and "dry run" in report and passes[0].color_fix == "none" and passes[0].start_sigma == 0.4
    spec = nodes.BSVideoRefinePhase.INPUT_TYPES()
    assert spec["required"]["target"][0] == TARGET_CHOICES and nodes.BSVideoRefinePhase.RETURN_NAMES == ("image", "report", "passes", "width", "height")
    assert nodes.BSVideoTiledRefine.INPUT_TYPES()["required"]["mask_blur"][1]["default"] == 0
    assert nodes.BSVideoRefinePhase.INPUT_TYPES()["required"]["color_fix"][1]["default"] == "wavelet"
