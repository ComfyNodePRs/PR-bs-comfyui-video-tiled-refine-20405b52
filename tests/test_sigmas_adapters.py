# SPDX-License-Identifier: GPL-3.0-only
import pytest
import torch

from bs_video_tiled_refine.adapters import CondTiler, TileRegion, UnsupportedModelFamily, detect, map_cond, resize_crop_latent
from bs_video_tiled_refine.families import FAMILY_CHOICES, Family
from bs_video_tiled_refine.sigmas import describe_schedule, resolve_refine_sigmas, start_sigma_from_denoise


def _full_schedule(n=20):
    return torch.linspace(1.0, 0.0, n + 1)


def test_resolve_prepends_start_sigma_and_truncates():
    s = resolve_refine_sigmas(_full_schedule(20), 0.5, True)
    assert abs(s[0].item() - 0.5) < 1e-6 and s[-1].item() == 0.0
    assert torch.all(s[1:] < 0.5) and s.numel() == 11
    assert "10 steps" in describe_schedule(s)


def test_resolve_rejects_full_noise_on_const_and_accepts_partial():
    with pytest.raises(ValueError):
        resolve_refine_sigmas(_full_schedule(10), 0.0, True)
    s = resolve_refine_sigmas(_full_schedule(10), 0.0, False)
    assert s[0].item() == 1.0
    partial = torch.linspace(0.45, 0.0, 6)
    s = resolve_refine_sigmas(partial, 0.0, True)
    assert torch.allclose(s, partial)
    one_step = resolve_refine_sigmas(torch.tensor([0.2, 0.0]), 0.1, True)  # a single step below start_sigma is fine
    assert one_step.numel() == 2 and abs(one_step[0].item() - 0.1) < 1e-6
    with pytest.raises(ValueError):
        resolve_refine_sigmas(torch.tensor([0.2, 0.15]), 0.1, True)  # nothing below start_sigma
    with pytest.raises(ValueError):
        resolve_refine_sigmas(_full_schedule(10), 1.0, True)


def test_start_sigma_from_denoise_is_shift_aware(fake):
    ms = fake.ModelSamplingAV(shift=12.0)
    assert start_sigma_from_denoise(ms, 1.0) == 1.0 and start_sigma_from_denoise(ms, 0.0) == 0.0
    assert start_sigma_from_denoise(ms, 0.5) > 0.9  # with shift 12 "denoise 0.5" starts almost at full noise


def test_detect_families(fake):
    h3 = detect(fake.fake_h3_model(), fake.FakeVideoVAE(16, 24, "h3"))
    assert h3.family == Family.H3 and h3.latent_channels == 24 and h3.spatial == 16 and h3.patch_hw == 2
    assert h3.align_px == 32 and h3.is_const and h3.shift == 12.0 and h3.audio_shift == 3.0 and h3.is_av
    ltx = detect(fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx"))
    assert ltx.family == Family.LTX and ltx.latent_channels == 128 and ltx.spatial == 32 and ltx.align_px == 32 and not ltx.is_const
    assert ltx.temporal == 8 and ltx.patch_hw == 1
    g48 = detect(fake.fake_generic48_model(), fake.FakeVideoVAE(16, 48, "generic"))
    assert g48.family == Family.GENERIC and g48.align_px == 32 and g48.latent_channels == 48
    g16 = detect(fake.fake_generic_model(), fake.FakeVideoVAE(8, 16, "generic"))
    assert g16.family == Family.GENERIC and g16.align_px == 16 and g16.spatial == 8
    forced = detect(fake.fake_ltx_model(), None, None, "minimax_h3")
    assert forced.family == Family.H3 and forced.spatial == 16
    # no model at all: falls back to defaults / latent channels
    nothing = detect(None, None, {"samples": torch.zeros(1, 128, 2, 4, 4)})
    assert nothing.family == Family.LTX
    unknown = detect(None, None, {"samples": torch.zeros(1, 7, 2, 4, 4)})
    assert unknown.family == Family.GENERIC


def test_detect_refuses_unsupported_family(fake):
    with pytest.raises(UnsupportedModelFamily, match="MiniMax H3 and LTX-Video"):
        detect(fake.fake_unsupported_family_model(), fake.FakeVideoVAE(8, 16, "generic"))
    assert FAMILY_CHOICES == ["auto", "minimax_h3", "ltx"]


def test_resize_crop_latent():
    t = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).reshape(1, 2, 3, 4, 6)
    c = resize_crop_latent(t, 8, 12, (2, 6, 0, 8))
    assert c.shape == (1, 2, 3, 4, 8)
    same = resize_crop_latent(t, 4, 6, (0, 4, 0, 6))
    assert torch.allclose(same, t)
    c4 = resize_crop_latent(t[:, :, 0], 8, 12, (0, 4, 4, 12))
    assert c4.shape == (1, 2, 4, 8)


def _h3_cond(kf_latent, idx=0, refs=None):
    d = {"minimax_keyframes": [{"resolved_frame_index": idx, "latent": kf_latent, "audio_latent": torch.zeros(1, 32, 2, 3)}]}
    if refs is not None:
        d["minimax_refs"] = refs
    return [[torch.zeros(1, 5, 8), d]]


def test_cond_tiler_h3_rescale_crops_keyframes(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE(16, 24, "h3"))
    tiler = CondTiler(info, 2560, 1440)
    kf = torch.rand(1, 24, 1, 48, 84)  # 1344x768 source keyframe
    refs = [{"kind": "image", "latent_h": 40, "latent_w": 60, "latent": torch.zeros(1, 24, 1, 40, 60)}]
    region = TileRegion(736, 704, 1536, 1440)  # crop on the 2560x1440 canvas
    out = tiler.tile_cond(_h3_cond(kf, 0, refs), region, "rescale")
    d = out[0][1]
    assert d["minimax_keyframes"][0]["latent"].shape == (1, 24, 1, (1440 - 704) // 16, (1536 - 736) // 16)
    assert d["minimax_refs"] is refs  # untouched
    assert torch.equal(d["minimax_keyframes"][0]["audio_latent"], torch.zeros(1, 32, 2, 3))
    # temporal window: keyframes outside are dropped, inside are re-based
    out = tiler.tile_cond(_h3_cond(kf, 30), TileRegion(0, 0, 512, 512, (17, 56)), "rescale")
    assert out[0][1]["minimax_keyframes"][0]["resolved_frame_index"] == 13
    out = tiler.tile_cond(_h3_cond(kf, 60), TileRegion(0, 0, 512, 512, (17, 56)), "rescale")
    assert out[0][1]["minimax_keyframes"] is None
    out = tiler.tile_cond(_h3_cond(kf, 0), region, "drop")
    assert out[0][1]["minimax_keyframes"] is None
    # rebuild uses the callback
    called = {}

    def rebuild(lat, reg):
        called["shape"] = lat.shape
        return torch.zeros(1, 24, 1, reg.y1 // 16 - reg.y0 // 16, reg.x1 // 16 - reg.x0 // 16)
    tiler2 = CondTiler(info, 2560, 1440, rebuild_fn=rebuild)
    out = tiler2.tile_cond(_h3_cond(kf, 0), region, "rebuild")
    assert called["shape"] == kf.shape and out[0][1]["minimax_keyframes"][0]["latent"].shape[-2:] == (46, 50)
    # converted (dict) conds are handled too
    conv = [{"cross_attn": torch.zeros(1, 5, 8), "minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf}]}]
    out = tiler.tile_cond(conv, region, "rescale")
    assert isinstance(out[0], dict) and out[0]["minimax_keyframes"][0]["latent"].shape[-1] == 50
    with pytest.raises(ValueError):
        tiler.tile_cond(conv, region, "bogus")


def test_cond_tiler_ltx_and_generic(fake):
    ltx = detect(fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx"))
    tiler = CondTiler(ltx, 2560, 1440)
    out = tiler.tile_cond([[torch.zeros(1, 2, 2), {"keyframe_idxs": torch.zeros(1, 3, 4, 2), "guide_attention_entries": [1], "frame_rate": 24.0}]],
                          TileRegion(0, 0, 1024, 1024), "rescale")
    d = out[0][1]
    assert d["keyframe_idxs"] is None and d["guide_attention_entries"] is None and d["frame_rate"] == 24.0
    gen = detect(fake.fake_generic48_model(), fake.FakeVideoVAE(16, 48, "generic"))
    tiler = CondTiler(gen, 2560, 1440)
    cl = torch.rand(1, 48, 21, 48, 84)
    cond = [[torch.zeros(1, 2, 2), {"concat_latent_image": cl, "clip_vision_output": "cv"}]]
    out = tiler.tile_cond(cond, TileRegion(1024, 512, 1536, 1024), "rescale")
    d = out[0][1]
    assert d["concat_latent_image"] is cl and d["clip_vision_output"] == "cv"   # generic family: conditioning passes through


def test_map_cond_preserves_structure():
    raw = [[torch.zeros(1), {"a": 1}], [torch.ones(1), {"a": 2}]]
    out = map_cond(raw, lambda d: {**d, "b": d["a"] * 2})
    assert out[1][1] == {"a": 2, "b": 4} and torch.equal(out[1][0], torch.ones(1)) and raw[1][1] == {"a": 2}


def test_build_refine_schedule_follows_model_curve(fake):
    from bs_video_tiled_refine.sigmas import build_refine_schedule, percent_for_sigma
    ms = fake.ModelSamplingAV(shift=12.0)
    s = build_refine_schedule(ms, 0.5, 6)
    assert s.shape == (7,) and s[0].item() == 0.5 and s[-1].item() == 0.0
    assert torch.all(s[1:] < s[:-1])
    # uniform in timestep along the model curve sigma(t) = 12t / (1 + 11t): t_start = 0.5 / 6.5
    t_start = 0.5 / 6.5
    for i in range(1, 6):
        t = t_start * (1 - i / 6)
        assert abs(s[i].item() - 12 * t / (1 + 11 * t)) < 1e-5
    assert abs(percent_for_sigma(ms, 0.5) - (1 - t_start)) < 1e-6
    # a plain flow model (shift 8) works the same way and the tail is denser than truncating a 12-step schedule
    s8 = build_refine_schedule(fake.ModelSamplingFlow(shift=8.0), 0.3, 4)
    assert s8.shape == (5,) and abs(s8[0].item() - 0.3) < 1e-6 and s8[-1].item() == 0.0
    with pytest.raises(ValueError):
        build_refine_schedule(ms, 0.0, 6)
    with pytest.raises(ValueError):
        build_refine_schedule(ms, 0.5, 0)


def test_resolve_with_refine_steps_ignores_incoming_sigmas(fake):
    ms = fake.ModelSamplingAV(shift=12.0)
    s = resolve_refine_sigmas(_full_schedule(12), 0.5, True, model_sampling=ms, refine_steps=6)
    assert s.shape == (7,) and abs(s[0].item() - 0.5) < 1e-6
    s = resolve_refine_sigmas(None, 0.5, True, model_sampling=ms, refine_steps=6)
    assert s.shape == (7,)
    with pytest.raises(ValueError):
        resolve_refine_sigmas(None, 0.5, True, model_sampling=None, refine_steps=6)
    with pytest.raises(ValueError):
        resolve_refine_sigmas(None, 0.5, True, refine_steps=0)
    # the trap this fixes: a 12-step "simple"-like schedule with shift 12 has one sigma below 0.5
    sim = torch.tensor([12 * t / (1 + 11 * t) for t in [1 - k / 12 for k in range(12)]] + [0.0])
    assert resolve_refine_sigmas(sim, 0.5, True).numel() == 2
