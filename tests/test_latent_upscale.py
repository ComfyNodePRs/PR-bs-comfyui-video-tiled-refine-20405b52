# SPDX-License-Identifier: GPL-3.0-only
import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.latent_upscale import target_size, upscale_conditioning, upscale_video_latent
from bs_video_tiled_refine.nested import is_nested, streams
from bs_video_tiled_refine.tier2_sampler import SpatialTileContextHandler


def test_target_size_snaps_to_alignment(fake):
    h3 = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    assert target_size(48, 84, h3, 1.9) == (92, 160, 1472, 2560)   # 768x1344 * 1.9 -> 1459x2554 -> 1472x2560
    assert target_size(48, 84, h3, 1.0, 2560, 1440) == (90, 160, 1440, 2560)
    assert target_size(48, 84, h3, 1.0, 2550, 1430) == (90, 160, 1440, 2560)  # explicit sizes snapped too
    gen = detect(fake.fake_generic_model(), fake.FakeVideoVAE(8, 16, "generic"))
    h, w, H, W = target_size(60, 104, gen, 2.0)
    assert (H, W) == (960, 1664) and h % 2 == 0 and w % 2 == 0


def test_upscale_video_latent_keeps_audio_and_mask(fake):
    h3 = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    video, audio = torch.rand(1, 24, 7, 48, 84), torch.rand(1, 32, 2, 207)
    mask = torch.ones(1, 1, 7, 48, 84)
    latent = {"samples": fake.NestedTensor([video, audio]), "noise_mask": fake.NestedTensor([mask, torch.zeros_like(audio)]), "batch_index": [0]}
    out, desc = upscale_video_latent(latent, h3, 1.9, "bicubic")
    v, a = streams(out["samples"])
    assert v.shape == (1, 24, 7, 92, 160) and a is audio and out["batch_index"] == [0]
    vm, am = streams(out["noise_mask"])
    assert vm.shape == (1, 1, 7, 92, 160) and torch.all(am == 0)
    assert "84x48 -> 160x92" in desc
    plain, _ = upscale_video_latent({"samples": video}, h3, 1.0, "bilinear", 1024, 512)
    assert not is_nested(plain["samples"]) and plain["samples"].shape == (1, 24, 7, 32, 64)
    same, _ = upscale_video_latent({"samples": video}, h3, 1.0, "bicubic")
    assert torch.equal(same["samples"], video)
    with pytest.raises(ValueError):
        upscale_video_latent({"samples": video}, h3, 2.0, "lanczos")
    with pytest.raises(ValueError):
        upscale_video_latent({"samples": torch.rand(1, 4, 8, 8)}, h3, 2.0)


def test_upscale_conditioning_h3_ltx_generic(fake):
    h3 = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    kf = torch.rand(1, 24, 1, 48, 84)
    ref = torch.rand(1, 24, 1, 40, 61)
    cond = [[torch.zeros(1, 3, 4), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf, "audio_latent": None}],
                                    "minimax_refs": [{"kind": "image", "latent_h": 40, "latent_w": 61, "latent": ref}, {"kind": "audio", "ref_audio_t": 5}]}]]
    out = upscale_conditioning(cond, h3, (48, 84), (92, 160), "bicubic", True)
    d = out[0][1]
    assert d["minimax_keyframes"][0]["latent"].shape == (1, 24, 1, 92, 160)
    r = d["minimax_refs"][0]
    assert r["latent"].shape[-2:] == (r["latent_h"], r["latent_w"]) and r["latent_h"] % 2 == 0 and r["latent_w"] % 2 == 0
    assert 76 <= r["latent_h"] <= 78 and 116 <= r["latent_w"] <= 118  # ~x1.9 and even
    assert d["minimax_refs"][1] == {"kind": "audio", "ref_audio_t": 5}
    assert cond[0][1]["minimax_refs"][0]["latent"] is ref  # input untouched
    out = upscale_conditioning(cond, h3, (48, 84), (92, 160), "bicubic", False)
    assert out[0][1]["minimax_refs"][0]["latent"] is ref
    assert upscale_conditioning(cond, h3, (48, 84), (48, 84)) is cond
    gen = detect(fake.fake_generic48_model(), fake.FakeVideoVAE(16, 48, "generic"))
    gc = [[torch.zeros(1, 2, 2), {"concat_latent_image": torch.rand(1, 48, 21, 45, 80)}]]
    out = upscale_conditioning(gc, gen, (45, 80), (90, 160))
    assert out[0][1]["concat_latent_image"] is gc[0][1]["concat_latent_image"]  # generic family: conditioning passes through
    ltx = detect(fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx"))
    lc = [[torch.zeros(1, 2, 2), {"keyframe_idxs": torch.zeros(1, 3, 4, 2), "guide_attention_entries": [1], "frame_rate": 25.0}]]
    out = upscale_conditioning(lc, ltx, (23, 40), (45, 80))
    assert out[0][1]["keyframe_idxs"] is None and out[0][1]["frame_rate"] == 25.0


def test_nodes_latent_and_conditioning_upscale(fake):
    model = fake.fake_h3_model()
    video, audio = torch.rand(1, 24, 7, 48, 84), torch.rand(1, 32, 2, 207)
    src = {"samples": fake.NestedTensor([video, audio])}
    up, info = nodes.BSVideoLatentUpscale().upscale(src, 1.9, "bicubic", "auto", 0, 0, model, fake.FakeVideoVAE())
    assert streams(up["samples"])[0].shape == (1, 24, 7, 92, 160) and "2560x1472" in info
    kf = torch.rand(1, 24, 1, 48, 84)
    cond = [[torch.zeros(1, 3, 4), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf}]}]]
    pos, neg = nodes.BSVideoConditioningUpscale().upscale(cond, cond, src, up, "bicubic", True, "auto", model, fake.FakeVideoVAE())
    assert pos[0][1]["minimax_keyframes"][0]["latent"].shape == (1, 24, 1, 92, 160)
    assert neg[0][1]["minimax_keyframes"][0]["latent"].shape == (1, 24, 1, 92, 160)


def test_tier2_fits_keyframes_left_on_the_source_grid(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    h = SpatialTileContextHandler(info, 16, 16, 4)
    video, audio = torch.rand(1, 24, 7, 20, 36), torch.rand(1, 32, 2, 12)
    x, shapes = fake.pack_latents([video, audio])
    kf_small = torch.rand(1, 24, 1, 10, 18)  # pass-1 grid, never upscaled
    payload = {"keyframes": [{"resolved_frame_index": 0, "latent": kf_small}], "cond_video_latents": [kf_small], "refs": []}
    mc = {"c_crossattn": fake.CONDCrossAttn(torch.zeros(1, 9, 8)), "latent_shapes": fake.CONDConstant(shapes),
          "minimax_payload": fake.CONDConstant(payload)}
    conds = [[{"model_conds": mc}]]

    def calc(model, sub_conds, sub_x, t, mo):
        sc = sub_conds[0][0]["model_conds"]
        parts = fake.unpack_latents(sub_x, sc["latent_shapes"].cond)
        p = sc["minimax_payload"].cond
        assert p["keyframes"][0]["latent"].shape[-2:] == parts[0].shape[-2:]
        assert p["cond_video_latents"][0].shape[-2:] == parts[0].shape[-2:]
        return [sub_x.clone()]
    out = h.execute(calc, None, conds, x, torch.tensor([0.5]), {})
    v0, _ = fake.unpack_latents(out[0], shapes)
    assert torch.allclose(v0, video, atol=1e-5)


def test_vae_roundtrip_upscale_is_exact_for_block_clips(fake):
    h3 = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    vae = fake.FakeVideoVAE()
    clip = fake.block_constant_clip(22, 64, 96)
    video = vae.encode(clip)
    audio = torch.rand(1, 32, 2, 37)
    latent = {"samples": fake.NestedTensor([video, audio])}
    out, desc = upscale_video_latent(latent, h3, 2.0, "vae_roundtrip", vae=vae, pixel_method="nearest-exact")
    v, a = streams(out["samples"])
    assert v.shape == (1, 24, 7, 8, 12) and a is audio and "vae_roundtrip" in desc
    assert vae.decode_calls == 1 and vae.encode_calls == 2  # one decode + one encode for the whole clip
    # nearest-style block content survives a x2 nearest pixel resize exactly: the encode of the upscaled frames
    ref = vae.encode(torch.nn.functional.interpolate(clip.movedim(-1, 1), scale_factor=2, mode="nearest").movedim(1, -1))
    assert torch.allclose(v, ref, atol=1e-4)
    with pytest.raises(ValueError):
        upscale_video_latent(latent, h3, 2.0, "vae_roundtrip")  # no VAE
    same, _ = upscale_video_latent(latent, h3, 1.0, "vae_roundtrip", vae=vae)
    assert streams(same["samples"])[0] is video
    bis, _ = upscale_video_latent({"samples": video}, h3, 2.0, "bislerp")
    assert bis["samples"].shape == (1, 24, 7, 8, 12) and torch.isfinite(bis["samples"]).all()
