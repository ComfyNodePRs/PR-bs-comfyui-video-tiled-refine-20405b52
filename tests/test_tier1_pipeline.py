# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end Tier 1 runs on CPU with the fake ComfyUI stack: identity sampler + block-exact VAE, so a
block-constant clip must come back unchanged, and every per-tile call must receive the right shapes."""
import pytest
import torch

from bs_video_tiled_refine.nested import audio_of, is_nested, streams, video_of
from bs_video_tiled_refine.tier1_refine import RefineParams, VideoTiledRefiner


def identity_sampler(latent, noise, mask):
    return latent


def _cond(kf=None):
    d = {}
    if kf is not None:
        d["minimax_keyframes"] = [{"resolved_frame_index": 0, "latent": kf}]
    return [[torch.zeros(1, 4, 8), d]]


def _run(fake, frames, params, latent=None, family="h3", sampler=identity_sampler, positive=None, spatial=16, channels=24):
    model = {"h3": fake.fake_h3_model, "ltx": fake.fake_ltx_model, "generic": fake.fake_generic48_model}[family]()
    vae = fake.FakeVideoVAE(spatial, channels, family)
    sigmas = torch.linspace(1.0, 0.0, 9)
    r = VideoTiledRefiner(model, vae, positive or _cond(), _cond(), sampler, sigmas, params, image=frames, latent=latent)
    return r.run(), vae


def test_h3_single_chunk_identity_and_shapes(fake):
    frames = fake.block_constant_clip(22, 96, 160)
    p = RefineParams(upscale_by=1.0, tile_width=96, tile_height=96, tile_overlap=32, mask_blur=32, tile_padding=32, start_sigma=0.5,
                     mode_type="chess", temporal_overlap=0)
    (out, latent, report), vae = _run(fake, frames, p)
    assert out.shape == frames.shape
    assert torch.allclose(out, frames, atol=1e-5)
    # 160x96 canvas, 96px tiles, overlap 32 -> 2 columns x 1 row
    calls = fake.SAMPLE_LOG
    assert len(calls) == 2
    for c in calls:
        assert is_nested(c["latent"]) and is_nested(c["mask"])
        v, a = streams(c["latent"])
        assert v.shape[1] == 24 and v.shape[2] == 7 and a.shape == (1, 32, 2, 37)  # 22 frames -> 7 tokens, audio round(22/24*40)=37
        assert torch.all(streams(c["mask"])[1] == 0)  # audio locked
        assert abs(c["sigmas"][0].item() - 0.5) < 1e-6
    assert calls[0]["seed"] != calls[1]["seed"]
    # latent output composited: full canvas video + audio
    s = latent["samples"]
    assert is_nested(s) and video_of(s).shape == (1, 24, 7, 6, 10) and audio_of(s).shape == (1, 32, 2, 37)
    assert "2x1 tiles" in report
    assert fake.ProgressBar.instances and fake.ProgressBar.instances[-1].current == fake.ProgressBar.instances[-1].total


def test_h3_keyframes_are_cropped_per_tile(fake):
    frames = fake.block_constant_clip(22, 96, 160)
    kf = torch.rand(1, 24, 1, 6, 10)  # keyframe on the source latent grid
    p = RefineParams(upscale_by=2.0, tile_width=128, tile_height=128, tile_overlap=32, mask_blur=16, tile_padding=32, temporal_overlap=0)
    (out, latent, report), vae = _run(fake, frames, p, positive=_cond(kf))
    assert out.shape == (22, 192, 320, 3) and torch.isfinite(out).all()
    for c in fake.SAMPLE_LOG:
        v = streams(c["latent"])[0]
        kfl = c["conds"]["positive"][0]["minimax_keyframes"][0]["latent"]
        assert kfl.shape[-2:] == v.shape[-2:]  # keyframe cropped to the sampled crop grid
        assert "minimax_keyframes" not in c["conds"]["negative"][0] or c["conds"]["negative"][0].get("minimax_keyframes") is None


def test_h3_frame_padding_and_trim(fake):
    frames = fake.block_constant_clip(22, 64, 96)[:20]  # 20 frames is off the 17k+5 grid -> padded to 22 internally
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=32, tile_padding=0, temporal_overlap=0)
    (out, latent, report), vae = _run(fake, frames, p)
    assert out.shape[0] == 20 and torch.allclose(out, frames, atol=1e-5)
    assert "padding 20 frames" in report
    assert video_of(latent["samples"]).shape[2] == 7


def test_h3_temporal_chunks_latent_composite(fake):
    frames = fake.block_constant_clip(39, 64, 96)
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=32, tile_padding=0, temporal_frames=22, temporal_overlap=5)
    (out, latent, report), vae = _run(fake, frames, p)
    assert torch.allclose(out, frames, atol=1e-5)
    assert "2 temporal chunks" in report and "composited in latent space" in report
    v = video_of(latent["samples"])
    assert v.shape == (1, 24, 12, 4, 6)  # 39 frames -> 12 tokens
    # every chunk call saw 22 frames = 7 tokens and an audio slice of round(22/24*40) = 37
    for c in fake.SAMPLE_LOG:
        vv, aa = streams(c["latent"])
        assert vv.shape[2] == 7 and aa.shape[-1] == 37
    # the composited latent equals the encode of the (unchanged) clip
    ref = vae.encode(frames)
    assert torch.allclose(v, ref, atol=1e-5)


def test_h3_unaligned_chunks_fall_back_to_encode(fake):
    frames = fake.block_constant_clip(56, 64, 64)
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=0, tile_padding=0, temporal_frames=22, temporal_overlap=0)
    (out, latent, report), vae = _run(fake, frames, p)
    # the first chunk starts on a token boundary and round-trips exactly; the chunk at frame 22 does not (that is the point of
    # the test: unaligned chunks force the pixel path), so only shape / finiteness are checked there. Before v0.9.0 the canvas
    # aliased the input tensor and this comparison was vacuous.
    assert torch.allclose(out[:22], frames[:22], atol=1e-4) and "re-encoding" in report
    assert out.shape == frames.shape and torch.isfinite(out).all() and 0.0 <= out.min() and out.max() <= 1.0
    assert video_of(latent["samples"]).shape[2] == 17


def test_audio_passthrough_and_remix(fake):
    frames = fake.block_constant_clip(22, 64, 64)
    src_audio = torch.rand(1, 32, 2, 37)
    src_latent = {"samples": fake.NestedTensor([fake.FakeVideoVAE().encode(frames), src_audio])}

    def remix(latent, noise, mask):
        v, a = streams(latent)
        return fake.NestedTensor([v, a + 1.0])
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=0, tile_padding=0, audio_denoise=0.0, temporal_overlap=0)
    (out, latent, report), vae = _run(fake, None, p, latent=src_latent, sampler=remix)
    assert torch.allclose(audio_of(latent["samples"]), src_audio)
    assert torch.allclose(out, frames, atol=1e-5)
    p.audio_denoise = 1.0
    (out, latent, report), vae = _run(fake, None, p, latent=src_latent, sampler=remix)
    assert torch.allclose(audio_of(latent["samples"]), src_audio + 1.0)
    assert torch.all(streams(fake.SAMPLE_LOG[-1]["mask"])[1] == 1)


def test_seam_fix_runs_extra_jobs(fake):
    frames = fake.block_constant_clip(22, 96, 160)
    p = RefineParams(upscale_by=1.0, tile_width=96, tile_height=96, tile_overlap=32, tile_padding=32, seam_fix_mode="half_tile",
                     seam_fix_start_sigma=0.3, temporal_overlap=0)
    (out, latent, report), vae = _run(fake, frames, p)
    assert torch.allclose(out, frames, atol=1e-5)
    assert len(fake.SAMPLE_LOG) == 2 + 1  # 2 tiles + 1 vertical seam
    assert abs(fake.SAMPLE_LOG[-1]["sigmas"][0].item() - 0.3) < 1e-6


def test_ltx_plain_latent_and_chunks(fake):
    frames = fake.block_constant_clip(17, 64, 96, spatial=32, family="ltx")
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=32, tile_padding=0, temporal_frames=9, temporal_overlap=1)
    (out, latent, report), vae = _run(fake, frames, p, family="ltx", spatial=32, channels=128)
    assert torch.allclose(out, frames, atol=1e-5)
    for c in fake.SAMPLE_LOG:
        assert not is_nested(c["latent"]) and c["mask"] is None
        assert c["latent"].shape[1] == 128 and c["latent"].shape[2] == 2
    v = latent["samples"]
    assert not is_nested(v) and v.shape == (1, 128, 3, 2, 3)
    assert torch.allclose(v, vae.encode(frames), atol=1e-5)


def test_custom_guider_and_decode_off(fake):
    frames = fake.block_constant_clip(22, 64, 64)
    model = fake.fake_h3_model()
    guider = fake.CFGGuider(model)
    guider.set_conds(_cond(), _cond())
    guider.set_cfg(3.0)
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=0, tile_padding=0, decode_tiles=False,
                     seam_fix_mode="half_tile", temporal_overlap=0)
    r = VideoTiledRefiner(model, fake.FakeVideoVAE(), _cond(), _cond(), identity_sampler, torch.linspace(1, 0, 9), p,
                          image=frames, custom_guider=guider)
    out, latent, report = r.run()
    assert fake.SAMPLE_LOG[0]["cfg"] == 3.0 and len(fake.SAMPLE_LOG) == 1
    assert "seam-fix disabled" in report
    assert torch.allclose(out, frames)  # image output is the plain upscale when tiles are not decoded


def test_errors(fake):
    with pytest.raises(ValueError):
        VideoTiledRefiner(fake.fake_h3_model(), fake.FakeVideoVAE(), _cond(), _cond(), identity_sampler, torch.linspace(1, 0, 9), RefineParams())
    frames = fake.block_constant_clip(22, 64, 64)
    with pytest.raises(ValueError):
        VideoTiledRefiner(fake.fake_h3_model(), fake.FakeVideoVAE(), _cond(), _cond(), identity_sampler, torch.linspace(1, 0, 9),
                          RefineParams(cond_mode="nope"), image=frames)
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, start_sigma=0.0)
    with pytest.raises(ValueError):  # CONST model, schedule starting at 1.0
        VideoTiledRefiner(fake.fake_h3_model(), fake.FakeVideoVAE(), _cond(), _cond(), identity_sampler, torch.linspace(1, 0, 9), p, image=frames).run()


def test_refine_steps_builds_schedule_per_tile(fake):
    frames = fake.block_constant_clip(22, 64, 64)
    p = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=0, tile_padding=0, temporal_overlap=0,
                     start_sigma=0.5, refine_steps=6)
    model = fake.fake_h3_model()
    r = VideoTiledRefiner(model, fake.FakeVideoVAE(), _cond(), _cond(), identity_sampler, None, p, image=frames)
    out, latent, report = r.run()
    assert torch.allclose(out, frames, atol=1e-5)
    sig = fake.SAMPLE_LOG[0]["sigmas"]
    assert sig.numel() == 7 and abs(sig[0].item() - 0.5) < 1e-6 and sig[-1].item() == 0.0
    assert "6 steps built on the model_curve schedule" in report
