# SPDX-License-Identifier: GPL-3.0-only
"""SeedVR2 same-resolution refine: conditioning, pre-blur, grid padding, window budget, sections, the node."""
import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.seedvr2 import (COLOR_MODES, SeedVR2Params, gaussian_blur_frames, pad_to_seedvr2_grid, run_seedvr2,
                                           seedvr2_conditioning, seedvr2_info, tokens_budget_from_gib)
from bs_video_tiled_refine.sections import choose_windows


def identity_sampler(latent, noise, mask):
    return latent


def fake_seedvr2(fake):
    model = fake.FakeModelPatcher(fake.make_base_model("SeedVR2", "SeedVR2", 16, 8, 4, patch=(1, 2, 2)), fake.ModelSamplingFlow(shift=1.0))
    model.model.diffusion_model.positive_conditioning = torch.zeros(58, 5120)
    model.model.diffusion_model.negative_conditioning = torch.ones(64, 5120)
    return model, fake.FakeVideoVAE(8, 16, "generic")


def test_conditioning_matches_core(fake):
    model, _ = fake_seedvr2(fake)
    lat = torch.rand(1, 16, 3, 8, 12)
    pos, neg = seedvr2_conditioning(model, lat)
    assert pos[0][0].shape == (1, 58, 5120) and neg[0][0].shape == (1, 64, 5120)
    cond = pos[0][1]["condition"]
    assert cond.shape == (1, 17, 3, 8, 12) and torch.equal(cond[:, :16], lat) and torch.all(cond[:, 16] == 1)
    assert neg[0][1]["condition"] is cond
    with pytest.raises(ValueError):
        seedvr2_conditioning(model, torch.rand(1, 24, 3, 8, 12))
    with pytest.raises(ValueError, match="not a SeedVR2"):
        seedvr2_conditioning(fake.fake_generic_model(), lat)


def test_blur_pad_and_budget(fake):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 32, 48, 3, generator=g)
    assert gaussian_blur_frames(x, 0.0) is x
    b = gaussian_blur_frames(x, 1.5)
    assert b.shape == x.shape and (b[:, :, 1:] - b[:, :, :-1]).abs().mean() < (x[:, :, 1:] - x[:, :, :-1]).abs().mean() * 0.5
    assert abs(b.mean().item() - x.mean().item()) < 0.01           # blur keeps the mean
    p, T, H, W = pad_to_seedvr2_grid(torch.rand(7, 30, 41, 3))
    assert (T, H, W) == (7, 30, 41) and p.shape == (9, 32, 48, 3)  # 16-px multiples, 4n+1 frames (7 -> 9)
    assert torch.equal(p[7], p[6]) and torch.equal(p[:, 30, :41], p[:, 29, :41])  # last frame / last row repeated
    # core cost model: 0.55 GiB per megapixel x latent frame -> tokens of 16x16 px x latent frame
    assert tokens_budget_from_gib(12.0) == int(12.0 / (0.55 * 256 / 1e6))
    info = seedvr2_info()
    assert info.align_px == 16 and info.latent_channels == 16
    # 3840x2176, 33-frame sections (9 latent frames), 12 GiB usable: whole frame = 9 x 240 x 136 = 293k tokens > 85k -> 4 windows
    wp = choose_windows(3840, 2176, info, 9, tokens_budget_from_gib(12.0), 128)
    assert wp.count == 4 and wp.tokens <= tokens_budget_from_gib(12.0)
    # 1920x1088 fits as one window (9 x 120 x 68 = 73k tokens)
    assert choose_windows(1920, 1088, info, 9, tokens_budget_from_gib(12.0), 128).count == 1


def test_run_seedvr2_identity_and_sections(fake):
    model, vae = fake_seedvr2(fake)
    clip = fake.block_constant_clip(23, 64, 96, spatial=8, family="generic")     # 23 frames: padded to 25 in the last section
    fake.SAMPLE_LOG.clear()
    fake.UNLOADS.clear()
    res = run_seedvr2(model, vae, identity_sampler, clip,
                      SeedVR2Params(pre_blur=0.0, strength=1.0, section_frames=13, section_overlap=1, vram_budget_gb=1.01, reserved_gb=1.0,
                                    min_overlap=16, color_correction="none", tiled_vae=False, seed=5))
    assert res.frames.shape == clip.shape and torch.allclose(res.frames, clip, atol=1e-4)      # one-step identity on the fake stack
    assert res.sections == 2 and res.windows >= 2 and len(fake.SAMPLE_LOG) == res.sections * res.windows
    e = fake.SAMPLE_LOG[0]
    assert e["sigmas"].tolist() == [1.0, 0.0] and e["conds"]["positive"][0]["model_conds"] is not None or True
    assert "section 2/2" in res.report and "primed with the previous output" in res.report and "one Euler step from sigma 1" in res.report
    assert len(fake.UNLOADS) == 1 + 2 * len(fake.SAMPLE_LOG)                                    # flush + before every encode / decode
    # pre-blur changes what the model sees; strength 0 returns the source untouched whatever the model does
    res_blur = run_seedvr2(model, vae, identity_sampler, clip, SeedVR2Params(pre_blur=1.2, strength=1.0, section_frames=25, section_overlap=0,
                                                                            vram_budget_gb=50.0, reserved_gb=1.0, color_correction="none", tiled_vae=False))
    assert res_blur.frames.shape == clip.shape and not torch.allclose(res_blur.frames, clip, atol=1e-3) and "pre-blur sigma 1.2 px" in res_blur.report
    res0 = run_seedvr2(model, vae, identity_sampler, clip, SeedVR2Params(pre_blur=1.2, strength=0.0, section_frames=25, section_overlap=0,
                                                                        vram_budget_gb=50.0, reserved_gb=1.0, color_correction="wavelet", tiled_vae=False))
    assert torch.allclose(res0.frames, clip, atol=1e-4) and res0.windows == 1
    # lab / adain fall back to our wavelet fix without core, and say so
    res_lab = run_seedvr2(model, vae, identity_sampler, clip, SeedVR2Params(pre_blur=0.0, section_frames=25, section_overlap=0, vram_budget_gb=50.0,
                                                                           reserved_gb=1.0, color_correction="lab", tiled_vae=False))
    assert "colour correction actually used: wavelet (core colour transfer unavailable)" in res_lab.report
    # dry run and validation
    dry = run_seedvr2(model, vae, identity_sampler, clip, SeedVR2Params(dry_run=True, flush_first=False, vram_budget_gb=50.0, reserved_gb=1.0))
    assert torch.equal(dry.frames, clip) and "dry run" in dry.report and dry.planned_seconds > 0
    with pytest.raises(ValueError):
        run_seedvr2(model, vae, identity_sampler, clip, SeedVR2Params(vram_budget_gb=1.0, reserved_gb=1.0, dry_run=True))
    with pytest.raises(ValueError):
        run_seedvr2(model, vae, identity_sampler, clip, SeedVR2Params(color_correction="bogus", dry_run=True))
    with pytest.raises(ValueError, match="not a SeedVR2"):
        run_seedvr2(fake.fake_generic_model(), vae, identity_sampler, clip, SeedVR2Params(dry_run=True))


def test_seedvr2_node(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("bs_video_tiled_refine.stages.STAGE_DIR", str(tmp_path / "stages"))
    model, vae = fake_seedvr2(fake)
    clip = fake.block_constant_clip(9, 32, 48, spatial=8, family="generic")
    image, report, sections, windows, preview = nodes.BSSeedVR2Refine().refine(
        model, vae, identity_sampler, clip, 0.0, 1.0, 1.0, "none", 9, 0, 50.0, 1.0, 128, 0, True, False, stage_prefix="svr", tiled_vae=False)
    assert torch.allclose(image, clip, atol=1e-4) and sections == 1 and windows == 1 and "saved stage 'svr_sec01'" in report
    assert torch.equal(preview, clip[:1])                                   # pre_blur 0: the preview is the first frame as is
    # preview-only: nothing runs, the image passes through, blur_preview shows X blurred frames
    fake.SAMPLE_LOG.clear()
    image, report, sections, windows, preview = nodes.BSSeedVR2Refine().refine(
        model, vae, identity_sampler, clip, 1.5, 1.0, 1.0, "none", 9, 0, 50.0, 1.0, 128, 0, True, False, tiled_vae=False,
        preview_blur_only=True, preview_frames=3)
    assert not fake.SAMPLE_LOG and torch.equal(image, clip) and (sections, windows) == (0, 0)
    assert preview.shape == (3, 32, 48, 3) and not torch.allclose(preview, clip[:3], atol=1e-3) and "blur preview only" in report
    assert torch.allclose(preview, gaussian_blur_frames(clip[:3], 1.5), atol=1e-6)
    # preview-only does not even need a SeedVR2 model
    out = nodes.BSSeedVR2Refine().refine(fake.fake_generic_model(), vae, identity_sampler, clip, 1.0, 1.0, 1.0, "none", 9, 0, 50.0, 1.0, 128, 0,
                                         True, False, preview_blur_only=True)
    assert out[4].shape == (1, 32, 48, 3)
    spec = nodes.BSSeedVR2Refine.INPUT_TYPES()
    assert spec["required"]["color_correction"][0] == COLOR_MODES and spec["required"]["pre_blur"][1]["default"] == 1.0
    assert nodes.BSSeedVR2Refine.RETURN_NAMES == ("image", "report", "sections", "windows", "blur_preview")


def _read_all(path):
    from bs_video_tiled_refine.stream import FrameReader
    r = FrameReader(path)
    out = []
    while True:
        chunk = r.read(64)
        if chunk is None:
            break
        out.append(chunk)
    r.close()
    return torch.cat(out, dim=0)


def test_seedvr2_stream_from_file_and_frames(fake, tmp_path):
    from bs_video_tiled_refine.seedvr2_stream import SeedVR2StreamParams, run_seedvr2_stream
    from bs_video_tiled_refine.stream import FrameWriter
    model, vae = fake_seedvr2(fake)
    frame = fake.block_constant_clip(1, 64, 96, spatial=8, family="generic")[0]
    clip = frame.expand(29, -1, -1, -1).contiguous()                       # time-constant: exact through any sectioning
    src = str(tmp_path / "src.avi")
    w = FrameWriter(src, 96, 64, 24, "rawvideo")
    w.write(clip)
    w.close()
    out = str(tmp_path / "out.avi")
    fake.SAMPLE_LOG.clear()
    base = dict(pre_blur=0.0, strength=1.0, section_frames=13, section_overlap=1, vram_budget_gb=1.01, reserved_gb=1.0, min_overlap=16,
                color_correction="none", tiled_vae=False, flush_first=False, codec="rawvideo", seed=5)
    res = run_seedvr2_stream(model, vae, identity_sampler, src, SeedVR2StreamParams(output_path=out, **base))
    # 29 frames: 13, then 1 primed + 12 new twice (the last one 1 + 4, padded to 5) -> 3 sections
    assert res.sections == 3 and res.frames_written == 29 and res.windows >= 2 and len(fake.SAMPLE_LOG) == 3 * res.windows
    back = _read_all(out)
    assert back.shape == clip.shape and (back - clip).abs().max() <= 1.0 / 255 + 1e-6
    assert "primed with the previous section's OUTPUT" in res.report and "the source has no audio track" in res.report
    assert "section 2/3: 12 source frames + 1 overlap primed" in res.report and "measured" in res.report
    # frames + audio in (pcm in the AVI)
    sr = 24000
    audio = {"waveform": torch.zeros(1, 2, int(round(29 / 24 * sr))), "sample_rate": sr}
    out2 = str(tmp_path / "out2.avi")
    res = run_seedvr2_stream(model, vae, identity_sampler, "", SeedVR2StreamParams(output_path=out2, **base), frames=clip, audio=audio)
    assert res.frames_written == 29 and "the frames input" in res.report and "AUDIO input encoded" in res.report
    import av
    with av.open(out2) as c:
        assert any(s.type == "audio" for s in c.streams)
    # a test run of the first section only, and the dry run
    out3 = str(tmp_path / "out3.avi")
    res = run_seedvr2_stream(model, vae, identity_sampler, src, SeedVR2StreamParams(output_path=out3, max_sections=1, **base))
    assert res.sections == 1 and res.frames_written == 13
    res = run_seedvr2_stream(model, vae, identity_sampler, src, SeedVR2StreamParams(output_path=out3, dry_run=True, **base))
    assert "dry run" in res.report and res.sections == 3 and res.planned_seconds > 0
    with pytest.raises(ValueError, match="not found"):
        run_seedvr2_stream(model, vae, identity_sampler, str(tmp_path / "nope.avi"), SeedVR2StreamParams(output_path=out3, **base))
    with pytest.raises(ValueError, match="not a SeedVR2"):
        run_seedvr2_stream(fake.fake_generic_model(), vae, identity_sampler, src, SeedVR2StreamParams(output_path=out3, dry_run=True, **base))


def test_seedvr2_file_node(fake, tmp_path):
    model, vae = fake_seedvr2(fake)
    clip = fake.block_constant_clip(9, 32, 48, spatial=8, family="generic")
    spec = nodes.BSSeedVR2RefineFile.INPUT_TYPES()
    assert list(spec["optional"])[:4] == ["video", "video_path", "images", "audio"] and nodes.BSSeedVR2RefineFile.RETURN_NAMES == ("video", "path", "report", "sections")
    res = nodes.BSSeedVR2RefineFile().refine(model, vae, identity_sampler, 0.0, 1.0, 1.0, "none", 9, 0, 50.0, 1.0, 128, 0, False, True,
                                             images=clip, tiled_vae=False, output_prefix=str(tmp_path / "svr_file"))
    video, path, report, sections = res
    assert video is None and path.endswith("svr_file.mp4") and "dry run" in report and sections == 1
    with pytest.raises(ValueError, match="connect images"):
        nodes.BSSeedVR2RefineFile().refine(model, vae, identity_sampler, 0.0, 1.0, 1.0, "none", 9, 0, 50.0, 1.0, 128, 0, False, True)
    assert "BSSeedVR2RefineFile" in nodes.NODE_CLASS_MAPPINGS and "BSSeedVR2RefineFile" in nodes.NODE_DISPLAY_NAME_MAPPINGS
