# SPDX-License-Identifier: GPL-3.0-only
import pytest
import torch

from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.nested import is_nested, streams
from bs_video_tiled_refine.split_merge import (merge_frames, merge_temporal_latent, merge_video_latent, split_frames,
                                               split_temporal_latent, split_video_latent)
from bs_video_tiled_refine.tier2_sampler import SpatialTileContextHandler, latent_tile_units, patch_model_with_tiling, plan_windows


def test_plan_windows_cover_full_grid_including_odd_edges():
    for (T, H, W) in [(7, 90, 160), (7, 45, 83), (3, 8, 8)]:
        wins, rows, cols = plan_windows(T, H, W, 48, 48, 8, 2, 0, 0)
        cov = torch.zeros((T, H, W))
        for w in wins:
            cov[w.t0:w.t1, w.y0:w.y1, w.x0:w.x1] += 1
        assert int(cov.min()) >= 1 and len(wins) == rows * cols
        for w in wins:
            assert w.x0 % 2 == 0 and w.y0 % 2 == 0 and w.t0 == 0 and w.t1 == T
    wins, rows, cols = plan_windows(16, 20, 20, 48, 48, 8, 2, 6, 2)
    ts = sorted({(w.t0, w.t1) for w in wins})
    assert ts[0][0] == 0 and ts[-1][1] == 16 and all(b - a == 6 for a, b in ts)


def _identity_calc(model, conds, x, timestep, model_options):
    return [x.clone() if c is not None else torch.zeros_like(x) for c in conds]


def test_handler_identity_fusion_plain_5d(fake):
    info = detect(fake.fake_generic48_model(), fake.FakeVideoVAE(16, 48, "generic"))
    h = SpatialTileContextHandler(info, 16, 12, 4, 0, 0, "pyramid")
    x = torch.rand(1, 48, 5, 30, 40)
    conds = [[{"model_conds": {"c_crossattn": fake.CONDCrossAttn(torch.zeros(1, 7, 8)),
                               "c_concat": fake.CONDRegular(torch.rand(1, 20, 5, 30, 40))}}], None]
    assert h.should_use_context(None, conds, x, torch.tensor([0.5]), {})
    seen = []

    def calc(model, sub_conds, sub_x, t, mo):
        seen.append((tuple(sub_x.shape), tuple(sub_conds[0][0]["model_conds"]["c_concat"].cond.shape)))
        assert sub_conds[1] is None
        return _identity_calc(model, sub_conds, sub_x, t, mo)
    out = h.execute(calc, None, conds, x, torch.tensor([0.5]), {})
    assert torch.allclose(out[0], x, atol=1e-5) and torch.all(out[1] == 0)
    for xs, cs in seen:
        assert xs[-2:] == cs[-2:] and xs[-2] <= 12 and xs[-1] <= 16
    assert not SpatialTileContextHandler(info, 64, 64, 4).should_use_context(None, conds, x, None, {})
    with pytest.raises(ValueError):
        SpatialTileContextHandler(info, 16, 16, 4, fuse_method="nope")


def test_handler_h3_packed_latent(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE(16, 24, "h3"))
    h = SpatialTileContextHandler(info, 16, 16, 4, temporal_tile=0, temporal_overlap=1, fuse_method="gaussian")
    video, audio = torch.rand(1, 24, 7, 20, 36), torch.rand(1, 32, 2, 12)
    x, shapes = fake.pack_latents([video, audio])
    kf = torch.rand(1, 24, 1, 20, 36)
    payload = {"keyframes": [{"resolved_frame_index": 0, "latent": kf}], "cond_video_latents": [kf], "refs": [], "layout": "stale"}
    mc = {"c_crossattn": fake.CONDCrossAttn(torch.zeros(1, 9, 8)), "latent_shapes": fake.CONDConstant(shapes),
          "minimax_payload": fake.CONDConstant(payload), "denoise_mask": fake.CONDRegular(torch.ones(1, 1, 7, 20, 36))}
    conds = [[{"model_conds": mc}], [{"model_conds": dict(mc)}]]
    assert h.should_use_context(None, conds, x, None, {})
    calls = []

    def calc(model, sub_conds, sub_x, t, mo):
        sc = sub_conds[0][0]["model_conds"]
        sub_shapes = sc["latent_shapes"].cond
        parts = fake.unpack_latents(sub_x, sub_shapes)
        assert parts[1].shape == audio.shape and parts[0].shape[-2] <= 16 and parts[0].shape[-1] <= 16
        p = sc["minimax_payload"].cond
        assert p["keyframes"][0]["latent"].shape[-2:] == parts[0].shape[-2:] and "layout" not in p
        assert p is not payload and payload["keyframes"][0]["latent"].shape == kf.shape  # original untouched
        assert sc["denoise_mask"].cond.shape[-2:] == parts[0].shape[-2:]
        calls.append(parts[0].shape)
        return [sub_x.clone(), sub_x.clone() * 2]
    out = h.execute(calc, None, conds, x, torch.tensor([0.5]), {})
    v0, a0 = fake.unpack_latents(out[0], shapes)
    v1, a1 = fake.unpack_latents(out[1], shapes)
    assert torch.allclose(v0, video, atol=1e-5) and torch.allclose(a0, audio, atol=1e-5)
    assert torch.allclose(v1, video * 2, atol=1e-5) and torch.allclose(a1, audio * 2, atol=1e-5)
    assert len(calls) == 6  # 36x20 cells with 16-cell windows and overlap 4: 3 x 2


def test_handler_rejects_controlnet(fake):
    info = detect(fake.fake_generic48_model())
    h = SpatialTileContextHandler(info, 8, 8, 2)
    x = torch.rand(1, 48, 2, 16, 16)
    conds = [[{"model_conds": {}, "control": object()}]]
    with pytest.raises(ValueError):
        h.execute(_identity_calc, None, conds, x, torch.tensor([0.5]), {})


def test_patch_model_installs_handler(fake):
    model = fake.fake_ltx_model()
    info = detect(model, fake.FakeVideoVAE(32, 128, "ltx"))
    m, handler = patch_model_with_tiling(model, info, 24, 24, 4, 0, 0, "pyramid")
    assert m is not model and m.model_options["context_handler"] is handler and "context_handler" not in model.model_options
    assert any(k[0] == "prepare_sampling" for k in m.wrappers)
    wrapper = next(v for k, v in m.wrappers.items() if k[0] == "prepare_sampling")
    got = {}
    wrapper(lambda model, shape, conds, *a, **k: got.setdefault("shape", shape), m, [1, 128, 9, 45, 80], None)
    assert got["shape"][-2:] == [24, 24]
    assert latent_tile_units(768, info) == 24 and latent_tile_units(768, detect(fake.fake_h3_model())) == 48


def test_split_merge_frames_roundtrip():
    frames = torch.rand(3, 100, 180, 3)
    stack, plan = split_frames(frames, 96, 96, 32, 32, 16)
    assert plan.grid.width == 192 and plan.grid.height == 128 and stack.shape[0] == len(plan.grid.tiles) * 3
    back = merge_frames(stack, plan)
    assert back.shape == frames.shape and torch.allclose(back, frames, atol=1e-5)
    with pytest.raises(ValueError):
        merge_frames(stack[:-1], plan)


def test_split_merge_latent_roundtrip_with_audio(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    video, audio = torch.rand(1, 24, 7, 45, 80), torch.rand(1, 32, 2, 37)
    latent = {"samples": fake.NestedTensor([video, audio]), "batch_index": [0]}
    stack, plan = split_video_latent(latent, info, 512, 512, 128, 64)
    assert stack["samples"].shape[1:] == (24, 7, 32, 32) and plan.audio is audio
    back = merge_video_latent(stack, plan)
    bv, ba = streams(back["samples"])
    assert torch.allclose(bv, video, atol=1e-5) and ba is audio and back["batch_index"] == [0]
    plain = {"samples": video}
    stack, plan = split_video_latent(plain, info, 512, 512, 128, 64)
    back = merge_video_latent(stack, plan)
    assert not is_nested(back["samples"]) and torch.allclose(back["samples"], video, atol=1e-5)


def test_split_merge_temporal_roundtrip(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    video, audio = torch.rand(1, 24, 12, 4, 6), torch.rand(1, 32, 2, 65)  # 39 frames
    latent = {"samples": fake.NestedTensor([video, audio])}
    stack, plan = split_temporal_latent(latent, info, 22, 5)
    assert stack["samples"].shape == (2, 24, 7, 4, 6)
    assert [(c.start, c.end) for c in plan.chunks] == [(0, 22), (17, 39)]
    assert torch.equal(stack["samples"][1], video[0, :, 5:12])
    back = merge_temporal_latent(stack, plan)
    bv, ba = streams(back["samples"])
    assert torch.allclose(bv, video, atol=1e-5) and ba is audio
    ltx = detect(fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx"))
    v = torch.rand(1, 128, 16, 3, 5)  # 121 frames
    stack, plan = split_temporal_latent({"samples": v}, ltx, 41, 9)
    back = merge_temporal_latent(stack, plan)
    assert torch.allclose(back["samples"], v, atol=1e-5)


def test_handler_h3_temporal_windows_slice_the_audio(fake):
    """Temporal windows on H3: the packed layout needs the audio sliced to the window's own time span (7 tokens = 22 frames)."""
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE(16, 24, "h3"))
    h = SpatialTileContextHandler(info, 64, 64, 0, temporal_tile=7, temporal_overlap=2, fuse_method="pyramid")
    assert h.temporal_tile == 7                       # no longer forced to 0 on H3
    video, audio = torch.rand(1, 24, 17, 8, 12), torch.rand(1, 32, 2, 95)
    x, shapes = fake.pack_latents([video, audio])
    kf = {"resolved_frame_index": 30, "latent": torch.rand(1, 24, 1, 8, 12)}
    payload = {"keyframes": [kf], "cond_video_latents": [kf["latent"]], "refs": []}
    # the masks the sampler adds for an inpaint: video on the token grid, audio on its own time axis
    mc = {"c_crossattn": fake.CONDCrossAttn(torch.zeros(1, 9, 8)), "latent_shapes": fake.CONDConstant(shapes),
          "minimax_payload": fake.CONDConstant(payload),
          "denoise_mask": fake.CONDRegular(torch.ones(1, 1, 17, 8, 12)),
          "audio_denoise_mask": fake.CONDRegular(torch.zeros(1, 1, 2, 95))}
    conds = [[{"model_conds": mc}]]
    assert h.should_use_context(None, conds, x, None, {})
    seen = []

    def calc(model, sub_conds, sub_x, t, mo):
        sub_shapes = sub_conds[0][0]["model_conds"]["latent_shapes"].cond
        v, a = fake.unpack_latents(sub_x, sub_shapes)
        smc = sub_conds[0][0]["model_conds"]
        # the model does out[1] = out[1] * audio_denoise_mask, so this mask MUST match the window's audio slice
        assert int(smc["audio_denoise_mask"].cond.shape[-1]) == int(a.shape[-1]), (smc["audio_denoise_mask"].cond.shape, a.shape)
        assert int(smc["denoise_mask"].cond.shape[2]) == int(v.shape[2])
        seen.append((int(v.shape[2]), int(a.shape[-1]), smc["minimax_payload"].cond.get("keyframes")))
        return [sub_x]

    out = h.execute(calc, None, conds, x, None, {})
    assert len(seen) == 3                                            # 17 tokens, tile 7, overlap 2 -> 3 windows
    for v_t, a_t, _ in seen:
        assert v_t == 7                                              # every window is one temporal tile
        assert 25 <= a_t <= 45, a_t                                   # ~22 frames of audio (40 latent per 24 frames), not the whole 95
    assert [k for _, _, k in seen if k]                                # the frame-30 keyframe lands in the window that covers it
    kept = [k for _, _, k in seen if k][0]
    assert 0 <= kept[0]["resolved_frame_index"] < 22                  # re-indexed inside its window
    v_out, a_out = fake.unpack_latents(out[0], shapes)
    assert v_out.shape == video.shape and a_out.shape == audio.shape  # recomposed to the original packing
    assert torch.allclose(v_out, video, atol=1e-5)                    # identity model: fusion returns the input


def test_handler_keeps_h3_reference_latents_whole(fake):
    """ref2va: minimax_refs are their own images, not part of the canvas, so windows must pass them through untouched
    (keyframes are cropped to the window, references are not) and keep them last in cond_video_latents."""
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE(16, 24, "h3"))
    h = SpatialTileContextHandler(info, 8, 8, 2, temporal_tile=7, temporal_overlap=2, fuse_method="pyramid")
    video, audio = torch.rand(1, 24, 12, 16, 24), torch.rand(1, 32, 2, 65)
    x, shapes = fake.pack_latents([video, audio])
    kf_lat = torch.rand(1, 24, 1, 16, 24)                      # a keyframe: shares the canvas grid
    ref_lat = torch.rand(1, 24, 1, 40, 60)                      # a reference: its own geometry
    refs = [{"kind": "image", "latent_h": 40, "latent_w": 60, "latent": ref_lat}, {"kind": "audio", "ref_audio_t": 5}]
    payload = {"keyframes": [{"resolved_frame_index": 0, "latent": kf_lat}], "cond_video_latents": [kf_lat, ref_lat], "refs": refs}
    mc = {"c_crossattn": fake.CONDCrossAttn(torch.zeros(1, 9, 8)), "latent_shapes": fake.CONDConstant(shapes),
          "minimax_payload": fake.CONDConstant(payload), "audio_denoise_mask": fake.CONDRegular(torch.zeros(1, 1, 2, 65))}
    conds = [[{"model_conds": mc}]]
    seen = []

    def calc(model, sub_conds, sub_x, t, mo):
        p = sub_conds[0][0]["model_conds"]["minimax_payload"].cond
        seen.append(p)
        return [sub_x]

    h.execute(calc, None, conds, x, None, {})
    assert len(seen) > 1                                        # really windowed (spatial x temporal)
    for p in seen:
        assert p["refs"] is refs                                # untouched, same object
        assert p["refs"][0]["latent"].shape == (1, 24, 1, 40, 60) and p["refs"][1] == {"kind": "audio", "ref_audio_t": 5}
        assert p["cond_video_latents"][-1] is ref_lat           # references stay last, after the cropped keyframes
        for kf in (p.get("keyframes") or []):
            assert kf["latent"].shape[-2:] <= (8, 8)            # keyframes ARE cropped to the window
    assert payload["refs"] is refs and payload["cond_video_latents"][0] is kf_lat   # the caller's payload is not mutated
