# SPDX-License-Identifier: GPL-3.0-only
"""Distilled-grid schedulers and the per-tile debug dumps."""
import os

import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.phase import PhaseParams, phase_passes, run_phase
from bs_video_tiled_refine.sigmas import SCHEDULER_CHOICES, build_refine_schedule, distilled_schedule
from bs_video_tiled_refine.tier1_refine import RefineParams, VideoTiledRefiner


def identity_sampler(latent, noise, mask):
    return latent


def _cond():
    return [[torch.zeros(1, 4, 8), {}]]


def test_distilled_schedules_land_on_the_lora_grid(fake):
    h3 = fake.fake_h3_model().get_model_object("model_sampling")
    # H3 shift 12, 8-step grid: t = k/8 -> sigma = 12t / (1 + 11t)
    grid = [12 * (k / 8) / (1 + 11 * (k / 8)) for k in range(8, 0, -1)]
    s1 = distilled_schedule(h3, 0.0, 1, 8)
    assert s1.tolist() == pytest.approx([grid[-1], 0.0], abs=1e-4)               # [0.632, 0]
    s2 = build_refine_schedule(h3, 0.9, 2, "distilled_8")
    assert s2.tolist() == pytest.approx([grid[-2], grid[-1], 0.0], abs=1e-4)     # [0.8, 0.632, 0]
    s3 = build_refine_schedule(h3, 0.85, 3, "distilled_8")                        # cap 0.85 leaves 0.8 as the top point
    assert s3.tolist() == pytest.approx([grid[-2], grid[-1], 0.0], abs=1e-4)
    s_all = build_refine_schedule(h3, 0.999, 20, "distilled_8")                   # more steps than the grid: the whole grid below the cap
    assert len(s_all) == 8 and s_all[0].item() == pytest.approx(grid[1], abs=1e-4)  # 1.0 itself is above the 0.999 cap
    assert len(distilled_schedule(h3, 0.0, 20, 8)) == 9                            # no cap: all 8 points + 0
    low = build_refine_schedule(h3, 0.3, 4, "distilled_8")                        # nothing on the grid below 0.3: the last point alone
    assert low.tolist() == pytest.approx([grid[-1], 0.0], abs=1e-4)
    flow5 = fake.fake_generic_model().get_model_object("model_sampling")
    s4 = build_refine_schedule(flow5, 0.99, 2, "distilled_4")                     # flow shift 5, 4-step grid: t = 0.5, 0.25
    assert s4.tolist() == pytest.approx([5 * 0.5 / (1 + 4 * 0.5), 5 * 0.25 / (1 + 4 * 0.25), 0.0], abs=1e-4)
    assert "distilled_8" in SCHEDULER_CHOICES and "distilled_4" in SCHEDULER_CHOICES


def test_tier1_uses_the_distilled_scheduler_and_reports_it(fake):
    clip = fake.block_constant_clip(22, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    fake.SAMPLE_LOG.clear()
    params = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=16, tile_padding=0, start_sigma=0.9, refine_steps=2,
                          tiled_vae=False, scheduler="distilled_8", color_fix="none")
    VideoTiledRefiner(model, vae, _cond(), _cond(), identity_sampler, None, params, image=clip).run()
    for e in fake.SAMPLE_LOG:
        assert e["sigmas"].shape[-1] == 3 and e["sigmas"][0].item() == pytest.approx(0.8, abs=1e-3) and e["sigmas"][1].item() == pytest.approx(0.632, abs=1e-3)


def test_debug_dump_writes_tile_pngs(fake, tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setattr("bs_video_tiled_refine.stages.DEBUG_DIR", str(tmp_path / "dbg"))
    clip = fake.block_constant_clip(22, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    passes = phase_passes(96, 64, 96, 64, info, 1.5, tile=64, overlap=16, temporal_frames=22, temporal_overlap=5, native_first=False)
    res = run_phase(model, vae, _cond(), _cond(), identity_sampler, clip, passes, info, PhaseParams(flush_first=False, debug_tiles=True, debug_name="t"))
    d = tmp_path / "dbg" / "t_pass1"
    files = sorted(os.listdir(d))
    assert "tile01_1_crop_in.png" in files and "tile01_2_raw_out.png" in files and "tile01_3_fixed_out.png" in files and "tile01_4_diff_x4.png" in files
    n_tiles = int([line for line in res.report.splitlines() if "tiles + 0 seam-fix regions per chunk" in line][0].split()[0])
    assert len([f for f in files if f.endswith("_1_crop_in.png")]) == n_tiles >= 1
    assert "debug: the middle frame" in res.report
    # the node exposes it
    spec = nodes.BSVideoRefinePhase.INPUT_TYPES()
    assert spec["optional"]["debug_tiles"][1]["default"] is False
    assert nodes.BSVideoTiledRefine.INPUT_TYPES()["optional"]["debug_tiles"][1]["default"] is False


def test_phase_jump_passes_keep_a_context_ring(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    passes = phase_passes(1376, 768, 2560, 1408, info, 1.5, native_first=False)
    assert all(p.tile_padding == 32 for p in passes)                      # tiled passes: 32 px of context, discarded on paste
    whole = phase_passes(864, 480, 1376, 768, info, 1.5)
    assert whole[0].tile_padding == 0 and whole[0].tile_overlap == 0     # single whole-frame tile: no ring


def test_native_canvas_tiles_on_h3(fake):
    from bs_video_tiled_refine.grid import compute_grid
    from bs_video_tiled_refine.phase import TILE_SHAPES
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    passes = phase_passes(1376, 768, 2048, 1152, info, 1.5, native_first=False, tile_shape=TILE_SHAPES[1])
    assert len(passes) == 1 and (passes[0].tile_width, passes[0].tile_height) == (1344, 768) and passes[0].tile_overlap == 96   # 16:9 canvas (area cap)
    g = compute_grid(2048, 1152, 1344, 768, 96, passes[0].tile_padding, 32)
    assert (g.cols, g.rows) == (2, 2)
    big = phase_passes(1376, 768, 3840, 2176, info, 3.0, native_first=False, tile_shape=TILE_SHAPES[1])
    g = compute_grid(3840, 2176, big[0].tile_width, big[0].tile_height, 96, big[0].tile_padding, 32)
    assert (g.cols, g.rows) == (3, 4)   # 3840x2176 with 1344x768 tiles and 96 overlap
    # a target smaller than the canvas: one whole-frame tile
    small = phase_passes(1376, 768, 1024, 576, info, 1.5, native_first=False, tile_shape=TILE_SHAPES[1])
    assert (small[0].tile_width, small[0].tile_height) == (1024, 576) and small[0].tile_overlap == 0
    # LTX keeps square tiles
    ltx = detect(fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx"))
    sq = phase_passes(2048, 1152, 2048, 1152, ltx, 1.5, native_first=False, tile_shape=TILE_SHAPES[1])
    assert (sq[0].tile_width, sq[0].tile_height) == (1024, 1024)
    assert nodes.BSVideoRefinePhase.INPUT_TYPES()["optional"]["tile_shape"][0] == TILE_SHAPES


def test_phase_upscale_method_is_plumbed(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    passes = phase_passes(864, 480, 2560, 1408, info, 1.5, upscale_method="bicubic")
    assert passes and all(p.upscale_method == "bicubic" for p in passes)
    assert nodes.BSVideoRefinePhase.INPUT_TYPES()["optional"]["upscale_method"][1]["default"] == "lanczos"


def test_lora_below_grid_warning(fake):
    from bs_video_tiled_refine.sampling import has_lora
    clip = fake.block_constant_clip(22, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    assert not has_lora(model)
    model.patches = {"diffusion_model.blocks.0.attn.q.weight": [("lora", None)]}
    assert has_lora(model)

    def run(**kw):
        params = RefineParams(upscale_by=1.0, tile_width=64, tile_height=64, tile_overlap=16, tile_padding=0, tiled_vae=False, color_fix="none", **kw)
        return VideoTiledRefiner(model, vae, _cond(), _cond(), identity_sampler, None, params, image=clip).run()[2]
    low = run(start_sigma=0.55, refine_steps=6)                         # model_curve: evaluations at 0.55 ... 0.16
    assert "WARNING: a LoRA is applied and 6 of 6 model evaluations fall below sigma 0.632" in low and "distilled_8" in low
    ok = run(start_sigma=0.9, refine_steps=2, scheduler="distilled_8")  # on the grid: no warning
    assert "WARNING" not in ok
    high = run(start_sigma=0.947, refine_steps=8)                       # the user's phase-1 recipe: only the last evaluation (0.49) is below
    assert "1 of 8 model evaluations fall below" in high
    model.patches = {}
    assert "WARNING" not in run(start_sigma=0.55, refine_steps=6)       # no LoRA: nothing to say


def test_scheduler_list_follows_this_comfyui(fake, monkeypatch):
    import importlib
    import comfy.samplers
    from bs_video_tiled_refine import sigmas as sig_mod
    # without the core list: the built-in names
    assert sig_mod.available_schedulers() == sig_mod.CORE_SCHEDULERS
    # with it (including whatever a custom pack registered, e.g. RES4LYF's beta57)
    monkeypatch.setattr(comfy.samplers, "SCHEDULER_NAMES", ["simple", "beta", "beta57", "bong_tangent"], raising=False)
    assert sig_mod.available_schedulers() == ["simple", "beta", "beta57", "bong_tangent"]
    reloaded = importlib.reload(sig_mod)
    assert reloaded.SCHEDULER_CHOICES[:3] == ["model_curve", "distilled_8", "distilled_4"]
    assert "beta57" in reloaded.SCHEDULER_CHOICES
    monkeypatch.undo()
    importlib.reload(sig_mod)   # leave the module as the other tests expect it
