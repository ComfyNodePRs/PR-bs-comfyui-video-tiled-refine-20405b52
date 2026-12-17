# SPDX-License-Identifier: GPL-3.0-only
"""Sectioned joint refine: window choice by VRAM budget, temporal sections with a locked overlap, the node."""
import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.nested import is_nested, streams
from bs_video_tiled_refine.planning import attention_factor
from bs_video_tiled_refine.sections import (CONTINUITY_MODES, TEMPORAL_MODES, VRAM_BUDGET_CHOICES, VRAM_BUDGETS, WINDOW_MODES, SectionParams,
                                            choose_windows, guide_window, run_sectioned, section_conditioning, tokens_per_forward,
                                            trim_last_section)


def identity_sampler(latent, noise, mask):
    return latent


def _cond():
    return [[torch.zeros(1, 4, 8), {}]]


def test_tokens_and_attention_factor(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    assert tokens_per_forward(1344, 768, 37, info) == 37 * 42 * 24          # 124 frames, native canvas: 37,296 tokens
    assert tokens_per_forward(1920, 1088, 107, info) == 107 * 60 * 34       # the user's 362-frame whole-latent run: 218k
    assert attention_factor(16_000) == pytest.approx(1.0, abs=0.01)         # calibration point of seconds_per_unit
    assert attention_factor(108_000) == pytest.approx(1.77, abs=0.03)       # measured 0.261 / 0.147 on the user's 4090


def test_choose_windows_fewest_within_budget(fake):
    info = detect(fake.fake_h3_model(), fake.FakeVideoVAE())
    lat = 37  # 124 frames
    # 1920x1088: the whole frame is 37 x 60 x 34 = 75,480 tokens: fits "normal" (80k) as ONE window
    one = choose_windows(1920, 1088, info, lat, VRAM_BUDGETS["normal: 80k tokens per forward"])
    assert (one.cols, one.rows, one.win_w, one.win_h, one.overlap) == (1, 1, 1920, 1088, 0)
    # "conservative" (40k): two windows side by side of 1024x1088 (128 overlap), 37 x 32 x 34 = 40,256 > 40k -> needs 3+
    con = choose_windows(1920, 1088, info, lat, 40_000, 128)
    assert con.count >= 3 and con.tokens <= 40_000
    # 2560x1440 at "high" (120k): whole frame = 37 x 80 x 45 = 133k -> 2 windows
    two = choose_windows(2560, 1440, info, lat, 120_000, 128)
    assert two.count == 2 and two.tokens <= 120_000 and two.overlap == 128
    assert two.cols * two.win_w - (two.cols - 1) * two.overlap >= 2560 and two.rows * two.win_h - (two.rows - 1) * two.overlap >= 1440
    # unlimited: always one window
    assert choose_windows(3840, 2176, info, 107, 0).count == 1
    # native canvas mode: 1344x768 windows, 2x2 at 1920x1088, budget note when above
    nat = choose_windows(1920, 1088, info, lat, 40_000, 128, WINDOW_MODES[1])
    assert (nat.win_w, nat.win_h, nat.cols, nat.rows) == (1344, 768, 2, 2) and nat.tokens == 37 * 42 * 24 and "native canvas" in nat.note
    assert "ABOVE the budget" in choose_windows(1920, 1088, info, lat, 20_000, 128, WINDOW_MODES[1]).note
    with pytest.raises(ValueError):
        choose_windows(1920, 1088, info, lat, 500, 128)
    assert VRAM_BUDGET_CHOICES[-1].startswith("unlimited")


def _run(fake, clip, **kw):
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    params = SectionParams(temporal_mode=TEMPORAL_MODES[1], **kw)
    return run_sectioned(model, vae, _cond(), _cond(), identity_sampler, clip, info, params), model, vae


def test_sections_with_locked_overlap_are_identity_on_the_fake_stack(fake):
    clip = fake.block_constant_clip(56, 64, 96)   # 56 frames -> 3 sections of 22 with overlap 5 on the H3 grid
    fake.SAMPLE_LOG.clear()
    fake.UNLOADS.clear()
    res, model, vae = _run(fake, clip, section_frames=22, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.6, steps=2,
                           tiled_vae=False, seed=3)
    assert res.frames.shape == clip.shape and torch.allclose(res.frames, clip, atol=1e-4)
    assert res.sections == len(fake.SAMPLE_LOG) >= 3 and res.windows == 1
    assert len(fake.UNLOADS) == 1 + 2 * res.sections   # the initial flush + one before every VAE encode and decode
    assert "first 5 frames locked (2 latent frames)" in res.report and "denoise 0.6 on this model's curve = start_sigma 0.9474" in res.report
    # the second section's mask locks the first 2 latent frames of the video stream and the whole audio stream
    second = fake.SAMPLE_LOG[1]
    assert is_nested(second["latent"]) and is_nested(second["mask"])
    vm, am = streams(second["mask"])
    assert torch.all(vm[:, :, :2] == 0) and torch.all(vm[:, :, 2:] == 1) and torch.all(am == 0)
    first = fake.SAMPLE_LOG[0]
    assert torch.all(streams(first["mask"])[0] == 1)
    # sections after the first carry the previous refined overlap as a clean H3 guide clip (5 frames = 2 tokens) at index 0
    assert "H3 guide:" in res.report and "guide clip: 5 refined frames -> 2 clean keyframe tokens at section frame 0" in res.report
    kfs = second["conds"]["positive"][0]["minimax_keyframes"]
    assert len(kfs) == 1 and kfs[0]["resolved_frame_index"] == 0 and tuple(kfs[0]["latent"].shape) == (1, 24, 2, 4, 6)
    assert torch.equal(kfs[0]["latent"], second["conds"]["negative"][0]["minimax_keyframes"][0]["latent"])
    assert first["conds"]["positive"][0].get("minimax_keyframes") is None
    # each section carries its own seed and the 2-step schedule from sigma 0.947
    assert [e["seed"] for e in fake.SAMPLE_LOG] == [3, 100003, 200003][:len(fake.SAMPLE_LOG)]
    assert all(e["sigmas"].shape[-1] == 3 and abs(e["sigmas"][0].item() - 0.9474) < 1e-3 for e in fake.SAMPLE_LOG)


def test_sections_crossfade_and_hard_cut(fake):
    clip = fake.block_constant_clip(39, 64, 96)   # 39 = 22 + 22 - 5
    for mode in (CONTINUITY_MODES[1], CONTINUITY_MODES[2]):
        res, _, _ = _run(fake, clip, section_frames=22, section_overlap=5, continuity=mode, vram_budget=VRAM_BUDGET_CHOICES[-1],
                         denoise=0.5, steps=1, tiled_vae=False)
        assert torch.allclose(res.frames, clip, atol=1e-4) and res.sections == 2
        assert ("crossfade over 5 frames" in res.report) == (mode == CONTINUITY_MODES[1])


def test_sections_windows_and_dry_run(fake):
    clip = fake.block_constant_clip(22, 64, 128)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    # 128x64 px at 22 frames = 7 latent frames: whole frame = 7 x 4 x 2 = 56 tokens; a budget of 30 forces 2 windows
    lat = 7
    assert tokens_per_forward(128, 64, lat, info) == 56
    wp = choose_windows(128, 64, info, lat, 30, 32)
    assert wp.count == 3 and wp.tokens <= 30   # 2 windows would be 96x64 = 42 tokens, so 3 of 64x64 (28 tokens)
    fake.SAMPLE_LOG.clear()
    res = run_sectioned(model, vae, _cond(), _cond(), identity_sampler, clip, info,
                        SectionParams(temporal_mode=TEMPORAL_MODES[1], section_frames=22, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                                      dry_run=True, flush_first=False))
    assert torch.equal(res.frames, clip) and "dry run" in res.report and not fake.SAMPLE_LOG and res.planned_seconds > 0
    with pytest.raises(ValueError, match="multiples of 32"):
        run_sectioned(model, vae, _cond(), _cond(), identity_sampler, clip[:, :60], info, SectionParams(temporal_mode=TEMPORAL_MODES[1], dry_run=True))
    with pytest.raises(ValueError):
        run_sectioned(model, vae, _cond(), _cond(), identity_sampler, clip, info, SectionParams(temporal_mode=TEMPORAL_MODES[1], continuity="bogus", dry_run=True))


def test_sectioned_node(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("bs_video_tiled_refine.stages.STAGE_DIR", str(tmp_path / "stages"))
    clip = fake.block_constant_clip(39, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    image, report, sections, windows = nodes.BSVideoSectionedRefine().refine(
        model, vae, _cond(), _cond(), identity_sampler, clip, 22, 5, CONTINUITY_MODES[0], VRAM_BUDGET_CHOICES[-1], WINDOW_MODES[0], 128,
        0.6, 0.0, 2, "model_curve", 1.0, "pyramid", 0, "auto", False, False, stage_prefix="sec", tiled_vae=False,
        temporal_mode=TEMPORAL_MODES[1])   # temporal_mode is the LAST optional: adding it never shifts a saved node's widgets
    assert image.shape == clip.shape and sections == 2 and windows == 1 and "saved stage 'sec_sec01'" in report
    assert sorted(p.name for p in (tmp_path / "stages").iterdir()) == ["sec_sec01.safetensors", "sec_sec02.safetensors"]
    spec = nodes.BSVideoSectionedRefine.INPUT_TYPES()
    assert spec["required"]["vram_budget"][0] == VRAM_BUDGET_CHOICES and spec["required"]["continuity"][0] == CONTINUITY_MODES
    assert nodes.BSVideoSectionedRefine.RETURN_NAMES == ("image", "report", "sections", "windows")


def test_last_section_is_shortened_to_the_remainder(fake):
    from bs_video_tiled_refine.families import Family
    from bs_video_tiled_refine.frame_grid import plan_temporal_chunks
    # the user's 4K run: 362 frames in 124 / 22 sections
    chunks = plan_temporal_chunks(362, 124, 22, Family.H3, 4)
    assert [(c.start, c.end, c.overlap_prev) for c in chunks] == [(0, 124, 0), (102, 226, 22), (204, 328, 22), (238, 362, 90)]
    trimmed = trim_last_section(chunks, 362, 22, Family.H3, 4)
    assert [(c.start, c.end, c.overlap_prev) for c in trimmed] == [(0, 124, 0), (102, 226, 22), (204, 328, 22), (306, 362, 22)]
    assert trimmed[-1].length == 56  # 17*3 + 5: grid valid, 34 new frames + 22 locked instead of 34 + 90
    # nothing to do when the last chunk already has the normal overlap, or with a single chunk
    even = plan_temporal_chunks(226, 124, 22, Family.H3, 4)
    assert trim_last_section(even, 226, 22, Family.H3, 4) == even
    assert trim_last_section(plan_temporal_chunks(124, 124, 22, Family.H3, 4), 124, 22, Family.H3, 4)[0].length == 124
    # the run reports it and still returns exactly the input on the fake stack
    clip = fake.block_constant_clip(90, 64, 96)   # 90 = 17*5 + 5; sections 39 / 5: 0-39, 34-73, then the pinned 51-90 (22 locked) -> 68-90 (5 locked)
    res, _, _ = _run(fake, clip, section_frames=39, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1, tiled_vae=False)
    assert torch.allclose(res.frames, clip, atol=1e-4) and "(last one 22)" in res.report and res.section_ranges == [(0, 39), (34, 73), (68, 90)]
    with_flush_off = _run(fake, clip, section_frames=39, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                          tiled_vae=False, free_vram_before_vae=False)[0]
    assert "VRAM is emptied" not in with_flush_off.report


def test_section_conditioning_reindexes_keyframes(fake):
    kf_a = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 4, 6)}       # whole-clip first frame
    kf_b = {"resolved_frame_index": 130, "latent": torch.ones(1, 24, 1, 4, 6)}      # inside the second section (102-226) only
    kf_c = {"resolved_frame_index": 110, "latent": torch.ones(1, 24, 1, 4, 6)}      # inside the second section but under its 22-frame guide
    cond = [[torch.zeros(1, 4, 8), {"minimax_keyframes": [kf_a, kf_b, kf_c], "other": 1}]]
    sec1 = section_conditioning(cond, 0, 124)
    assert [k["resolved_frame_index"] for k in sec1[0][1]["minimax_keyframes"]] == [0, 110] and sec1[0][1]["other"] == 1
    guide = torch.full((1, 24, 7, 4, 6), 0.5)
    sec2 = section_conditioning(cond, 102, 226, guide)
    kfs = sec2[0][1]["minimax_keyframes"]
    assert kfs[0]["resolved_frame_index"] == 0 and kfs[0]["latent"] is guide          # the guide leads
    assert [k["resolved_frame_index"] for k in kfs[1:]] == [28]                         # 130 - 102 kept; 110 - 102 = 8 lies under the guide and is dropped
    assert section_conditioning(cond, 300, 362)[0][1]["minimax_keyframes"] is None      # nothing in range
    assert cond[0][1]["minimax_keyframes"][0]["resolved_frame_index"] == 0               # the input is untouched
    # guide off, or crossfade: no keyframes are added
    clip = fake.block_constant_clip(39, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    from bs_video_tiled_refine.adapters import detect
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                  SectionParams(temporal_mode=TEMPORAL_MODES[1], section_frames=22, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1, tiled_vae=False,
                                h3_guide=False, flush_first=False))
    assert all(e["conds"]["positive"][0].get("minimax_keyframes") is None for e in fake.SAMPLE_LOG)
    fake.SAMPLE_LOG.clear()
    res = run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                        SectionParams(temporal_mode=TEMPORAL_MODES[1], section_frames=22, section_overlap=5, continuity=CONTINUITY_MODES[1], vram_budget=VRAM_BUDGET_CHOICES[-1],
                                      denoise=0.5, steps=1, tiled_vae=False, flush_first=False))
    assert "H3 guide needs continuity = lock overlap" in res.report
    assert all(e["conds"]["positive"][0].get("minimax_keyframes") is None for e in fake.SAMPLE_LOG)


def test_overlap_is_crossfaded_and_noise_is_shared(fake):
    """The section join: with a sampler that gives each section a different bias, the old hard cut left a step exactly at
    the end of the overlap (what the user saw as a content jump); the crossfade spreads it over the overlap frames."""
    from bs_video_tiled_refine.adapters import detect
    from bs_video_tiled_refine.nested import is_nested, make_nested, streams
    clip = fake.block_constant_clip(39, 64, 96) * 0.5          # sections 0-22 and 17-39, overlap 5
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    calls = {"n": 0}

    def biased_sampler(latent, noise, mask):
        """Each section paints a flat, slightly different value: the worst case for a join (no shared structure at all)."""
        calls["n"] += 1
        v, a = streams(latent)
        return make_nested([torch.full_like(v, 0.6 + 0.1 * (calls["n"] - 1)), a])

    def run(**kw):
        calls["n"] = 0
        fake.SAMPLE_LOG.clear()
        p = dict(section_frames=22, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1, tiled_vae=False,
                 flush_first=False, seed=11)
        p.update(kw)
        return run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], biased_sampler, clip, info, SectionParams(temporal_mode=TEMPORAL_MODES[1], **p))

    def steps_of(frames):
        v = frames.mean(dim=(1, 2, 3))
        return (v[1:] - v[:-1]).abs()

    res = run()
    assert res.sections == 2
    steps = steps_of(res.frames)
    assert res.frames[:17].mean() == pytest.approx(0.6, abs=1e-4) and res.frames[22:].mean() == pytest.approx(0.7, abs=1e-4)
    assert steps.max().item() < 0.03, f"a hard step survives at frame {int(steps.argmax()) + 1}"   # 0.1 spread over 5 frames
    assert "crossfaded over the last 5" in res.report
    # hard cut keeps the old behaviour: the whole 0.1 difference lands between frames 21 and 22 (the end of the overlap)
    cut = run(continuity=CONTINUITY_MODES[2])
    cut_steps = steps_of(cut.frames)
    assert cut_steps.max().item() > 0.09 and int(cut_steps.argmax()) + 1 == 22
    # overlap_blend: the fade happens in the last N frames only, the rest of the overlap stays on the previous section
    short = run(overlap_blend=2)
    sv = short.frames.mean(dim=(1, 2, 3))
    assert sv[:20].max().item() == pytest.approx(0.6, abs=1e-4) and sv[22:].min().item() == pytest.approx(0.7, abs=1e-4)
    assert steps_of(short.frames).max().item() == pytest.approx(0.1 / 3, abs=1e-3) and "crossfaded over the last 2" in short.report

    # shared noise: the tokens two sections share get the SAME noise (section 2 starts 5 tokens into the field)
    res = run()
    n1, n2 = fake.SAMPLE_LOG[0]["noise"], fake.SAMPLE_LOG[1]["noise"]
    assert is_nested(n1) and is_nested(n2)
    v1, v2 = streams(n1)[0], streams(n2)[0]
    assert v1.shape[2] == v2.shape[2] == 7 and torch.equal(v1[:, :, 5:7], v2[:, :, 0:2])
    assert "shared noise: one 12-frame latent noise field" in res.report
    # off: independent noise per section, nothing shared
    off = run(shared_noise=False)
    v1, v2 = streams(fake.SAMPLE_LOG[0]["noise"])[0], streams(fake.SAMPLE_LOG[1]["noise"])[0]
    assert not torch.equal(v1[:, :, 5:7], v2[:, :, 0:2]) and "shared noise" not in off.report
    assert nodes.BSVideoSectionedRefine.INPUT_TYPES()["optional"]["shared_noise"][1]["default"] is True


def test_guide_window_lengths(fake):
    # H3 guide clips are 17k+5 frames long and start on a 17-frame block
    assert guide_window(22, 0) == (0, 22) and guide_window(22, 22) == (0, 22) and guide_window(22, 30) == (0, 22)
    assert guide_window(22, 5) == (17, 5) and guide_window(22, 10) == (17, 5) and guide_window(22, 21) == (17, 5)
    assert guide_window(39, 5) == (34, 5) and guide_window(39, 22) == (17, 22)
    assert guide_window(0, 5) == (0, 0)
    assert guide_window(22, 3) == (0, 22)       # nothing valid that short: the whole overlap
    # a short guide really lands at the end of the overlap, with fewer tokens
    from bs_video_tiled_refine.adapters import detect
    clip = fake.block_constant_clip(56, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    res = run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                        SectionParams(temporal_mode=TEMPORAL_MODES[1], section_frames=39, section_overlap=22, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                                      tiled_vae=False, flush_first=False, h3_guide_frames=5))
    assert "5 of the 22 overlap frames" in res.report and "guide clip: 5 refined frames -> 2 clean keyframe tokens at section frame 17" in res.report
    kfs = fake.SAMPLE_LOG[1]["conds"]["positive"][0]["minimax_keyframes"]
    assert len(kfs) == 1 and kfs[0]["resolved_frame_index"] == 17 and int(kfs[0]["latent"].shape[2]) == 2


def test_section_time_and_one_section_hint(fake):
    from bs_video_tiled_refine.adapters import detect
    clip = fake.block_constant_clip(39, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    res = run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                        SectionParams(temporal_mode=TEMPORAL_MODES[1], section_frames=22, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                                      tiled_vae=False, flush_first=False))
    # the per-section time is a real duration again (it used to print the machine's uptime: t_sec was overwritten by a token count)
    for line in res.report.splitlines():
        if "section" in line and " done in " in line:
            assert "h " not in line.split(" done in ")[1], line
    assert "NOTE: this clip (39 frames) fits H3's trained range in ONE section" in res.report and "no temporal join at all" in res.report
    # one section: no note, no join
    one = run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                        SectionParams(temporal_mode=TEMPORAL_MODES[1], section_frames=39, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                                      tiled_vae=False, flush_first=False))
    assert one.sections == 1 and "NOTE:" not in one.report and "crossfaded" not in one.report


def test_joint_temporal_windows_have_no_join(fake):
    """The default mode: one sampling of the whole clip, temporal windows fused at every step by the context handler."""
    from bs_video_tiled_refine.adapters import detect
    clip = fake.block_constant_clip(56, 64, 96)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    res = run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                        SectionParams(section_frames=22, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                                      tiled_vae=False, flush_first=False))
    assert res.sections == 1 and len(fake.SAMPLE_LOG) == 1            # ONE sampling for the whole clip
    assert torch.allclose(res.frames, clip, atol=1e-4) and res.frames.shape == clip.shape
    assert "JOINT temporal windows" in res.report and "no join to hide" in res.report
    assert "3 temporal window(s) of 7 latent frames (22 frames) overlapping by 2" in res.report
    assert "1 x 3 window(s) (1 spatial x 3 temporal)" in res.report
    # nothing of the sequential machinery is mentioned
    for word in ("locked", "crossfaded", "H3 guide", "NOTE: this clip"):
        assert word not in res.report, word
    # the handler really got the temporal tile
    handler = fake.SAMPLE_LOG[0]["model"].model_options["context_handler"]
    assert handler.temporal_tile == 7 and handler.temporal_overlap == 2
    # a clip that fits one temporal window needs no windowing at all
    fake.SAMPLE_LOG.clear()
    one = run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                        SectionParams(section_frames=56, section_overlap=5, vram_budget=VRAM_BUDGET_CHOICES[-1], denoise=0.5, steps=1,
                                      tiled_vae=False, flush_first=False))
    assert one.sections == 1 and "JOINT" not in one.report
    with pytest.raises(ValueError, match="temporal_mode"):
        run_sectioned(model, vae, [[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]], identity_sampler, clip, info,
                      SectionParams(temporal_mode="bogus", dry_run=True))
