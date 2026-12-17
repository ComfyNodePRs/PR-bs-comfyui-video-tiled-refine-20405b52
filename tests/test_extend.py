# SPDX-License-Identifier: GPL-3.0-only
"""Video Continue: the pass plan, the chained passes with a locked clip-aligned context, the shared conditioning, audio, the node."""
import sys
import types

import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.bridge import GUIDE_ON
from bs_video_tiled_refine.extend import (EXTEND_CONTEXT_CHOICES, ORDER_RANDOM, ORDER_SEQUENTIAL, ORDER_SHUFFLE, REF_SETS_TYPE, XREF_FRAME,
                                          XREF_MODES, XREF_NONE, XREF_TAIL, XREF_WHOLE, ExtendParams, describe_reference_set, make_conditioning_set,
                                          make_reference_set,
                                          motion_segment, pass_set_index, plan_extend, run_extend, scale_clip)
from bs_video_tiled_refine.nested import streams
from bs_video_tiled_refine.sections import VRAM_BUDGET_CHOICES


def identity_sampler(latent, noise, mask):
    return latent


def _cond(extra=None):
    return [[torch.zeros(1, 4, 8), dict(extra or {})]]


def test_plan_extend():
    p = plan_extend(124, 1440, 17, 124)                                  # 5 s -> 60 s: 13 passes of 107 new frames
    assert p.context == 17 and len(p.passes) == 13 and all(x.total == 124 for x in p.passes[:-1])
    assert p.passes[0].start == 107 and p.passes[0].junction == 124 and p.passes[0].new == 107 and p.passes[0].tokens == 37
    assert p.passes[1].start == 124 + 107 - 17 and p.passes[-1].total <= 124 and p.final_frames >= 1440
    assert "13 pass(es)" in p.describe() and "cropped to the target 1440 (60.0 s)" in p.describe()
    p = plan_extend(34, 56, 17, 56)                                      # one short pass: 17 context + 39 new -> 73, cropped to 56
    assert len(p.passes) == 1 and p.passes[0].total == 39 and p.passes[0].new == 22 and p.final_frames == 56
    p = plan_extend(100, 90, 17, 124)                                    # already long enough
    assert not p.passes and "nothing to generate" in p.describe()
    p = plan_extend(124, 400, 40, 277)                                   # context snaps DOWN to 34, generation to 277
    assert p.context == 34 and p.passes[0].total == 277 and p.passes[0].new == 243
    with pytest.raises(ValueError, match="at least"):
        plan_extend(124, 400, 34, 34)
    with pytest.raises(ValueError, match="the context needs"):
        plan_extend(10, 400, 17, 124)
    # dealing reference sets to passes
    assert [pass_set_index(k, 3, ORDER_SEQUENTIAL, 5) for k in range(7)] == [0, 1, 2, 0, 1, 2, 0]
    rnd = [pass_set_index(k, 3, ORDER_RANDOM, 5) for k in range(20)]
    assert set(rnd) <= {0, 1, 2} and rnd == [pass_set_index(k, 3, ORDER_RANDOM, 5) for k in range(20)] and rnd != [pass_set_index(k, 3, ORDER_RANDOM, 6) for k in range(20)]
    shf = [pass_set_index(k, 3, ORDER_SHUFFLE, 5) for k in range(9)]
    assert sorted(shf[:3]) == [0, 1, 2] and sorted(shf[3:6]) == [0, 1, 2] and sorted(shf[6:]) == [0, 1, 2]
    assert pass_set_index(4, 1, ORDER_RANDOM, 5) == 0


def _params(**kw):
    base = dict(width=96, height=64, context=EXTEND_CONTEXT_CHOICES[0], generation_frames=56, total_seconds=5.0, steps=2,
                vram_budget=VRAM_BUDGET_CHOICES[-1], tiled_vae=False, flush_first=False, add_current_tail=False, motion_scale=1.0)   # the source tail, full-size refs unless a test says otherwise
    base.update(kw)
    return ExtendParams(**base)


def test_extend_chains_passes_with_a_locked_context(fake):
    src = fake.block_constant_clip(34, 64, 96, seed=1)                   # 34 frames -> 120 (5 s): passes of 56 = 17 context + 39 new
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params())
    plan = res.plan
    assert plan.target_frames == 120 and len(plan.passes) == 3 and [p.new for p in plan.passes] == [39, 39, 22]   # 34 + 39 + 39 = 112, then 22 -> 134, cropped
    assert res.frames.shape == (120, 64, 96, 3) and res.new_frames.shape[0] == 86 and len(fake.SAMPLE_LOG) == 3
    assert torch.allclose(res.frames[:34], src, atol=1e-4)               # the source survives (its tail replaced by an exact round trip)
    # every pass: the first 5 tokens locked, the rest free; seeds per pass; sigma 1.0 first
    for k, e in enumerate(fake.SAMPLE_LOG):
        vm, am = streams(e["mask"])
        assert torch.all(vm[:, :, :5] == 0) and torch.all(vm[:, :, 5:] == 1) and torch.all(am == 1)
        assert e["seed"] == k * 100000 and e["sigmas"][0].item() == 1.0
        assert e["conds"]["positive"][0].get("minimax_keyframes") is None            # guides off by default
    assert streams(fake.SAMPLE_LOG[0]["latent"])[0].shape[2] == 17 and streams(fake.SAMPLE_LOG[2]["latent"])[0].shape[2] == 12   # 56 and 39 frames
    # the identity sampler hands back the encoded working clip: with block-constant frames every pass's context round-trips exactly
    assert "3 pass(es)" in res.report and "join at frame 34" in res.report and "pass 1: join step" in res.report
    assert "continuity check" in res.report and "34 source frames + 86 generated = 120 frames (5.0 s)" in res.report
    assert "reference rows: none" in res.report and res.audio is None
    # guides on: a 5-frame keyframe clip at 0 in every pass
    fake.SAMPLE_LOG.clear()
    run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(h3_guide=GUIDE_ON))
    kfs = fake.SAMPLE_LOG[1]["conds"]["positive"][0]["minimax_keyframes"]
    assert [(k["resolved_frame_index"], int(k["latent"].shape[2])) for k in kfs] == [(0, 2)]
    # dry run: the plan only, the source with its last frame held
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(dry_run=True))
    assert not fake.SAMPLE_LOG and res.frames.shape[0] == 120 and torch.equal(res.frames[40], src[-1]) and "dry run" in res.report
    with pytest.raises(ValueError, match="auto_resize"):
        run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(width=128))
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(width=128, auto_resize=True, dry_run=True))
    assert res.frames.shape[2] == 128


def test_extend_audio_is_continued(fake):
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae, avae = fake.fake_h3_model(), fake.FakeVideoVAE(), fake.FakeAudioVAE()
    info = detect(model, vae)
    sr = avae.audio_sample_rate
    audio = fake.token_constant_audio(34, sr, seed=3)
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(), audio_vae=avae, audio=audio)
    e = fake.SAMPLE_LOG[0]
    vm, am = streams(e["mask"])
    assert am.shape[-1] == 93 and torch.all(am[..., :28] == 0) and torch.all(am[..., 28:] == 1)     # 17 frames = 28 audio tokens locked
    out = res.audio
    L_src = round(34 / 24 * sr)
    assert out["sample_rate"] == sr and out["waveform"].shape == (1, 2, round(120 / 24 * sr))
    assert torch.allclose(out["waveform"][..., :L_src], audio["waveform"])                            # the source soundtrack, untouched
    assert torch.all(out["waveform"][..., L_src + avae.hop:] == 0)                                    # identity: the continuation stayed silent
    assert "every pass locks the audio of its context frames" in res.report


class _FakeRefNode:
    calls = []

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None, ref_images=None, ref_videos=None,
                ref_video_audios=None, ref_audios=None):
        cls.calls.append(dict(clip=clip, prompt=prompt, width=width, height=height, length=length, ref_images=ref_images, ref_videos=ref_videos,
                              ref_video_audios=ref_video_audios, ref_audios=ref_audios))
        refs = [{"kind": "image", "latent_h": height // 16, "latent_w": width // 16, "latent": None} for _ in (ref_images or {})]
        refs += [{"kind": "video", "latent_t": 2, "latent_h": height // 16, "latent_w": width // 16, "latent": None} for _ in (ref_videos or {})]
        return ([[torch.zeros(1, 4, 8), {"minimax_refs": refs} if refs else {}]], {"samples": None})


def test_extend_builds_one_conditioning_for_every_pass(fake, monkeypatch):
    pkg = types.ModuleType("comfy_extras")
    mod = types.ModuleType("comfy_extras.nodes_minimax_h3")
    mod.MiniMaxH3ReferenceToVideo = _FakeRefNode
    monkeypatch.setitem(sys.modules, "comfy_extras", pkg)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", mod)
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    with pytest.raises(ValueError, match="connect `positive`"):
        run_extend(model, vae, None, None, identity_sampler, src, info, _params())
    _FakeRefNode.calls.clear()
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(prompt="a street", reference_mode=XREF_TAIL, ref_tail_frames=56), clip="CLIP")
    assert len(_FakeRefNode.calls) == 1 and len(fake.SAMPLE_LOG) == 3                                # built ONCE, three passes
    call = _FakeRefNode.calls[0]
    assert call["clip"] == "CLIP" and (call["width"], call["height"], call["length"]) == (96, 64, 56)
    assert torch.equal(call["ref_images"]["ref_image_0"][0], src[-1]) and call["ref_videos"]["ref_video_0"].shape[0] == 22
    assert call["prompt"].startswith("a street") and "<Picture 1>" in call["prompt"] and "<Video 1>" in call["prompt"]
    assert "built once and shared by every pass" in res.report and "its last 22 frames as reference video" in res.report
    assert all(e["conds"]["positive"][0]["minimax_refs"] for e in fake.SAMPLE_LOG)
    run_extend(model, vae, None, None, identity_sampler, src, info, _params(reference_mode=XREF_WHOLE, dry_run=True), clip="CLIP")
    assert _FakeRefNode.calls[-1]["ref_videos"]["ref_video_0"].shape[0] == 34
    run_extend(model, vae, None, None, identity_sampler, src, info, _params(reference_mode=XREF_FRAME, dry_run=True), clip="CLIP")
    assert _FakeRefNode.calls[-1]["ref_videos"] is None
    run_extend(model, vae, None, None, identity_sampler, src, info, _params(reference_mode=XREF_NONE, prompt="p", dry_run=True), clip="CLIP")
    assert _FakeRefNode.calls[-1]["ref_images"] is None and _FakeRefNode.calls[-1]["prompt"] == "p"
    assert XREF_MODES[2] == XREF_TAIL


def test_continue_node(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("bs_video_tiled_refine.stages.STAGE_DIR", str(tmp_path / "stages"))
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    spec = nodes.BSVideoContinue.INPUT_TYPES()
    assert spec["required"]["context"][0] == EXTEND_CONTEXT_CHOICES and spec["required"]["total_seconds"][1]["default"] == 60.0
    assert spec["required"]["generation_frames"][1]["default"] == 124 and spec["required"]["steps"][1]["default"] == 4
    assert "positive" in spec["optional"] and spec["optional"]["reference_mode"][0] == XREF_MODES
    assert nodes.BSVideoContinue.VALIDATE_INPUTS("short: whatever") is True and "context must be" in nodes.BSVideoContinue.VALIDATE_INPUTS("bogus")
    assert nodes.BSVideoContinue.RETURN_NAMES == ("image", "audio", "new_frames", "report", "passes")
    assert "video" in spec["optional"] and "video" not in spec["required"]
    image, audio, new, report, passes = nodes.BSVideoContinue().extend(
        model, vae, identity_sampler, 96, 64, False, EXTEND_CONTEXT_CHOICES[0], 17, 56, 5.0, 2, "simple", 1.0, 5, VRAM_BUDGET_CHOICES[-1],
        False, False, video=src, positive=_cond(), stage_prefix="ext", tiled_vae=False)
    assert image.shape[0] == 120 and audio is None and new.shape[0] == 86 and passes == 3
    assert "saved stage 'ext_pass01'" in report and (tmp_path / "stages" / "ext_pass03.safetensors").exists()
    assert "BSVideoContinue" in nodes.NODE_CLASS_MAPPINGS and "Video Continue" in nodes.NODE_DISPLAY_NAME_MAPPINGS["BSVideoContinue"]


def _fake_ref_module(monkeypatch):
    pkg = types.ModuleType("comfy_extras")
    mod = types.ModuleType("comfy_extras.nodes_minimax_h3")
    mod.MiniMaxH3ReferenceToVideo = _FakeRefNode
    monkeypatch.setitem(sys.modules, "comfy_extras", pkg)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", mod)


def test_extend_current_tail_is_rebuilt_every_pass(fake, monkeypatch):
    _fake_ref_module(monkeypatch)
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    _FakeRefNode.calls.clear()
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(prompt="a street", add_current_tail=True, ref_tail_frames=22), clip="CLIP")
    assert len(_FakeRefNode.calls) == 3 and len(fake.SAMPLE_LOG) == 3                                   # one conditioning per pass
    c1, c2, c3 = _FakeRefNode.calls
    # the ORIGINAL reference (the source tail) stays in every pass as <Video 1>; the current tail is ADDED as <Video 2> from pass 2 on
    assert len(c1["ref_videos"]) == 1 and torch.equal(c1["ref_videos"]["ref_video_0"], src[-22:])       # pass 1: the current tail IS the source tail
    assert len(c2["ref_videos"]) == 2 and torch.equal(c2["ref_videos"]["ref_video_0"], src[-22:]) and c2["ref_videos"]["ref_video_1"].shape[0] == 22
    assert "<Video 1> shows the camera's speed" in c2["prompt"] and "<Video 2> is the shot as it is right now" in c2["prompt"]
    assert "CURRENT tail is added as one more reference video every pass" in res.report and "pass 2/3" in res.report
    assert "the clip's current tail (22 frames) as one more reference video" in res.report
    # from scratch: no video at all. Pass 1 has no context and no tail; the passes after it continue the generated clip
    _FakeRefNode.calls.clear()
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, None, None, identity_sampler, None, info, _params(prompt="a street", add_current_tail=True, ref_tail_frames=22), clip="CLIP")
    plan = res.plan
    assert plan.source_frames == 0 and [p.context for p in plan.passes] == [0, 17, 17] and [p.total for p in plan.passes] == [56, 56, 56]
    assert "pass 1 generates 56 frames FROM SCRATCH" in plan.describe() and "no video connected" in res.report
    assert res.frames.shape == (120, 64, 96, 3) and res.new_frames.shape[0] == 120
    vm0 = streams(fake.SAMPLE_LOG[0]["mask"])[0]
    vm1 = streams(fake.SAMPLE_LOG[1]["mask"])[0]
    assert torch.all(vm0 == 1) and torch.all(vm1[:, :, :5] == 0) and torch.all(vm1[:, :, 5:] == 1)
    assert _FakeRefNode.calls[0]["ref_videos"] is None and _FakeRefNode.calls[0]["ref_images"] is None      # prompt only for pass 1
    assert _FakeRefNode.calls[1]["ref_videos"]["ref_video_0"].shape[0] == 22 and "from scratch" in res.report


def test_extend_reference_sets_are_dealt_to_the_passes(fake, monkeypatch):
    _fake_ref_module(monkeypatch)
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    img = torch.rand(1, 8, 8, 3)
    snd = {"waveform": torch.zeros(1, 2, 2400), "sample_rate": 24000}
    s1 = make_reference_set("look at the tower <Picture 1>", [img], [], [], [])
    s2 = make_reference_set("", [img, img], [src[:22]], [snd], [snd])
    assert describe_reference_set(s1) == "1 image(s)" and describe_reference_set(s2) == "2 image(s), 1 video(s) (1 with soundtrack), 1 audio(s)"
    assert describe_reference_set(make_reference_set()) == "no material"
    # sequential: pass 1 -> set 1, pass 2 -> set 2, pass 3 -> set 1 (cached: the set node was called twice)
    _FakeRefNode.calls.clear()
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(prompt="node prompt"), clip="CLIP", ref_sets=[s1, s2])
    assert len(fake.SAMPLE_LOG) == 3 and len(_FakeRefNode.calls) == 2
    c1, c2 = _FakeRefNode.calls
    assert c1["prompt"] == "look at the tower <Picture 1>" and len(c1["ref_images"]) == 1 and c1["ref_videos"] is None
    assert c2["prompt"].startswith("node prompt") and "The pictures show" in c2["prompt"] and len(c2["ref_images"]) == 2
    assert c2["ref_videos"]["ref_video_0"].shape[0] == 22 and c2["ref_video_audios"]["ref_video_audio_0"] is snd and c2["ref_audios"]["ref_audio_0"] is snd
    assert "2 reference set(s) dealt to the passes sequential" in res.report and "the positive input is ignored" in res.report
    assert "pass 3/3" in res.report and "references: set 1/2 (1 image(s)) with its own prompt" in res.report
    assert "  set 2: 2 image(s), 1 video(s) (1 with soundtrack), 1 audio(s), the node's prompt" in res.report
    # with the current tail: every pass rebuilds (the tail changes), the tail is the LAST video and the tag names it
    _FakeRefNode.calls.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(add_current_tail=True, ref_tail_frames=22), clip="CLIP", ref_sets=[s2])
    assert len(_FakeRefNode.calls) == 3 and all(len(c["ref_videos"]) == 2 for c in _FakeRefNode.calls)
    assert torch.equal(_FakeRefNode.calls[0]["ref_videos"]["ref_video_1"], src[-22:]) and "<Video 2> is the shot as it is right now" in _FakeRefNode.calls[0]["prompt"]
    assert torch.equal(_FakeRefNode.calls[0]["ref_videos"]["ref_video_0"], s2["videos"][0])              # the set's own video stays first
    assert "the clip's current tail (22 frames) as the last reference video" in res.report
    # random / shuffle reach the passes; sets without clip are refused
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(reference_order=ORDER_SHUFFLE, dry_run=True), clip="CLIP", ref_sets=[s1, s2])
    assert "dealt to the passes shuffle" in res.report
    with pytest.raises(ValueError, match="need the `clip`"):
        run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(dry_run=True), ref_sets=[s1])
    with pytest.raises(ValueError, match="reference_order"):
        run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(reference_order="bogus", dry_run=True))


def test_reference_set_node_chains(fake):
    img = torch.rand(2, 8, 8, 3)
    snd = {"waveform": torch.zeros(1, 2, 2400), "sample_rate": 24000}
    (sets,) = nodes.BSH3ReferenceSet().make(None, image_1=img, prompt="one")
    (sets,) = nodes.BSH3ReferenceSet().make(sets, video_1=img, video_audio_1=snd, audio_1=snd)
    assert len(sets) == 2 and sets[0]["prompt"] == "one" and len(sets[0]["images"]) == 1 and sets[0]["videos"] == []
    assert sets[1]["videos"][0] is img and sets[1]["video_audios"] == [snd] and sets[1]["audios"] == [snd] and sets[1]["prompt"] == ""
    spec = nodes.BSH3ReferenceSet.INPUT_TYPES()
    assert spec["optional"]["previous"][0] == REF_SETS_TYPE and nodes.BSH3ReferenceSet.RETURN_TYPES == (REF_SETS_TYPE,)
    cspec = nodes.BSVideoContinue.INPUT_TYPES()
    assert list(cspec["optional"])[-18:] == ["reference_sets", "reference_order", "add_current_tail", "motion_video", "motion_sync", "motion_start",
                                              "motion_scale", "ref_video_scale", "live_preview", "loop", "loop_fill", "loop_head", "motion_init",
                                              "motion_init_denoise", "motion_init_blur", "motion_init_gray", "motion_reference", "motion_init_sigma"]
    assert cspec["optional"]["motion_scale"][1]["default"] == 0.5 and cspec["optional"]["loop"][1]["default"] is False
    assert cspec["optional"]["add_current_tail"][1]["default"] is True and cspec["optional"]["motion_sync"][1]["default"] is True
    assert "BSH3ReferenceSet" in nodes.NODE_CLASS_MAPPINGS


def test_motion_reference_is_sliced_to_the_timeline(fake, monkeypatch):
    _fake_ref_module(monkeypatch)
    motion = torch.arange(60, dtype=torch.float32)[:, None, None, None].expand(60, 8, 8, 3).contiguous()   # frame i is all i
    # synced: the reference frames of the pass's own output frames, wrapping; not synced: from the start
    seg = motion_segment(motion, 17, 56, True, 0)
    assert seg.shape[0] == 56 and seg[0, 0, 0, 0] == 17 and seg[-1, 0, 0, 0] == (17 + 55) % 60
    assert motion_segment(motion, 17, 56, True, 10)[0, 0, 0, 0] == 27 and torch.equal(motion_segment(motion, 17, 56, False, 0), motion[:56])
    assert torch.equal(motion_segment(motion, 100, 56, False, 5), motion[5:61])
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    _FakeRefNode.calls.clear()
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(prompt="follow"), clip="CLIP", motion_video=motion)
    assert len(_FakeRefNode.calls) == 3                                                                # rebuilt per pass: the segment moves
    plan = res.plan
    for k, c in enumerate(_FakeRefNode.calls):
        p = plan.passes[k]
        seg = c["ref_videos"]["ref_video_1"]                                                            # source tail first, motion second
        assert seg.shape[0] == p.total and seg[0, 0, 0, 0] == p.start % 60 and seg[-1, 0, 0, 0] == (p.start + p.total - 1) % 60
        assert "<Video 2> shows the camera move to follow" in c["prompt"] and "<Video 1> shows the camera's speed" in c["prompt"]
    assert "motion reference video: 60 frames" in res.report and "SLICED to the timeline" in res.report and "looping" in res.report
    assert "the motion reference frames 17-72" not in res.report and "synced to this pass" not in res.report   # no set: the plain description
    assert "the motion reference (synced: 56 frames) as a reference video" in res.report
    # not synced: the same first frames every pass, built once (no current tail here)
    _FakeRefNode.calls.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(prompt="follow", motion_sync=False, motion_start=3), clip="CLIP", motion_video=motion)
    assert len(_FakeRefNode.calls) == 1 and torch.equal(_FakeRefNode.calls[0]["ref_videos"]["ref_video_1"], motion[3:59]) and "repeated" in res.report
    # with a set and the current tail: set video, motion segment, tail - in that order
    s1 = make_reference_set("", [], [src[:22]], [None], [])
    _FakeRefNode.calls.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(add_current_tail=True, ref_tail_frames=22), clip="CLIP",
                     ref_sets=[s1], motion_video=motion)
    c = _FakeRefNode.calls[1]
    assert len(c["ref_videos"]) == 3 and torch.equal(c["ref_videos"]["ref_video_0"], src[:22]) and c["ref_videos"]["ref_video_1"].shape[0] == 56 and c["ref_videos"]["ref_video_2"].shape[0] == 22
    assert "<Video 2> shows the camera move" in c["prompt"] and "<Video 3> is the shot as it is right now" in c["prompt"]
    assert "the motion reference frames" in res.report and "synced to this pass" in res.report
    # a connected positive is one conditioning set: the motion segment (and the tail) join it at the DiT level, unnamed
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(add_current_tail=True, ref_tail_frames=22, motion_scale=1.0),
                     motion_video=motion)
    assert "references: the positive input, shared by every pass; the clip's current tail" in res.report and "motion reference segment is added the same way" in res.report
    b = fake.SAMPLE_LOG[1]["conds"]["positive"][0]["minimax_refs"]
    assert len(b) == 2 and b[0]["latent_t"] == 17 and b[1]["latent_t"] == 7 and "pass 2/3" in res.report and "the positive input + the motion reference frames" in res.report
    assert "reference set 1" not in res.report


def test_reference_videos_are_scaled(fake, monkeypatch):
    _fake_ref_module(monkeypatch)
    big = torch.rand(60, 64, 128, 3)                                    # 128x64: 0.5x = 64x32 (multiples of 32)
    assert scale_clip(big, 0.5).shape == (60, 32, 64, 3) and scale_clip(big, 1.0) is big and scale_clip(big, 0.1).shape == (60, 32, 32, 3)
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    s1 = make_reference_set("", [], [big[:22]], [None], [])
    _FakeRefNode.calls.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info,
                     _params(add_current_tail=True, ref_tail_frames=22, motion_scale=0.5, ref_video_scale=0.5, dry_run=True), clip="CLIP",
                     ref_sets=[s1], motion_video=big)
    c = _FakeRefNode.calls[-1]
    assert c["ref_videos"]["ref_video_0"].shape == (22, 32, 64, 3)      # the set's video at 0.5x
    assert c["ref_videos"]["ref_video_1"].shape[1:] == (32, 64, 3)      # the motion segment at 0.5x
    assert c["ref_videos"]["ref_video_2"].shape[1:] == (32, 64, 3)      # the current tail (96x64 -> 0.5x = 64x32... 96*0.5/32 = 1.5 -> 64)
    assert "handed to the model at 0.5x its size (64x32" in res.report and "ref_video_scale" in res.report
    _FakeRefNode.calls.clear()
    run_extend(model, vae, None, None, identity_sampler, src, info, _params(dry_run=True, motion_scale=1.0), clip="CLIP", motion_video=big)
    assert _FakeRefNode.calls[-1]["ref_videos"]["ref_video_1"].shape[1:] == (64, 128, 3)


def test_live_preview_sink_and_interrupt(fake, tmp_path, monkeypatch):
    from bs_video_tiled_refine import preview
    from bs_video_tiled_refine.preview import PREVIEW_PASS, PREVIEW_SO_FAR, PREVIEW_OFF
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    got = []

    def sink(frames, audio, label, fps=24.0):
        got.append((int(frames.shape[0]), label, fps))
        return {"filename": f"{label}.mp4", "subfolder": "", "type": "temp", "path": str(tmp_path / f"{label}.mp4")}
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(preview_sink=sink))
    assert got == [(56, "pass01", 24.0), (56, "pass02", 24.0), (39, "pass03", 24.0)]                  # this pass's clip: context + new
    assert "live preview: after every pass this pass" in res.report and "preview: " in res.report
    got.clear()
    run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(preview_sink=sink, live_preview=PREVIEW_SO_FAR))
    assert [g[0] for g in got] == [73, 112, 134]                                                       # the whole clip so far
    got.clear()
    run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(preview_sink=sink, live_preview=PREVIEW_OFF))
    assert got == []
    with pytest.raises(ValueError, match="live_preview"):
        run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(live_preview="bogus", dry_run=True))
    # without ComfyUI the writer and the pusher fail soft
    assert preview.write_preview_video(src, None, 24.0, "x") is None and preview.push_node_output("7", [{"filename": "a.mp4"}]) is False
    real = preview.make_preview_sink("7")
    assert real(src, None, "p") is None and real.entries == []
    # a cancelled prompt keeps the clip so far: the stage file is written before the interrupt propagates
    monkeypatch.setattr("bs_video_tiled_refine.stages.STAGE_DIR", str(tmp_path / "stages"))
    import comfy.model_management as mm

    class Boom(BaseException):
        pass
    monkeypatch.setattr(mm, "InterruptProcessingException", Boom, raising=False)
    calls = {"n": 0}

    def sampler_then_cancel(latent, noise, mask):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Boom()
        return latent
    with pytest.raises(Boom):
        run_extend(model, vae, _cond(), None, identity_sampler and sampler_then_cancel, src, info, _params(stage_prefix="bg"))
    assert (tmp_path / "stages" / "bg_interrupted.safetensors").exists()


def test_conditioning_sets_are_used_as_they_are_plus_unnamed_references(fake):
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6, "latent": torch.zeros(1, 24, 1, 4, 6)}]
    cs1 = make_conditioning_set(_cond({"minimax_refs": refs}), "look A")
    cs2 = make_conditioning_set(_cond())
    assert describe_reference_set(cs1) == "conditioning 'look A': 1 image(s) + 0 video(s) of references" and describe_reference_set(cs2) == "conditioning: no references, prompt only"
    # no clip needed; the current tail joins at the DiT level as an unnamed video block (22 frames at 96x64 = own size, 7 tokens, 6x4)
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(add_current_tail=True, ref_tail_frames=22), ref_sets=[cs1, cs2])
    assert len(fake.SAMPLE_LOG) == 3
    blocks = fake.SAMPLE_LOG[0]["conds"]["positive"][0]["minimax_refs"]
    assert len(blocks) == 2 and blocks[0] is refs[0] and blocks[1]["kind"] == "video" and tuple(blocks[1]["latent"].shape) == (1, 24, 7, 4, 6)
    assert (blocks[1]["latent_h"], blocks[1]["latent_w"], blocks[1]["latent_t"], blocks[1]["ref_audio_t"]) == (4, 6, 7, 0)
    assert len(fake.SAMPLE_LOG[1]["conds"]["positive"][0]["minimax_refs"]) == 1                          # cs2: prompt only + the tail
    assert "set 1/2 (conditioning 'look A': 1 image(s) + 0 video(s) of references)" in res.report and "added at the DiT level, unnamed" in res.report
    assert fake.SAMPLE_LOG[0]["conds"]["positive"][0]["minimax_refs"] is not refs                       # a copy: the user's conditioning is untouched
    # without the tail the conditioning is used exactly as it is, built once per set
    fake.SAMPLE_LOG.clear()
    run_extend(model, vae, None, None, identity_sampler, src, info, _params(), ref_sets=[cs1, cs2])
    assert fake.SAMPLE_LOG[2]["conds"]["positive"][0]["minimax_refs"] == refs
    # a motion video with conditioning sets and no clip: allowed, its synced segment joins as an unnamed block (56 frames = 17 tokens)
    motion = torch.rand(60, 64, 96, 3)
    fake.SAMPLE_LOG.clear()
    res = run_extend(model, vae, None, None, identity_sampler, src, info, _params(motion_scale=1.0), ref_sets=[cs2], motion_video=motion)
    b = fake.SAMPLE_LOG[0]["conds"]["positive"][0]["minimax_refs"]
    assert len(b) == 1 and b[0]["latent_t"] == 17 and "synced to this pass" in res.report
    # a material set in the same chain still needs the clip
    with pytest.raises(ValueError, match="need the `clip`"):
        run_extend(model, vae, None, None, identity_sampler, src, info, _params(dry_run=True), ref_sets=[cs1, make_reference_set("", [torch.rand(1, 8, 8, 3)])])
    # the nodes
    (sets,) = nodes.BSH3ConditioningSet().make(_cond(), None, "x")
    (sets,) = nodes.BSH3ConditioningSet().make(_cond(), sets)
    (sets,) = nodes.BSH3ReferenceSet().make(sets, image_1=torch.rand(1, 8, 8, 3), image_6=torch.rand(1, 8, 8, 3), video_3=torch.rand(22, 8, 8, 3))
    assert len(sets) == 3 and sets[0]["kind"] == "conditioning" and sets[0]["label"] == "x" and len(sets[2]["images"]) == 2 and len(sets[2]["videos"]) == 1
    spec = nodes.BSH3ReferenceSet.INPUT_TYPES()
    assert all(k in spec["optional"] for k in ("image_6", "video_3", "video_audio_3", "audio_3")) and "BSH3ConditioningSet" in nodes.NODE_CLASS_MAPPINGS


def test_loop_bridges_the_tail_to_the_head(fake):
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    # 5 s target with a 17-frame loop fill and a 5-frame head: the normal passes reach 103, the bridge pass adds 17 -> 120
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(loop=True, loop_fill=17, loop_head=5))
    plan = res.plan
    assert plan.target_frames == 103 and len(plan.passes) == 2 and res.frames.shape[0] == 120 and len(fake.SAMPLE_LOG) == 3
    e = fake.SAMPLE_LOG[-1]
    vm, am = streams(e["mask"])
    assert vm.shape[2] == 12 and torch.all(vm[:, :, :5] == 0) and torch.all(vm[:, :, 5:10] == 1) and torch.all(vm[:, :, 10:] == 0)   # 17 | 17 | 5 = 39 frames
    assert e["seed"] == 2 * 100000
    assert "LOOP: after the passes above a BRIDGE pass" in res.report and "loop pass: 39 frames = 17 tail (locked) + 17 new + 5 head" in res.report
    assert "loop pass: tail join" in res.report and "LOOP point" in res.report and "loop point (last frame -> frame 0)" in res.report
    assert "3 pass(es) x 1 window(s)" in res.report and "loop pass: 17 tail + 17 new + 5 head = 39 frames" in res.report
    assert "measured" in res.report and "s per unit" in res.report
    # the head keeps its content (the decode of the locked head = the original under the identity sampler and the exact fake VAE)
    assert torch.allclose(res.frames[:5], src[:5], atol=1e-4) and torch.allclose(res.frames[:34], src, atol=1e-4)
    # a loop from scratch that is too short is refused; a target shorter than source + fill grows
    with pytest.raises(ValueError, match="too short for a loop"):
        run_extend(model, vae, _cond(), None, identity_sampler, None, info, _params(loop=True, loop_fill=17, loop_head=22, total_seconds=1.0, dry_run=True))
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(loop=True, loop_fill=34, loop_head=22, total_seconds=1.0, dry_run=True))
    assert "final length 68 frames" in res.report                                                    # 34 source + 34 loop fill
    # the plan's ETA counts the tail rows from the second pass and the loop pass
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(loop=True, dry_run=True))
    assert "loop pass:" in res.report and "pass(es) x 1 window(s)" in res.report


def test_tag_warning_and_set_picture_sentence():
    from bs_video_tiled_refine.extend import tag_warning
    assert tag_warning("<Picture 1> and <Video 2> and <Audio 1>") == ""
    w = tag_warning("<Image 1> defines the space, <image 2> too, <Video 1> the move")
    assert "<Image 1>" in w and "<image 2>" in w and "<Picture i>" in w and "<Video" not in w.split(":")[0]
    assert tag_warning("") == "" and tag_warning(None) == ""


def test_step_hook_without_latent_preview(fake):
    from bs_video_tiled_refine.sampling import make_callback
    seen = []
    cb = make_callback(fake.fake_h3_model(), 3, lambda st, tot: seen.append((st, tot)), preview=False)
    cb(0, None, None, 3)
    cb(2, None, None, 3)
    assert seen == [(0, 3), (2, 3)]
    # a live-previewing run says the step preview is off
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    got = []
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info,
                     _params(total_seconds=3.0, preview_sink=lambda f, a, label, fps=24.0: got.append(label) or None))
    assert "step preview is off while live_preview is on" in res.report and got


def test_unnamed_references_get_their_sentence(fake, monkeypatch):
    from bs_video_tiled_refine import extend as ext
    calls = []

    class Node:
        @staticmethod
        def execute(clip, text, w, h, length, size, vae=None, audio_vae=None, ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None):
            calls.append(text)
            return ([[torch.zeros(1, 4, 8), {}]],)
    import sys, types
    mod = types.ModuleType("comfy_extras.nodes_minimax_h3")
    mod.MiniMaxH3ReferenceToVideo = Node
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", mod)
    img = torch.rand(1, 32, 48, 3)
    tail, motion = torch.rand(22, 32, 48, 3), torch.rand(56, 32, 48, 3)
    # the prompt names the picture and the motion video: only the tail gets a sentence
    _, text = ext.build_pass_conditioning(None, None, None, "<Picture 1> is the street. <Video 1> is the camera move.", 48, 32, 56, images=[img],
                                          tail=tail, motion=motion, from_set=True)
    assert text.startswith("<Picture 1> is the street. <Video 1> is the camera move.") and "<Video 2> is the shot as it is right now" in text
    assert "<Video 1> shows" not in text and "<Picture 1> shows" not in text
    # no tags at all: everything is named, a set's picture is not "the last frame"
    _, text = ext.build_pass_conditioning(None, None, None, "a street", 48, 32, 56, images=[img], tail=tail, motion=motion, from_set=True)
    assert "<Picture 1> shows the place" in text and "<Video 1> shows the camera move" in text and "<Video 2> is the shot" in text
    _, text = ext.build_pass_conditioning(None, None, None, "a street", 48, 32, 56, images=[img], tail=tail, motion=motion)
    assert "<Picture 1> is the last frame" in text


def test_motion_init_starts_the_new_frames_from_the_reference(fake):
    from bs_video_tiled_refine.extend import motion_init_schedule
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    # the reference, already at the generation size; constant in time so the fake VAE stays exact whatever the pass grid
    motion = fake.block_constant_clip(1, 64, 96, seed=9)[:1].expand(130, -1, -1, -1).contiguous()
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    # a connected positive ignores the motion reference as a REFERENCE, but the init uses the video itself
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, motion_init_denoise=0.5), motion_video=motion)
    assert res.frames.shape[0] == 120 and "motion init: ON" in res.report and "start sigma" in res.report
    assert "speed vs the motion reference, pass by pass" in res.report
    assert all(0.0 < e["sigmas"][0].item() < 0.999 for e in fake.SAMPLE_LOG)                     # a partial schedule, not from pure noise
    # identity sampler + exact fake VAE: the new frames ARE the reference's frames on the same output positions
    assert torch.allclose(res.frames[34:120], motion[34:120], atol=2e-3) and torch.allclose(res.frames[:34], src, atol=2e-3)
    # denoise 1.0 = off; no motion video = error
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, motion_init_denoise=1.0, dry_run=True), motion_video=motion)
    assert "pure noise: off" in res.report
    with pytest.raises(ValueError, match="motion_init needs a motion_video"):
        run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, dry_run=True))
    ms = model.get_model_object("model_sampling")
    sig, start = motion_init_schedule(ms, 4, "simple", 0.6)
    assert sig.numel() == 5 and abs(sig[0].item() - start) < 1e-6 and sig[-1].item() == 0.0 and start < 1.0
    sig1, start1 = motion_init_schedule(ms, 4, "simple", 1.0)
    assert start1 == 1.0 and sig1[0].item() >= 1.0


def test_motion_init_blur_softens_the_init(fake):
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    g = torch.Generator().manual_seed(3)
    motion = torch.rand(1, 64, 96, 3, generator=g).expand(130, -1, -1, -1).contiguous()     # noisy frame, constant in time
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, motion_init_denoise=0.5, motion_init_blur=3.0),
                     motion_video=motion)
    assert "BLURRED with sigma 3 px" in res.report
    out = res.frames[40]
    # the blurred init is smoother than the reference frame (the fake VAE block-averages on top, so compare row-to-row roughness)
    rough = lambda x: (x[:, 1:] - x[:, :-1]).abs().mean()
    assert rough(out) < rough(motion[0]) * 0.5
    # a large blur goes through the reduced frame and is smoother still
    res40 = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, motion_init_denoise=0.5, motion_init_blur=40.0),
                       motion_video=motion)
    assert "BLURRED with sigma 40 px" in res40.report and rough(res40.frames[40]) < rough(out)
    assert nodes.BSVideoContinue.INPUT_TYPES()["optional"]["motion_init_blur"][1]["max"] == 512.0


def test_motion_init_gray_and_no_motion_reference(fake):
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    motion = fake.block_constant_clip(1, 64, 96, seed=9)[:1].expand(130, -1, -1, -1).contiguous()
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info,
                     _params(motion_init=True, motion_init_denoise=0.5, motion_init_gray=True, motion_reference=False), motion_video=motion)
    out = res.frames[40]
    assert "GRAY (motion_init_gray)" in res.report and "motion reference: OFF (motion_reference)" in res.report
    assert torch.allclose(out[..., 0], out[..., 1], atol=1e-3) and torch.allclose(out[..., 1], out[..., 2], atol=1e-3)   # luminance only
    assert "motion reference video:" not in res.report


def test_motion_init_sigma_sets_the_start_directly(fake):
    from bs_video_tiled_refine.extend import motion_init_schedule, percent_for_sigma
    model = fake.fake_h3_model()
    ms = model.get_model_object("model_sampling")
    for target in (0.9995, 0.99, 0.6):
        p = percent_for_sigma(ms, target)
        assert abs(float(ms.percent_to_sigma(p)) - target) < 1e-6
    sig, start = motion_init_schedule(ms, 4, "simple", 0.9, start_sigma=0.9995)
    assert abs(start - 0.9995) < 1e-6 and abs(sig[0].item() - 0.9995) < 1e-6 and sig.numel() == 5 and sig[-1].item() == 0.0
    assert all(sig[i] > sig[i + 1] for i in range(4))
    src = fake.block_constant_clip(34, 64, 96, seed=1)
    motion = fake.block_constant_clip(1, 64, 96, seed=9)[:1].expand(130, -1, -1, -1).contiguous()
    vae = fake.FakeVideoVAE()
    info = detect(model, vae)
    res = run_extend(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, motion_init_sigma=0.9995, dry_run=True),
                     motion_video=motion)
    assert "motion_init_sigma 0.9995 = start sigma 0.99950" in res.report and "0.050 % of the init" in res.report
