# SPDX-License-Identifier: GPL-3.0-only
"""Video Bridge: clip-aligned layout, the locked + guided contexts, audio lock / reassembly, the report's anatomy, the node."""
import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.bridge import (BRIDGE_SCHEDULERS, CONTEXT_CHOICES, CONTEXT_PRESETS, GUIDE_AUTO, GUIDE_MODES, GUIDE_OFF, GUIDE_ON,
                                          REF_FRAMES, REF_MODES, REF_NONE, REF_TAIL, REF_WHOLE, BridgeParams, audio_segment, bridge_schedule,
                                          core_inpaint_injects_clean, fill_anatomy, guide_length, h3_tail_frames, head_context_frames, plan_bridge,
                                          reference_rows, reference_tag_sentence, run_bridge, tail_context_frames)
from bs_video_tiled_refine.frame_grid import h3_audio_t, h3_frames_covered_by_tokens
from bs_video_tiled_refine.nested import streams
from bs_video_tiled_refine.sections import VRAM_BUDGET_CHOICES


def identity_sampler(latent, noise, mask):
    return latent


def _cond(extra=None):
    return [[torch.zeros(1, 4, 8), dict(extra or {})]]


def test_clip_boundaries():
    assert [h3_tail_frames(n) for n in range(1, 8)] == [4, 5, 9, 13, 17, 21, 22]
    assert [h3_frames_covered_by_tokens(n) for n in range(1, 8)] == [1, 5, 9, 13, 17, 18, 22]
    # contexts are whole 17-frame VAE clips: A from the start (17k), B from the end (17k+5, the trailing pair is a clip of its own)
    assert [head_context_frames(f) for f in (5, 17, 22, 33, 34, 51)] == [17, 17, 17, 17, 34, 51]
    assert [tail_context_frames(f) for f in (4, 5, 21, 22, 30, 39)] == [5, 5, 5, 22, 22, 39]
    assert guide_length(17) == 5 and guide_length(22) == 22 and guide_length(34) == 22 and guide_length(39) == 39 and guide_length(4) == 0
    assert list(CONTEXT_PRESETS.values())[:4] == [(17, 5), (17, 22), (34, 39), (51, 56)]


def test_plan_bridge_is_clip_aligned_generation_minus_contexts():
    p = plan_bridge(17, 22, 56)                                      # 56 = [A][N][B]b: 17 + 17 + 22
    assert (p.ctx_a, p.ctx_b, p.fill, p.total, p.tok_a, p.tok_b, p.tokens, p.fill_tokens) == (17, 22, 17, 56, 5, 7, 17, 5)
    assert p.clip_map() == "ANBb" and p.guide_a == 5 and p.guide_b == 22 and (p.total - p.guide_b) % 17 == 0
    assert p.fill_start == 17 and p.fill_end == 34
    assert p.audio_t == h3_audio_t(56) == 93 and p.audio_a_end == 28 and p.audio_b_start == 57
    p = plan_bridge(17, 22, 124)                                     # the default: 5 s of generation, 85 new frames = 5 clips
    assert (p.fill, p.total, p.tokens, p.fill_tokens) == (85, 124, 37, 25) and p.clip_map() == "ANNNNNBb"
    assert "85 NEW frames" in p.describe() and "124 frames (5.2 s)" in p.describe() and "17-frame VAE clips: ANNNNNBb" in p.describe()
    p = plan_bridge(17, 22, 48)                                      # off the grid: snapped UP to 56
    assert (p.total, p.fill) == (56, 17) and "generation_frames 48 -> 56" in p.describe()
    p = plan_bridge(22, 22, 124)                                     # the user's second run: 22 of A is NOT clip aligned -> 17
    assert (p.ctx_a, p.ctx_b, p.fill) == (17, 22, 85) and "contexts 22/22 requested -> 17/22" in p.describe()
    p = plan_bridge(30, 30, 107)                                     # the first run: both contexts were mid-clip
    assert (p.ctx_a, p.ctx_b, p.fill) == (17, 22, 68) and p.clip_map() == "ANNNNBb"
    p = plan_bridge(34, 39, 277)
    assert (p.tok_a, p.tok_b, p.fill) == (10, 12, 204) and p.clip_map() == "AANNNNNNNNNNNNBBb"
    with pytest.raises(ValueError, match="at least 56"):
        plan_bridge(17, 22, 39)
    for a in (17, 34, 51):
        for b in (5, 22, 39):
            for total in (56, 124, 277, 362):
                if a + b + 17 > total:
                    with pytest.raises(ValueError, match="leaves nothing to generate"):
                        plan_bridge(a, b, total)
                    continue
                p = plan_bridge(a, b, total)
                assert p.total == total and p.ctx_a + p.fill + p.ctx_b == total and p.fill % 17 == 0 and p.fill >= 17
                assert p.tok_a % 5 == 0 and (p.tokens - p.tok_b) % 5 == 0            # both lock boundaries sit on 5-token clips
                assert h3_frames_covered_by_tokens(p.tok_a) == p.ctx_a and h3_tail_frames(p.tok_b) == p.ctx_b
                assert set(p.clip_map()) <= set("ANBb") and p.clip_map().endswith("b") and "NA" not in p.clip_map() and "BN" not in p.clip_map()


def test_bridge_schedule_starts_at_pure_noise(fake):
    ms = fake.fake_h3_model().get_model_object("model_sampling")
    s = bridge_schedule(ms, 4, "simple")                             # the fake calculate_sigmas: linspace 1 -> 0
    assert s.numel() == 5 and s[0].item() == 1.0 and s[-1].item() == 0.0
    u = bridge_schedule(ms, 4, "model_curve")                        # uniform in timestep on the model curve, from 1.0
    assert u.numel() == 5 and u[0].item() == 1.0 and u[-1].item() == 0.0 and all(u[i] > u[i + 1] for i in range(4))
    assert "simple" in BRIDGE_SCHEDULERS and "distilled_8" not in BRIDGE_SCHEDULERS and "model_curve" not in BRIDGE_SCHEDULERS


def test_reference_rows_and_fill_anatomy():
    img = {"kind": "image", "latent_h": 48, "latent_w": 84, "latent": None}
    vid = {"kind": "video", "latent_t": 37, "latent_h": 48, "latent_w": 84, "latent": None}
    assert reference_rows(_cond({"minimax_refs": [img]})) == (24 * 42, 1, 0)
    assert reference_rows(_cond({"minimax_refs": [img, vid]})) == (24 * 42 + 37 * 24 * 42, 1, 1)
    assert reference_rows(_cond()) == (0, 0, 0)
    g = torch.Generator().manual_seed(0)
    drift = 0.01 * torch.arange(22, dtype=torch.float32)[:, None, None, None]        # contexts that move a little every frame
    a_tail = (torch.rand(1, 8, 8, 3, generator=g) * 0.6 + drift).clamp(0, 1)
    b_head = (torch.rand(1, 8, 8, 3, generator=g) * 0.6 + drift).clamp(0, 1)
    held = b_head[:1].expand(12, -1, -1, -1)                                          # B's first frame held for the whole fill
    text = fill_anatomy(a_tail, b_head, held)
    assert "nearly STATIC" in text and "STARTS next to B's first frame" in text and "fill anatomy:" in text
    w = (torch.arange(12, dtype=torch.float32) + 1.0) / 13.0
    morph = a_tail[-1] * (1 - w)[:, None, None, None] + b_head[0] * w[:, None, None, None]   # a smooth A -> B transition
    assert "starts next to A" in fill_anatomy(a_tail, b_head, morph) and "ends next to B" in fill_anatomy(a_tail, b_head, morph)


def _clips(fake):
    # A is 34 frames (two whole 17-frame blocks): its last 17 frames are block-constant under the fake VAE, so they round-trip exactly
    return fake.block_constant_clip(34, 64, 96, seed=1), fake.block_constant_clip(56, 64, 96, seed=2)


def _params(**kw):
    base = dict(width=96, height=64, context=CONTEXT_CHOICES[1], generation_frames=56, steps=2, vram_budget=VRAM_BUDGET_CHOICES[-1],
                tiled_vae=False, flush_first=False, context_flex=0.0)   # hard lock unless a test says otherwise
    base.update(kw)
    return BridgeParams(**base)


def test_bridge_locks_and_guides_the_contexts_and_returns_the_originals(fake):
    A, B = _clips(fake)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(h3_guide=GUIDE_ON))
    assert res.frames.shape == (34 + 17 + 56, 64, 96, 3) and res.fill.shape[0] == 17 and res.bridge.shape[0] == 56
    assert torch.allclose(res.frames[:34], A, atol=1e-5) and torch.allclose(res.frames[51:], B, atol=1e-5)   # originals; the 5 decoded edge frames round-trip exactly here
    assert res.plan.total == 56 and res.windows == 1 and len(fake.SAMPLE_LOG) == 1  # ONE sampling
    e = fake.SAMPLE_LOG[0]
    vm, am = streams(e["mask"])
    assert vm.shape[2] == 17 and torch.all(vm[:, :, :5] == 0) and torch.all(vm[:, :, 5:10] == 1) and torch.all(vm[:, :, 10:] == 0)
    assert torch.all(am == 1)                                                        # no soundtracks: the audio stream is free
    assert e["sigmas"][0].item() == 1.0 and e["sigmas"].numel() == 3 and e["seed"] == 0
    # the identity sampler hands back the encoded working clip: the contexts round-trip exactly through the fake VAE
    assert torch.allclose(res.bridge[:17], A[-17:], atol=1e-4) and torch.allclose(res.bridge[-22:], B[:22], atol=1e-4)
    # guides on: clean keyframe clips on both sides (A 5 frames at 0, B 22 frames at 34), in the negative too
    kfs = e["conds"]["positive"][0]["minimax_keyframes"]
    assert [(k["resolved_frame_index"], int(k["latent"].shape[2])) for k in kfs] == [(0, 2), (34, 7)]
    assert all(k.get("audio_latent") is None for k in kfs)
    assert torch.equal(kfs[0]["latent"], e["conds"]["negative"][0]["minimax_keyframes"][0]["latent"])   # negative = positive
    assert "AND keyframe guide clips" in res.report and "guide clips: 2 tokens at frame 0, 7 tokens at frame 34" in res.report
    assert "H3 generates 56 frames (2.3 s) in ONE pass: 17 from the END of A (5 tokens, locked) | 17 NEW frames (5 tokens" in res.report
    assert "17-frame VAE clips: ANBb" in res.report and "the model never sees the rest of A (17 frames) or B (34 frames)" in res.report
    assert res.audio is None and "the last 17 frames of A and the first 17 of B are the model's decode" in res.report and "junctions at frames 34 and 51" in res.report
    assert "junction steps inside the model's own decode" in res.report
    # decoded_edge 0: the originals exactly, switched on the clip boundary
    exact = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(decoded_edge=0))
    assert torch.equal(exact.frames[:34], A) and torch.equal(exact.frames[51:], B) and "junctions: exact cut" in exact.report
    # context_flex: the context tokens get the flex value as their mask, the output crossfades each context to the model's version
    fake.SAMPLE_LOG.clear()
    soft = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(context_flex=0.3))
    vm = streams(fake.SAMPLE_LOG[0]["mask"])[0]
    assert torch.allclose(vm[:, :, :5], torch.full_like(vm[:, :, :5], 0.3)) and torch.all(vm[:, :, 5:10] == 1) and torch.allclose(vm[:, :, 10:], torch.full_like(vm[:, :, 10:], 0.3))
    assert "context flex 0.3" in soft.report and "crossfaded from the originals to the model's version over its whole length" in soft.report
    assert torch.allclose(soft.frames[:34], A, atol=1e-4) and torch.allclose(soft.frames[51:], B, atol=1e-4)   # identity: the model's version IS the original
    assert "references: none in the conditioning. The NKD bridge recipe" in res.report and "continuity check" in res.report and "fill anatomy:" in res.report
    assert "context round trip: the model's version of the context frames differs from the originals by 0.000 (A) / 0.000 (B)" in res.report
    assert "1 window(s) x 2 steps" in res.report and "+ 54 guide" in res.report   # 9 guide tokens x 6 patches = 54 rows


def test_bridge_guide_modes_and_references(fake, monkeypatch):
    A, B = _clips(fake)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6, "latent": torch.zeros(1, 24, 1, 4, 6)}]
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond({"minimax_refs": refs}), None, identity_sampler, A, B, info, _params(h3_guide=GUIDE_OFF))
    d = fake.SAMPLE_LOG[0]["conds"]["positive"][0]
    assert d.get("minimax_keyframes") is None and d["minimax_refs"] is refs                    # lock only; refs untouched
    assert "references: 1 image(s) + 0 video(s)" in res.report and "= 6 rows on EVERY forward" in res.report and "h3_guide is off" in res.report
    assert "WARNING: the references" not in res.report and "NOTE: a reference video" not in res.report
    # a reference video as big as the bridge: the camera-speed note; bigger than 1.5x the bridge: the cost warning
    big = [{"kind": "video", "latent_t": 17, "latent_h": 4, "latent_w": 6, "latent": torch.zeros(1, 24, 17, 4, 6)}]
    res = run_bridge(model, vae, _cond({"minimax_refs": big}), None, identity_sampler, A, B, info, _params(dry_run=True))
    assert "= 102 rows on EVERY forward (100% of the bridge's own 102)" in res.report and "NOTE: a reference video of A is the camera-speed cue" in res.report
    assert "+ 102 reference = 204 rows in attention" in res.report                              # 102 bridge + 102 reference, no guides by default
    huge = [{"kind": "video", "latent_t": 27, "latent_h": 4, "latent_w": 6, "latent": torch.zeros(1, 24, 27, 4, 6)}]
    res = run_bridge(model, vae, _cond({"minimax_refs": huge}), None, identity_sampler, A, B, info, _params(dry_run=True))
    assert "WARNING: the references cost more than the bridge itself" in res.report
    # auto on the fake core (no scale_latent_inpaint override): guide clips
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(h3_guide=GUIDE_AUTO))
    assert fake.SAMPLE_LOG[0]["conds"]["positive"][0]["minimax_keyframes"] and "re-noises locked rows" in res.report
    # a core whose H3 model overrides scale_latent_inpaint: auto = no guide clips, on = guide clips anyway
    monkeypatch.setattr(type(model.model), "scale_latent_inpaint", lambda self, *a, **k: None, raising=False)
    assert core_inpaint_injects_clean(model)
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(h3_guide=GUIDE_AUTO))
    assert fake.SAMPLE_LOG[0]["conds"]["positive"][0].get("minimax_keyframes") is None
    assert "injects the locked rows at cond strength" in res.report and "guide clips:" not in res.report
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond({"minimax_keyframes": [{"resolved_frame_index": 999, "latent": torch.zeros(1, 24, 2, 4, 6)}]}), None,
                     identity_sampler, A, B, info, _params(h3_guide=GUIDE_ON))
    kfs = fake.SAMPLE_LOG[0]["conds"]["positive"][0]["minimax_keyframes"]
    assert [k["resolved_frame_index"] for k in kfs] == [0, 34] and "AND keyframe guide clips" in res.report   # the out-of-range one dropped
    assert GUIDE_MODES[0] == GUIDE_ON


def test_bridge_audio_is_locked_and_reassembled(fake):
    A, B = _clips(fake)
    model, vae, avae = fake.fake_h3_model(), fake.FakeVideoVAE(), fake.FakeAudioVAE()
    info = detect(model, vae)
    sr = avae.audio_sample_rate
    audio_a, audio_b = fake.token_constant_audio(34, sr, seed=3), fake.token_constant_audio(56, sr, seed=4)
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(h3_guide=GUIDE_ON), audio_vae=avae, audio_a=audio_a, audio_b=audio_b)
    e = fake.SAMPLE_LOG[0]
    vm, am = streams(e["mask"])
    assert am.shape == (1, 32, 2, 93) and torch.all(am[..., :28] == 0) and torch.all(am[..., 28:57] == 1) and torch.all(am[..., 57:] == 0)
    lat = streams(e["latent"])[1]
    # the locked audio tokens are A's tail and B's head, encoded
    exp_a = avae.encode(audio_segment(audio_a, 17 / 24, True, sr, 2).movedim(1, -1))
    assert torch.allclose(lat[..., :27], exp_a[..., :27], atol=1e-5)
    # the guide clips carry the matching audio slices (A guide = 5 frames = 8 audio tokens)
    kfs = e["conds"]["positive"][0]["minimax_keyframes"]
    assert kfs[0]["audio_latent"].shape[-1] == 8 and kfs[1]["audio_latent"].shape[-1] == 93 - 57
    # the output soundtrack is A + gap + B at the VAE rate, A and B bit-exact, the gap level matched
    out = res.audio
    L_a, L_fill, L_b = round(34 / 24 * sr), round(17 / 24 * sr), round(56 / 24 * sr)
    assert out["sample_rate"] == sr and out["waveform"].shape == (1, 2, L_a + L_fill + L_b)
    assert torch.allclose(out["waveform"][..., :L_a], audio_a["waveform"]) and torch.allclose(out["waveform"][..., L_a + L_fill:], audio_b["waveform"])
    # identity sampler: the gap stayed the encoded silence. Audio tokens (40 Hz) and frames (24 fps) do not share boundaries, so the
    # locked token that straddles each junction bleeds up to one token (25 ms) of context into the gap's edges; the inside is silent
    hop = avae.hop
    assert torch.all(out["waveform"][..., L_a + hop:L_a + L_fill - hop] == 0)
    assert "gap level matched to the contexts" in res.report and "28 of 93 audio tokens locked" in res.report
    # audio VAE without soundtracks: nothing locked, silence + gap + silence
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(), audio_vae=avae)
    assert torch.all(streams(fake.SAMPLE_LOG[0]["mask"])[1] == 1) and res.audio["waveform"].shape[-1] == L_a + L_fill + L_b
    assert torch.all(res.audio["waveform"][..., :L_a] == 0) and "no soundtracks" in res.report
    # a soundtrack shorter than the context is zero padded at the front (A) / back (B); a mono one becomes stereo
    short = {"waveform": torch.ones(1, 1, sr // 2), "sample_rate": sr}
    seg = audio_segment(short, 1.0, True, sr, 2)
    assert seg.shape == (1, 2, sr) and torch.all(seg[..., :sr // 2] == 0) and torch.all(seg[..., sr // 2:] == 1)
    seg = audio_segment(short, 1.0, False, sr, 2)
    assert torch.all(seg[..., :sr // 2] == 1) and torch.all(seg[..., sr // 2:] == 0)
    assert audio_segment(None, 1.0, True, sr, 2).shape == (1, 2, sr)


def test_bridge_sizes_dry_run_and_blend(fake):
    A, B = _clips(fake)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    with pytest.raises(ValueError, match="auto_resize"):
        run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(width=128))
    fake.SAMPLE_LOG.clear()
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(width=128, auto_resize=True, dry_run=True))
    assert res.frames.shape == (34 + 17 + 56, 64, 128, 3) and not fake.SAMPLE_LOG and "dry run" in res.report and res.planned_seconds > 0
    assert "video_a: 96x64 -> 128x64" in res.report and "not H3's native canvas" in res.report
    with pytest.raises(ValueError, match="contexts need"):
        run_bridge(model, vae, _cond(), None, identity_sampler, A[:10], B, info, _params())
    with pytest.raises(ValueError, match="MiniMax H3"):
        run_bridge(fake.fake_generic_model(), fake.FakeVideoVAE(8, 16, "generic"), _cond(), None, identity_sampler, A, B,
                   detect(fake.fake_generic_model(), fake.FakeVideoVAE(8, 16, "generic")), _params())
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(join_blend=4, decoded_edge=5))
    assert "plus 4 frames on each side crossfaded" in res.report and torch.allclose(res.frames[:34], A, atol=1e-4)   # exact round trip: blending changes nothing
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(context=CONTEXT_CHOICES[-1], context_frames_a=34, context_frames_b=5, generation_frames=56))
    assert (res.plan.ctx_a, res.plan.ctx_b, res.plan.fill, res.plan.total) == (34, 5, 17, 56) and res.plan.clip_map() == "AANb"
    sig = torch.tensor([0.9, 0.5, 0.0])
    res = run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(), sigmas=sig)
    assert "WARNING: the sigmas start at 0.900" in res.report


def test_bridge_node(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("bs_video_tiled_refine.stages.STAGE_DIR", str(tmp_path / "stages"))
    A, B = _clips(fake)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    spec = nodes.BSVideoBridge.INPUT_TYPES()
    assert spec["required"]["context"][0] == CONTEXT_CHOICES and spec["optional"]["h3_guide"][0] == GUIDE_MODES
    assert spec["required"]["scheduler"][1]["default"] == "simple" and spec["required"]["width"][1]["default"] == 1344
    assert spec["required"]["generation_frames"][1]["default"] == 124 and "fill_frames" not in spec["required"] and "exact_fill" not in spec["optional"]
    assert spec["required"]["context_frames_a"][1]["default"] == 17 and spec["required"]["context_frames_b"][1]["default"] == 22
    assert spec["optional"]["h3_guide"][1]["default"] == GUIDE_OFF and spec["optional"]["decoded_edge"][1]["default"] == 17
    assert list(spec["optional"])[-5:] == ["decoded_edge", "context_flex", "prompt", "reference_mode", "ref_tail_frames"]   # new widgets go LAST
    assert spec["optional"]["context_flex"][1]["default"] == 0.0 and spec["optional"]["reference_mode"][1]["default"] == REF_TAIL
    assert nodes.BSVideoBridge.RETURN_NAMES == ("image", "audio", "fill", "bridge_clip", "report", "fill_frames")
    # the combo text of v0.14.0 / v0.14.1 (a node already on the canvas) still resolves to the preset of the same name
    assert nodes.BSVideoBridge.VALIDATE_INPUTS("normal: 22 frames each side (7 tokens, ~0.9 s)") is True
    assert "context must be one of" in nodes.BSVideoBridge.VALIDATE_INPUTS("bogus")
    legacy = run_bridge(model, vae, _cond(), identity_sampler and None, identity_sampler, A, B, detect(model, vae),
                        _params(context="normal: 22 frames each side (7 tokens, ~0.9 s)"))
    assert (legacy.plan.ctx_a, legacy.plan.ctx_b) == (17, 22)
    assert "positive" in spec["optional"] and "positive" not in spec["required"] and list(spec["optional"])[-3:] == ["prompt", "reference_mode", "ref_tail_frames"]
    image, audio, fill, bridge, report, n_fill = nodes.BSVideoBridge().bridge(
        model, vae, identity_sampler, A, B, 96, 64, False, CONTEXT_CHOICES[1], 17, 22, 56, 2, "simple", 1.0, 5, VRAM_BUDGET_CHOICES[-1],
        False, False, positive=_cond(), stage_prefix="br", tiled_vae=False)
    assert image.shape[0] == 34 + 17 + 56 and audio is None and fill.shape[0] == n_fill == 17 and bridge.shape[0] == 56
    assert "saved stage 'br_bridge'" in report and (tmp_path / "stages" / "br_bridge.safetensors").exists()
    assert "BSVideoBridge" in nodes.NODE_CLASS_MAPPINGS and "Video Bridge" in nodes.NODE_DISPLAY_NAME_MAPPINGS["BSVideoBridge"]


def test_bridge_reference_frames_node(fake):
    A, B = _clips(fake)                                              # 34 and 56 frames
    a_last, b_first, a_tail, b_head = nodes.BSVideoBridgeRefs().cut(A, B, 56)
    assert torch.equal(a_last[0], A[-1]) and torch.equal(b_first[0], B[0]) and a_last.shape[0] == b_first.shape[0] == 1
    assert a_tail.shape[0] == 22 and torch.equal(a_tail, A[-22:])       # 56 does not fit in 34 frames: the largest 17k+5 that does
    assert b_head.shape[0] == 56 and torch.equal(b_head, B[:56])
    _, _, a_tail, b_head = nodes.BSVideoBridgeRefs().cut(A, B, 30)
    assert a_tail.shape[0] == 22 and b_head.shape[0] == 22             # 30 -> 22 (17k+5, snapped down)
    spec = nodes.BSVideoBridgeRefs.INPUT_TYPES()
    assert spec["required"]["tail_frames"][1]["default"] == 56 and nodes.BSVideoBridgeRefs.RETURN_NAMES == ("a_last", "b_first", "a_tail", "b_head")
    assert "BSVideoBridgeRefs" in nodes.NODE_CLASS_MAPPINGS


class _FakeRefNode:
    """Stand-in for the core MiniMaxH3ReferenceToVideo: records the call, returns a conditioning with reference blocks."""
    calls = []

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None, ref_images=None, ref_videos=None,
                ref_video_audios=None, ref_audios=None):
        cls.calls.append(dict(clip=clip, prompt=prompt, width=width, height=height, length=length, ref_images=ref_images, ref_videos=ref_videos))
        refs = [{"kind": "image", "latent_h": height // 16, "latent_w": width // 16, "latent": None} for _ in (ref_images or {})]
        refs += [{"kind": "video", "latent_t": 2, "latent_h": height // 16, "latent_w": width // 16, "latent": None} for _ in (ref_videos or {})]
        return ([[torch.zeros(1, 4, 8), {"minimax_refs": refs} if refs else {}]], {"samples": None})


def test_bridge_builds_its_own_reference_conditioning(fake, monkeypatch):
    import sys
    import types
    pkg = types.ModuleType("comfy_extras")
    mod = types.ModuleType("comfy_extras.nodes_minimax_h3")
    mod.MiniMaxH3ReferenceToVideo = _FakeRefNode
    monkeypatch.setitem(sys.modules, "comfy_extras", pkg)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", mod)
    A, B = _clips(fake)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    with pytest.raises(ValueError, match="connect `positive`"):
        run_bridge(model, vae, None, None, identity_sampler, A, B, info, _params())
    _FakeRefNode.calls.clear()
    res = run_bridge(model, vae, None, None, identity_sampler, A, B, info, _params(prompt="a city street", reference_mode=REF_TAIL, ref_tail_frames=56),
                     clip="CLIP")
    call = _FakeRefNode.calls[-1]
    assert call["clip"] == "CLIP" and (call["width"], call["height"], call["length"]) == (96, 64, 56)
    assert torch.equal(call["ref_images"]["ref_image_0"][0], A[-1]) and torch.equal(call["ref_images"]["ref_image_1"][0], B[0])
    assert call["ref_videos"]["ref_video_0"].shape[0] == 22 and torch.equal(call["ref_videos"]["ref_video_0"], A[-22:])   # 56 does not fit in 34: 22
    assert call["prompt"].startswith("a city street") and "<Picture 1>" in call["prompt"] and "<Video 1>" in call["prompt"]
    assert "conditioning built by the node" in res.report and "A's last 22 frames as reference video" in res.report
    assert "references: 2 image(s) + 1 video(s)" in res.report
    # whole clip A, frames only, none
    run_bridge(model, vae, None, None, identity_sampler, A, B, info, _params(reference_mode=REF_WHOLE, dry_run=True), clip="CLIP")
    assert _FakeRefNode.calls[-1]["ref_videos"]["ref_video_0"].shape[0] == 34
    run_bridge(model, vae, None, None, identity_sampler, A, B, info, _params(reference_mode=REF_FRAMES, dry_run=True), clip="CLIP")
    assert _FakeRefNode.calls[-1]["ref_videos"] is None and "<Video 1>" not in _FakeRefNode.calls[-1]["prompt"]
    res = run_bridge(model, vae, None, None, identity_sampler, A, B, info, _params(reference_mode=REF_NONE, prompt="p", dry_run=True), clip="CLIP")
    assert _FakeRefNode.calls[-1]["ref_images"] is None and _FakeRefNode.calls[-1]["prompt"] == "p" and "prompt only" in res.report
    # a connected positive wins: the core node is not called
    n = len(_FakeRefNode.calls)
    run_bridge(model, vae, _cond(), None, identity_sampler, A, B, info, _params(dry_run=True), clip="CLIP")
    assert len(_FakeRefNode.calls) == n
    assert reference_tag_sentence("x <Picture 1> y", True) == "x <Picture 1> y" and reference_tag_sentence("", False).startswith("<Picture 1> is the frame")
    assert REF_MODES[2] == REF_TAIL
