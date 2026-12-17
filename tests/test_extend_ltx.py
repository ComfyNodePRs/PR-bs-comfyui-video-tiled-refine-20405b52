# SPDX-License-Identifier: GPL-3.0-only
"""Video Continue LTX: the LTX pass planner, the locked context, the motion init, the schedule cut, the node."""
import pytest
import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.adapters import detect
from bs_video_tiled_refine.extend_ltx import (LTX_CONTEXT_CHOICES, ExtendLTXParams, cut_sigmas, ltx_align, ltx_context_frames, ltx_latent_t,
                                              ltxv_sigmas, plan_extend_ltx, run_extend_ltx)
from bs_video_tiled_refine.nested import streams


def identity_sampler(latent, noise, mask):
    return latent


def _cond():
    return [[torch.zeros(1, 4, 8), {}]]


def _params(**kw):
    base = dict(width=96, height=64, fps=24.0, context=LTX_CONTEXT_CHOICES[0], generation_frames=33, total_seconds=3.0, steps=4, tiled_vae=False,
                flush_first=False, motion_init=False)
    base.update(kw)
    return ExtendLTXParams(**base)


def _stack(fake):
    return fake.fake_ltx_model(), fake.FakeVideoVAE(32, 128, "ltx")


def test_ltx_grid_and_plan():
    assert [ltx_align(n) for n in (1, 2, 9, 10, 121)] == [1, 9, 9, 17, 121]
    assert [ltx_context_frames(n) for n in (1, 8, 9, 17, 20)] == [1, 1, 9, 17, 17]
    assert [ltx_latent_t(n) for n in (1, 9, 17, 121)] == [1, 2, 3, 16]
    plan = plan_extend_ltx(17, 72, 9, 33)                      # 17 source -> 72: 9 ctx + 24 new twice (65), then the smallest pass that lands: 9 + 8 (73) cropped
    assert [(p.start, p.context, p.total, p.tokens) for p in plan.passes] == [(8, 9, 33, 5), (32, 9, 33, 5), (56, 9, 17, 3)]
    assert plan.passes[0].junction == 17 and "3 pass(es)" in plan.describe()
    plan0 = plan_extend_ltx(0, 72, 9, 33)                      # from scratch: 33 (no context) then 9 + 24, 9 + 24 (81 -> 72)
    assert plan0.passes[0].context == 0 and [p.total for p in plan0.passes] == [33, 33, 25] and "FROM SCRATCH" in plan0.describe()
    with pytest.raises(ValueError, match="leaves nothing"):
        plan_extend_ltx(0, 72, 33, 33)
    with pytest.raises(ValueError, match="context needs"):
        plan_extend_ltx(5, 72, 9, 33)
    sig = ltxv_sigmas(8, 4096)
    assert sig.numel() == 9 and abs(sig[0].item() - 1.0) < 1e-5 and sig[-1].item() == 0.0 and all(sig[i] > sig[i + 1] for i in range(8))
    assert abs(sig[-2].item() - 0.1) < 1e-5                    # stretched to the terminal
    cut = cut_sigmas(sig, 0.995)
    assert abs(cut[0].item() - 0.995) < 1e-6 and cut[1].item() < 0.995 and cut[-1].item() == 0.0
    with pytest.raises(ValueError, match="no steps below"):
        cut_sigmas(torch.tensor([1.0, 0.0]), 0.0000001)


def test_ltx_continue_locks_the_context_and_inits_from_the_reference(fake):
    model, vae = _stack(fake)
    info = detect(model, vae)
    assert info.family.value == "ltx"
    src = fake.block_constant_clip(17, 64, 96, spatial=32, family="ltx", seed=1)
    motion = fake.block_constant_clip(1, 64, 96, spatial=32, family="ltx", seed=9)[:1].expand(200, -1, -1, -1).contiguous()
    fake.SAMPLE_LOG.clear()
    res = run_extend_ltx(model, vae, _cond(), None, identity_sampler, src, info, _params(motion_init=True, motion_init_sigma=0.995), motion_video=motion)
    assert res.frames.shape == (72, 64, 96, 3) and res.passes == 3 and len(fake.SAMPLE_LOG) == 3
    e = fake.SAMPLE_LOG[0]
    vm = streams(e["mask"])[0]
    assert vm.shape == (1, 1, 5, 1, 1) and torch.all(vm[:, :, :2] == 0) and torch.all(vm[:, :, 2:] == 1)      # 9 context frames = 2 latent frames locked
    assert abs(e["sigmas"][0].item() - 0.995) < 1e-6 and e["seed"] == 0 and fake.SAMPLE_LOG[1]["seed"] == 100000
    # identity sampler + exact fake VAE: the context stays, the new frames ARE the reference's frames
    assert torch.allclose(res.frames[:17], src, atol=2e-3) and torch.allclose(res.frames[17:], motion[17:72], atol=2e-3)
    assert "motion init: ON" in res.report and "sigma 0.99500" in res.report and "speed vs the motion reference" in res.report
    assert "pass 2: join step" in res.report and "measured" in res.report
    # from scratch with a first frame: latent frame 0 locked (strength 1), the rest generated / inited
    ff = fake.block_constant_clip(1, 64, 96, spatial=32, family="ltx", seed=3)
    fake.SAMPLE_LOG.clear()
    res = run_extend_ltx(model, vae, _cond(), None, identity_sampler, None, info, _params(motion_init=False, total_seconds=1.375), first_frame=ff)
    vm = streams(fake.SAMPLE_LOG[0]["mask"])[0]
    assert res.frames.shape[0] == 33 and torch.all(vm[:, :, :1] == 0) and torch.all(vm[:, :, 1:] == 1) and "FROM SCRATCH" in res.report
    assert torch.allclose(res.frames[0], ff[0], atol=2e-3)
    # dry run and validation
    res = run_extend_ltx(model, vae, _cond(), None, identity_sampler, src, info, _params(dry_run=True))
    assert "dry run" in res.report and res.passes == 3 and res.planned_seconds > 0
    with pytest.raises(ValueError, match="LTX-Video node"):
        run_extend_ltx(fake.fake_h3_model(), fake.FakeVideoVAE(), _cond(), None, identity_sampler, src, detect(fake.fake_h3_model(), fake.FakeVideoVAE()), _params())
    with pytest.raises(ValueError, match="multiples of 32"):
        run_extend_ltx(model, vae, _cond(), None, identity_sampler, src, info, _params(width=100))


def test_ltx_continue_node(fake):
    model, vae = _stack(fake)
    spec = nodes.BSVideoContinueLTX.INPUT_TYPES()
    assert list(spec["required"])[:5] == ["model", "vae", "positive", "negative", "sampler"] and spec["required"]["fps"][1]["default"] == 24.0
    assert list(spec["optional"])[:4] == ["video", "first_frame", "first_frame_strength", "sigmas"] and spec["optional"]["motion_init"][1]["default"] is True
    assert nodes.BSVideoContinueLTX.RETURN_NAMES == ("image", "new_frames", "report", "passes")
    src = fake.block_constant_clip(17, 64, 96, spatial=32, family="ltx", seed=1)
    out = nodes.BSVideoContinueLTX().extend(model, vae, _cond(), _cond(), identity_sampler, 96, 64, 24.0, LTX_CONTEXT_CHOICES[0], 9, 33, 3.0, 1.0, 0,
                                            False, True, video=src, tiled_vae=False)
    image, new_frames, report, passes = out
    assert "dry run" in report and passes == 3 and image.shape[0] == 17
    assert nodes.BSVideoContinueLTX.VALIDATE_INPUTS("short") is True and "must be one of" in nodes.BSVideoContinueLTX.VALIDATE_INPUTS("nope")
    assert "BSVideoContinueLTX" in nodes.NODE_CLASS_MAPPINGS and "BSVideoContinueLTX" in nodes.NODE_DISPLAY_NAME_MAPPINGS
