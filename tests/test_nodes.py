# SPDX-License-Identifier: GPL-3.0-only
import importlib

import torch

from bs_video_tiled_refine import nodes
from bs_video_tiled_refine.nested import streams


def _check_inputs(spec):
    for section in ("required", "optional"):
        for name, (typ, *opts) in spec.get(section, {}).items():
            assert isinstance(name, str) and name.islower()
            o = opts[0] if opts else {}
            if isinstance(typ, list):
                assert "default" in o and o["default"] in typ, name
            elif typ in ("INT", "FLOAT"):
                assert o["min"] <= o["default"] <= o["max"], name
            else:
                assert isinstance(typ, str)


def test_node_schemas_are_consistent():
    assert set(nodes.NODE_CLASS_MAPPINGS) == set(nodes.NODE_DISPLAY_NAME_MAPPINGS)
    for key, cls in nodes.NODE_CLASS_MAPPINGS.items():
        spec = cls.INPUT_TYPES()
        _check_inputs(spec)
        assert isinstance(cls.RETURN_TYPES, tuple) and hasattr(cls, cls.FUNCTION) and cls.CATEGORY.startswith(nodes.CATEGORY + "/")
        assert nodes.NODE_DISPLAY_NAME_MAPPINGS[key].startswith("BS ")


HIDDEN = {"BSTiledVideoSampler", "BSVideoTileSplitImage", "BSVideoTileMergeImage", "BSVideoTileSplitLatent", "BSVideoTileMergeLatent",
          "BSVideoTemporalChunkSplit", "BSVideoTemporalChunkMerge"}
REMOVED = {"BSVideoMultiPassRefine", "BSRefinePass", "BSRefinePassesPreset", "BSRefineModelBundle", "BSVideoRefinePlan"}
SUBMENUS = {
    "refine": {"BSVideoTiledRefine", "BSVideoRefinePhase", "BSVideoSectionedRefine", "BSVideoSectionedRefineFile", "BSVideoRefineStageSave",
               "BSVideoRefineStageLoad"},
    "seedvr2": {"BSSeedVR2Refine", "BSSeedVR2RefineFile"},
    "generate": {"BSVideoContinue", "BSVideoContinueLTX", "BSH3ReferenceSet", "BSH3ConditioningSet", "BSVideoBridge"},
    "advanced": {"BSVideoBridgeRefs", "BSVideoModelDetect", "BSTiledVideoModelPatch", "BSVideoLatentUpscale", "BSVideoConditioningUpscale"} | HIDDEN,
}


def test_hidden_removed_and_submenus():
    deprecated = {k for k, cls in nodes.NODE_CLASS_MAPPINGS.items() if getattr(cls, "DEPRECATED", False)}
    assert deprecated == HIDDEN
    assert not (REMOVED & set(nodes.NODE_CLASS_MAPPINGS)) and not (REMOVED & set(nodes.NODE_DISPLAY_NAME_MAPPINGS))
    assert set(nodes.NODE_CLASS_MAPPINGS) == set().union(*SUBMENUS.values())
    for sub, keys in SUBMENUS.items():
        for key in keys:
            assert nodes.NODE_CLASS_MAPPINGS[key].CATEGORY == f"{nodes.CATEGORY}/{sub}", key


def test_top_level_package_imports():
    # Load the pack folder the way ComfyUI does (by file location), whatever the folder is called.
    import importlib.util
    import pathlib
    import sys
    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("bs_vtr_pack_under_test", root / "__init__.py",
                                                  submodule_search_locations=[str(root)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
    assert "BSVideoTiledRefine" in pkg.NODE_CLASS_MAPPINGS


def test_detect_node_and_split_nodes(fake):
    model = fake.fake_h3_model()
    r = nodes.BSVideoModelDetect().detect(model, "auto", fake.FakeVideoVAE(), image=torch.zeros(20, 8, 8, 3))
    info, text = r["result"]
    assert info.family.value == "minimax_h3" and "next valid count 22" in text and "CONST" in text
    frames = torch.rand(2, 64, 96, 3)
    stack, plan = nodes.BSVideoTileSplitImage().split(frames, 64, 64, 32, 16, 32)
    back = nodes.BSVideoTileMergeImage().merge(stack, plan)[0]
    assert torch.allclose(back, frames, atol=1e-5)
    latent = {"samples": torch.rand(1, 24, 7, 8, 12)}
    stack, plan = nodes.BSVideoTileSplitLatent().split(latent, 96, 96, 32, 16, "auto", model, fake.FakeVideoVAE())
    back = nodes.BSVideoTileMergeLatent().merge(stack, plan)[0]
    assert torch.allclose(back["samples"], latent["samples"], atol=1e-5)
    latent12 = {"samples": torch.rand(1, 24, 12, 8, 12)}  # 39 frames
    stack, plan = nodes.BSVideoTemporalChunkSplit().split(latent12, 22, 0, "auto", model, fake.FakeVideoVAE())
    assert stack["samples"].shape[0] == 2 and plan.chunks[1].overlap_prev == 5  # overlap bumped to the 5-frame base
    back = nodes.BSVideoTemporalChunkMerge().merge(stack, plan)[0]
    assert torch.allclose(back["samples"], latent12["samples"], atol=1e-5)


def test_tiled_sampler_node_runs(fake):
    model = fake.fake_ltx_model()
    latent = {"samples": torch.rand(1, 128, 3, 6, 10)}

    class Noise:
        seed = 7

        def generate_noise(self, lat):
            return torch.zeros_like(lat["samples"])
    cond = [[torch.zeros(1, 3, 4), {}]]
    out = nodes.BSTiledVideoSampler().sample(model, cond, cond, lambda l, n, m: l, latent, Noise(), 1.0, "bicubic", 1.0, 0.5, 6,
                                            96, 96, 32, 0, 0, "pyramid", "auto", vae=fake.FakeVideoVAE(32, 128, "ltx"))
    assert torch.allclose(out[0]["samples"], latent["samples"])
    call = fake.SAMPLE_LOG[-1]
    assert "context_handler" in call["model"].model_options and abs(call["sigmas"][0].item() - 0.5) < 1e-6
    assert call["sigmas"].numel() == 7  # refine_steps 6 built on the model schedule
    out = nodes.BSTiledVideoSampler().sample(model, cond, cond, lambda l, n, m: l, latent, Noise(), 1.0, "bicubic", 1.0, 0.5, 0,
                                            96, 96, 32, 0, 0, "pyramid", "auto", sigmas=torch.linspace(1, 0, 21), vae=fake.FakeVideoVAE(32, 128, "ltx"))
    assert fake.SAMPLE_LOG[-1]["sigmas"].numel() == 11  # refine_steps 0: incoming schedule cut at 0.5
    # integrated latent upscale: 6x10 cells at 32x -> x2 -> 12x20, keyframe-free conds pass through
    out = nodes.BSTiledVideoSampler().sample(model, cond, cond, lambda l, n, m: l, latent, Noise(), 2.0, "bicubic", 1.0, 0.5, 6,
                                            96, 96, 32, 0, 0, "pyramid", "auto", vae=fake.FakeVideoVAE(32, 128, "ltx"))
    assert out[0]["samples"].shape == (1, 128, 3, 12, 20)


def test_tiled_sampler_integrated_upscale_moves_h3_keyframes(fake):
    model = fake.fake_h3_model()
    video, audio = torch.rand(1, 24, 7, 48, 84), torch.rand(1, 32, 2, 207)
    latent = {"samples": fake.NestedTensor([video, audio])}
    kf = torch.rand(1, 24, 1, 48, 84)
    cond = [[torch.zeros(1, 3, 4), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf}]}]]

    class Noise:
        seed = 1

        def generate_noise(self, lat):
            return fake.NestedTensor([torch.zeros_like(t) for t in streams(lat["samples"])])
    out = nodes.BSTiledVideoSampler().sample(model, cond, cond, lambda l, n, m: l, latent, Noise(), 1.0, "bicubic", 1.0, 0.5, 6,
                                            768, 768, 96, 0, 0, "pyramid", "auto", width=2560, height=1440, vae=fake.FakeVideoVAE())
    v, a = streams(out[0]["samples"])
    assert v.shape == (1, 24, 7, 90, 160) and a is audio
    call = fake.SAMPLE_LOG[-1]
    assert call["conds"]["positive"][0]["minimax_keyframes"][0]["latent"].shape == (1, 24, 1, 90, 160)
    assert torch.all(streams(call["mask"])[1] == 0)  # audio locked
    patched = nodes.BSTiledVideoModelPatch().patch(model, 768, 768, 96, 49, 9, "pyramid", "auto")[0]
    h = patched.model_options["context_handler"]
    assert h.tile_w == 48 and h.temporal_tile == 12 and h.temporal_overlap == 1  # H3: 16 px cells; temporal windows are supported now
    patched = nodes.BSTiledVideoModelPatch().patch(fake.fake_ltx_model(), 768, 768, 96, 49, 9, "pyramid", "auto")[0]
    h = patched.model_options["context_handler"]
    assert h.tile_w == 24 and h.temporal_tile == 7 and h.temporal_overlap == 1
