# SPDX-License-Identifier: GPL-3.0-only
"""Streaming refine from a file: sequential decode, section chaining with a locked context, progressive encode, audio copy."""
import os

import pytest
import torch

av = pytest.importorskip("av")

from bs_video_tiled_refine import nodes  # noqa: E402
from bs_video_tiled_refine.adapters import detect  # noqa: E402
from bs_video_tiled_refine.extend import EXTEND_CONTEXT_CHOICES  # noqa: E402
from bs_video_tiled_refine.nested import streams  # noqa: E402
from bs_video_tiled_refine.sections import VRAM_BUDGET_CHOICES  # noqa: E402
from bs_video_tiled_refine.stream import FrameReader, FrameWriter, StreamParams, count_frames, run_stream, video_source_path  # noqa: E402


def identity_sampler(latent, noise, mask):
    return latent


def _cond():
    return [[torch.zeros(1, 4, 8), {}]]


def _write_source(path, frames, fps=24):
    """A lossless rgb24 source (rawvideo in avi) so the block-constant frames survive the file exactly."""
    w = FrameWriter(path, int(frames.shape[2]), int(frames.shape[1]), fps, "rawvideo")
    w.write(frames)
    w.close()


def _read_all(path):
    r = FrameReader(path)
    out = []
    while True:
        chunk = r.read(64)
        if chunk is None:
            break
        out.append(chunk)
    r.close()
    return torch.cat(out, dim=0)


def test_reader_and_writer_round_trip(tmp_path):
    clip = torch.rand(30, 32, 48, 3)
    src = str(tmp_path / "src.avi")
    _write_source(src, clip)
    r = FrameReader(src)
    assert (r.width, r.height, r.fps) == (48, 32, 24.0) and r.total_estimate == 30
    a = r.read(20)
    b = r.read(20)
    assert a.shape == (20, 32, 48, 3) and b.shape == (10, 32, 48, 3) and r.read(5) is None and r.eof
    r.close()
    back = _read_all(src)
    assert back.shape == clip.shape and (back - clip).abs().max() <= 1.0 / 255 + 1e-6
    assert count_frames(src) == 30
    assert video_source_path(src) == (src, 0.0, 0.0)
    with pytest.raises(ValueError, match="not backed by a file"):
        video_source_path(object())


def _params(out, **kw):
    base = dict(width=96, height=64, section_frames=56, context=EXTEND_CONTEXT_CHOICES[0], denoise=0.6, steps=2, vram_budget=VRAM_BUDGET_CHOICES[-1],
                tiled_vae=False, flush_first=False, output_path=out, codec="rawvideo", keep_audio=False)
    base.update(kw)
    return StreamParams(**base)


def test_stream_refine_chains_sections_and_writes_progressively(fake, tmp_path):
    # 90 frames, constant in time (every section re-chunks the frames on its own 17-frame grid, which only a time-constant clip survives exactly
    # under the block-mean fake VAE): section 1 = 56, section 2 = 17 context + 34 new (padded to 56)
    clip = fake.block_constant_clip(5, 64, 96, seed=1)[:1].expand(90, -1, -1, -1).contiguous()
    src = str(tmp_path / "src.avi")
    _write_source(src, clip)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    out = str(tmp_path / "out.avi")
    fake.SAMPLE_LOG.clear()
    res = run_stream(model, vae, _cond(), None, identity_sampler, src, info, _params(out))
    assert res.sections == 2 and res.frames_written == 90 and os.path.isfile(out) and count_frames(out) == 90
    back = _read_all(out)
    assert (back - clip).abs().max() <= 1.5 / 255                         # identity sampler + exact fake VAE round trip: the source, refined "as is"
    assert len(fake.SAMPLE_LOG) == 2
    vm1 = streams(fake.SAMPLE_LOG[0]["mask"])[0]
    vm2, am2 = streams(fake.SAMPLE_LOG[1]["mask"])
    assert torch.all(vm1 == 1) and torch.all(vm2[:, :, :5] == 0) and torch.all(vm2[:, :, 5:] == 1) and torch.all(am2 == 0)   # context locked, audio locked
    assert streams(fake.SAMPLE_LOG[1]["latent"])[0].shape[2] == 17     # 17 + 34 = 51 -> padded to 56 = 17 tokens
    assert [e["seed"] for e in fake.SAMPLE_LOG] == [0, 100000] and all(abs(e["sigmas"][0].item() - 0.9474) < 1e-3 for e in fake.SAMPLE_LOG)
    assert "sections of 56 frames" in res.report and "~2 section(s)" in res.report and "section 2/2: 34 source frames + 17 context" in res.report
    assert "39 frames written, 17 held for the next section" in res.report and "section 2: join step" in res.report
    assert "done in" in res.report and "90 frames written" in res.report
    # a test run of one section: the held tail is written at the end
    out1 = str(tmp_path / "one.avi")
    res = run_stream(model, vae, _cond(), None, identity_sampler, src, info, _params(out1, max_sections=1))
    assert res.sections == 1 and res.frames_written == 56 and count_frames(out1) == 56
    # dry run: nothing written
    out2 = str(tmp_path / "dry.avi")
    res = run_stream(model, vae, _cond(), None, identity_sampler, src, info, _params(out2, dry_run=True))
    assert not os.path.exists(out2) and "dry run" in res.report and res.planned_seconds > 0
    # a previewer gets every section's decode; a cancel keeps the frames written so far
    got = []
    res = run_stream(model, vae, _cond(), None, identity_sampler, src, info,
                     _params(str(tmp_path / "prev.avi"), preview_sink=lambda f, a, label, fps=24.0: got.append((int(f.shape[0]), label)) or None))
    assert got == [(56, "sec01"), (51, "sec02")]
    import comfy.model_management as mm

    class Boom(BaseException):
        pass
    mm.InterruptProcessingException = Boom
    calls = {"n": 0}

    def sampler_then_cancel(latent, noise, mask):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Boom()
        return latent
    out3 = str(tmp_path / "cancel.avi")
    with pytest.raises(Boom):
        run_stream(model, vae, _cond(), None, sampler_then_cancel, src, info, _params(out3))
    assert count_frames(out3) == 56                                        # section 1 written whole (its held tail flushed on cancel)
    del mm.InterruptProcessingException
    with pytest.raises(ValueError, match="video file not found"):
        run_stream(model, vae, _cond(), None, identity_sampler, str(tmp_path / "nope.avi"), info, _params(out))
    with pytest.raises(ValueError, match="at least"):
        run_stream(model, vae, _cond(), None, identity_sampler, src, info, _params(out, section_frames=22, dry_run=True))


def test_stream_node(fake, tmp_path):
    clip = fake.block_constant_clip(56, 64, 96, seed=2)
    src = str(tmp_path / "src.avi")
    _write_source(src, clip)
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    spec = nodes.BSVideoSectionedRefineFile.INPUT_TYPES()
    assert "video" in spec["optional"] and "video_path" in spec["optional"] and spec["required"]["width"][1]["default"] == 2560
    assert nodes.BSVideoSectionedRefineFile.RETURN_NAMES == ("video", "path", "report", "sections")
    out_path, entry = nodes.BSVideoSectionedRefineFile._output_path(str(tmp_path / "node_out"), "h264", 96, 64)
    assert out_path.endswith("node_out.mp4") and entry is None                 # no ComfyUI folder_paths: a plain path
    res = nodes.BSVideoSectionedRefineFile().refine(
        model, vae, _cond(), identity_sampler, 96, 64, "lanczos", 56, EXTEND_CONTEXT_CHOICES[0], 17, 0.6, 0.0, 2, "model_curve", 1.0, 3,
        VRAM_BUDGET_CHOICES[-1], False, True, video_path=src, tiled_vae=False, output_prefix=str(tmp_path / "node_out"))
    video, path, report, sections = res
    assert video is None and path.endswith("node_out.mp4") and "dry run" in report
    with pytest.raises(ValueError, match="connect images"):
        nodes.BSVideoSectionedRefineFile().refine(model, vae, _cond(), identity_sampler, 96, 64, "lanczos", 56, EXTEND_CONTEXT_CHOICES[0], 17, 0.6,
                                                  0.0, 2, "model_curve", 1.0, 3, VRAM_BUDGET_CHOICES[-1], False, True)
    assert "BSVideoSectionedRefineFile" in nodes.NODE_CLASS_MAPPINGS


def _audio_samples(path):
    import av
    with av.open(path) as c:
        a = next((s for s in c.streams if s.type == "audio"), None)
        if a is None:
            return None
        return sum(f.samples for f in c.decode(a))


def test_frames_in_audio_in_and_the_exact_length_tail(fake, tmp_path):
    from bs_video_tiled_refine.stream import TensorFrameReader
    clip = fake.block_constant_clip(1, 64, 96, seed=4).expand(95, -1, -1, -1).contiguous()     # time-constant: exact through any re-chunking
    r = TensorFrameReader(clip)
    assert (r.width, r.height, r.fps, r.total_estimate) == (96, 64, 24.0, 95)
    a = r.read(56)
    assert a.shape[0] == 56 and not r.eof
    b = r.read(39)
    assert b.shape[0] == 39 and r.eof and r.read(1) is None
    with pytest.raises(ValueError):
        TensorFrameReader(torch.zeros(0, 4, 4, 3))
    model, vae = fake.fake_h3_model(), fake.FakeVideoVAE()
    info = detect(model, vae)
    sr = 24000
    n_samples = int(round(95 / 24 * sr))
    audio = {"waveform": torch.linspace(-0.5, 0.5, n_samples).repeat(2, 1)[None], "sample_rate": sr}
    # frames + audio in: 95 = 56 + 39 new, the output carries the soundtrack (pcm in the rawvideo AVI)
    out = str(tmp_path / "from_frames.avi")
    res = run_stream(model, vae, _cond(), None, identity_sampler, "", info, _params(out, keep_audio=True), frames=clip, audio=audio)
    assert res.frames_written == 95 and res.sections == 2 and "the images input" in res.report and "AUDIO input encoded" in res.report
    back = _read_all(out)
    assert back.shape == clip.shape and (back - clip).abs().max() <= 1.0 / 255 + 1e-6
    assert abs(_audio_samples(out) - n_samples) <= sr // 24 + 1
    # no audio: silent output, said so
    out_s = str(tmp_path / "silent.avi")
    res = run_stream(model, vae, _cond(), None, identity_sampler, "", info, _params(out_s, keep_audio=True), frames=clip)
    assert "no AUDIO input" in res.report and _audio_samples(out_s) is None
    # a FILE whose length lands exactly on a section end (56 + 39): the held tail is still written
    src = str(tmp_path / "exact.avi")
    _write_source(src, clip)
    out_f = str(tmp_path / "exact_out.avi")
    res = run_stream(model, vae, _cond(), None, identity_sampler, src, info, _params(out_f))
    assert res.frames_written == 95 and count_frames(out_f) == 95
    # the node takes images (+ audio) too
    res = nodes.BSVideoSectionedRefineFile().refine(
        model, vae, _cond(), identity_sampler, 96, 64, "lanczos", 56, EXTEND_CONTEXT_CHOICES[0], 17, 0.6, 0.0, 2, "model_curve", 1.0, 3,
        VRAM_BUDGET_CHOICES[-1], False, True, tiled_vae=False, output_prefix=str(tmp_path / "node_frames"), images=clip, audio=audio)
    assert "the images input" in res[2] and "AUDIO input is encoded in" in res[2]
    spec = nodes.BSVideoSectionedRefineFile.INPUT_TYPES()
    assert list(spec["optional"])[-2:] == ["images", "audio"]
