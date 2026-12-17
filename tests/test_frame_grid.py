# SPDX-License-Identifier: GPL-3.0-only
import pytest

from bs_video_tiled_refine.families import Family
from bs_video_tiled_refine.frame_grid import (chunk_starts_are_block_aligned, frames_for_latent_t, h3_align_frame_count,
                                              h3_audio_range, h3_audio_t, h3_frames_covered_by_tokens, h3_frames_for_latent_t,
                                              h3_video_latent_t, is_on_grid, latent_index_for_frame, latent_overlap_for_frames,
                                              latent_t_for_frames, plan_temporal_chunks, snap_frames)


def test_h3_core_helpers_match_reference_values():
    # values from the spec / core: 124 frames -> 37 steps, 362 -> 107
    assert h3_video_latent_t(124) == 37
    assert h3_video_latent_t(362) == 107
    assert h3_video_latent_t(5) == 2
    assert h3_align_frame_count(100) == 107
    assert h3_align_frame_count(124) == 124
    assert h3_align_frame_count(1) == 5
    assert h3_frames_for_latent_t(37) == 124
    assert h3_frames_for_latent_t(1) == 1
    assert h3_frames_covered_by_tokens(37) == 124
    assert h3_audio_t(124) == 207
    assert h3_audio_range(0, 124) == (0, 207)


@pytest.mark.parametrize("fam,n,up,down", [
    (Family.H3, 100, 107, 90), (Family.H3, 124, 124, 124), (Family.H3, 3, 5, 5),
    (Family.LTX, 100, 105, 97), (Family.LTX, 121, 121, 121),
    (Family.GENERIC, 100, 101, 97), (Family.GENERIC, 81, 81, 81),
])
def test_snap_frames(fam, n, up, down):
    assert snap_frames(n, fam, "up") == up
    assert snap_frames(n, fam, "down") == down
    assert is_on_grid(up, fam) and is_on_grid(down, fam)


def test_latent_roundtrip():
    for fam in (Family.H3, Family.LTX, Family.GENERIC):
        for k in range(1, 8):
            n = snap_frames(17 * k, fam, "up")
            assert frames_for_latent_t(latent_t_for_frames(n, fam), fam) == n
    assert latent_t_for_frames(121, Family.LTX) == 16
    assert latent_t_for_frames(81, Family.GENERIC) == 21


def test_generic_temporal_grid():
    assert snap_frames(10, Family.GENERIC, "up", temporal=6) == 13
    assert latent_t_for_frames(13, Family.GENERIC, temporal=6) == 3


def _check_chunks(chunks, total, family):
    assert chunks[0].start == 0
    assert chunks[-1].end == total
    lengths = {c.length for c in chunks}
    assert len(lengths) == 1
    aligned = chunk_starts_are_block_aligned(chunks, family)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end or b.overlap_prev == 0
        assert b.overlap_prev == max(0, a.end - b.start)
        if aligned:  # block-aligned starts make every overlap (even the shifted last chunk) a valid clip length
            assert is_on_grid(b.overlap_prev, family) or b.overlap_prev == 0
    # full coverage
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    assert covered == set(range(total))


def test_plan_chunks_h3_block_aligned():
    chunks = plan_temporal_chunks(124, 73, 22, Family.H3)
    _check_chunks(chunks, 124, Family.H3)
    assert chunks[0].length == 73 and chunks[1].overlap_prev == 22
    assert chunk_starts_are_block_aligned(chunks, Family.H3)
    assert all(c.start % 17 == 0 for c in chunks)
    assert latent_index_for_frame(chunks[1].start, Family.H3) == chunks[1].start // 17 * 5
    assert latent_overlap_for_frames(22, Family.H3) == 7


def test_plan_chunks_snaps_overlap_and_last_chunk():
    chunks = plan_temporal_chunks(39, 22, 10, Family.H3)  # overlap 10 -> 5
    _check_chunks(chunks, 39, Family.H3)
    assert len(chunks) == 2 and chunks[1].start == 17 and chunks[1].overlap_prev == 5
    chunks = plan_temporal_chunks(121, 41, 9, Family.LTX)
    _check_chunks(chunks, 121, Family.LTX)
    assert chunk_starts_are_block_aligned(chunks, Family.LTX)
    assert latent_overlap_for_frames(9, Family.LTX) == 2
    assert latent_index_for_frame(chunks[1].start, Family.LTX) == chunks[1].start // 8


def test_plan_chunks_zero_overlap_and_whole_clip():
    chunks = plan_temporal_chunks(124, 0, 0, Family.H3)
    assert len(chunks) == 1 and chunks[0].length == 124
    chunks = plan_temporal_chunks(124, 200, 22, Family.H3)
    assert len(chunks) == 1
    chunks = plan_temporal_chunks(56, 22, 0, Family.H3)
    _check_chunks(chunks, 56, Family.H3)
    assert not chunk_starts_are_block_aligned(chunks, Family.H3)  # 22-frame stride is off the 17 grid


def test_plan_chunks_generic_4n1():
    chunks = plan_temporal_chunks(81, 33, 5, Family.GENERIC)
    _check_chunks(chunks, 81, Family.GENERIC)
    assert chunk_starts_are_block_aligned(chunks, Family.GENERIC)
