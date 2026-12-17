# SPDX-License-Identifier: GPL-3.0-only
import pytest
import torch

from bs_video_tiled_refine.grid import (compute_grid, feather_edges, feather_mask, processing_order, radial_mask,
                                        seam_gradient_mask, snap_down, snap_round, snap_up)
from bs_video_tiled_refine.seam_fix import seam_fix_jobs, seam_job_count


def _coverage(grid):
    cov = torch.zeros((grid.height, grid.width), dtype=torch.int32)
    for t in grid.tiles:
        cov[t.y0:t.y1, t.x0:t.x1] += 1
    return cov


@pytest.mark.parametrize("w,h,tw,th,ov,pad,align", [
    (2560, 1440, 768, 768, 96, 32, 32), (1920, 1088, 768, 768, 96, 32, 32), (1344, 768, 768, 768, 96, 32, 32),
    (2560, 1440, 1024, 576, 128, 64, 32), (640, 368, 768, 768, 96, 32, 16), (2560, 1440, 700, 700, 100, 40, 32),
])
def test_grid_covers_canvas_and_is_aligned(w, h, tw, th, ov, pad, align):
    g = compute_grid(w, h, tw, th, ov, pad, align)
    cov = _coverage(g)
    assert int(cov.min()) >= 1, "every pixel must be covered"
    for t in g.tiles:
        for v in (t.x0, t.y0, t.x1, t.y1, t.cx0, t.cy0, t.cx1, t.cy1):
            assert v % align == 0
        assert t.w == g.tile_w and t.h == g.tile_h
        assert t.cx0 <= t.x0 and t.cy0 <= t.y0 and t.cx1 >= t.x1 and t.cy1 >= t.y1
        assert 0 <= t.cx0 and t.cx1 <= w and 0 <= t.cy0 and t.cy1 <= h
    assert g.tile_w % align == 0 and g.overlap % align == 0 and g.padding % align == 0
    assert len(g.tiles) == g.rows * g.cols
    # neighbouring tiles overlap by at least the requested (snapped) overlap
    for r in range(g.rows):
        for c in range(g.cols - 1):
            assert g.at(r, c).x1 - g.at(r, c + 1).x0 >= g.overlap


def test_grid_single_tile_when_canvas_smaller():
    g = compute_grid(640, 384, 768, 768, 96, 32, 32)
    assert g.rows == g.cols == 1 and g.tile_w == 640 and g.tile_h == 384


def test_grid_rejects_unaligned_canvas():
    with pytest.raises(ValueError):
        compute_grid(1000, 768, 768, 768, 96, 32, 32)


def test_processing_order():
    g = compute_grid(2560, 1440, 768, 768, 96, 32, 32)
    lin = processing_order(g, "linear")
    assert lin == list(range(len(g.tiles)))
    chess = processing_order(g, "chess")
    assert sorted(chess) == lin
    first_half = chess[:len([t for t in g.tiles if (t.row + t.col) % 2 == 0])]
    assert all((g.tiles[i].row + g.tiles[i].col) % 2 == 0 for i in first_half)


def test_feather_edges_only_against_done_neighbours():
    g = compute_grid(2560, 1440, 768, 768, 96, 32, 32)
    t = g.at(1, 1)
    assert feather_edges(g, t, set()) == set()
    assert feather_edges(g, t, {g.at(1, 0).index}) == {"L"}
    assert feather_edges(g, t, {g.at(0, 1).index, g.at(1, 2).index}) == {"T", "R"}
    assert g.rows == 2 and feather_edges(g, t, None) == {"L", "R", "T"}  # last row: no bottom neighbour
    g3 = compute_grid(2560, 2048, 768, 768, 96, 32, 32)
    assert g3.rows == 3 and feather_edges(g3, g3.at(1, 1), None) == {"L", "R", "T", "B"}
    corner = g.at(0, 0)
    assert feather_edges(g, corner, None) == {"R", "B"}
    g0 = compute_grid(2560, 1440, 768, 768, 0, 0, 32)
    assert feather_edges(g0, g0.at(0, 0), None) == set()


def test_feather_mask_properties():
    m = feather_mask(64, 48, 16, set())
    assert torch.all(m == 1)
    m = feather_mask(64, 48, 16, {"L"})
    assert m[:, 0].max() == 0 and torch.all(m[:, 16:] == 1)
    assert torch.all(m[0, 1:16] > m[0, :15])  # monotonic ramp
    m2 = feather_mask(64, 48, 16, {"L", "T"})
    assert m2[0, 0] == 0 and m2[20, 20] == 1 and abs(m2[8, 8].item() - m[0, 8].item() ** 2) < 1e-6
    m3 = feather_mask(64, 48, 0, {"L", "R"})
    assert torch.all(m3 == 1)
    m4 = feather_mask(64, 48, 200, {"R"})  # ramp capped at the tile size
    assert m4.shape == (48, 64) and m4[:, -1].max() == 0


def test_seam_masks():
    sg = seam_gradient_mask(64, 32, "y")
    assert sg.shape == (32, 64) and sg[0, 0] == 0 and sg[15, 0] == 1 and sg[-1, 0] == 0
    sg = seam_gradient_mask(64, 32, "x")
    assert sg[0, 0] == 0 and sg[0, 31] == 1 and sg[0, -1] == 0
    rm = radial_mask(64, 64)
    assert rm[32, 32] > 0.95 and rm[0, 0] == 0 and rm[32, 0] <= 0.02


def test_seam_fix_jobs_geometry():
    g = compute_grid(2560, 1440, 768, 768, 96, 32, 32)
    for mode in ("half_tile", "half_tile_intersections", "band_pass"):
        jobs = seam_fix_jobs(g, mode)
        assert len(jobs) == seam_job_count(g.rows, g.cols, mode)
        for j in jobs:
            assert j.w == g.tile_w and j.h == g.tile_h and j.mask.shape == (j.h, j.w)
            assert j.x0 % 32 == 0 and j.y0 % 32 == 0 and 0 <= j.x0 and j.x1 <= g.width and 0 <= j.y0 and j.y1 <= g.height
            assert 0 <= float(j.mask.min()) and float(j.mask.max()) <= 1
    assert seam_fix_jobs(g, "none") == []
    assert seam_fix_jobs(compute_grid(640, 384, 768, 768, 96, 0, 32), "half_tile") == []
    with pytest.raises(ValueError):
        seam_fix_jobs(g, "bogus")


def test_snap_helpers():
    assert snap_down(100, 32) == 96 and snap_up(100, 32) == 128 and snap_round(100, 32) == 96 and snap_round(120, 32) == 128
    assert snap_down(100, 1) == 100
