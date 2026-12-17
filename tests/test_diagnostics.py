# SPDX-License-Identifier: GPL-3.0-only
"""The continuity / seam measurement that tells a section join from a source cut from a window seam."""
import torch

from bs_video_tiled_refine.diagnostics import continuity_scan, seam_scan


def _clip(t=30, h=16, w=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, h, w, 3, generator=g).repeat(t, 1, 1, 1)
    return (base + 0.01 * torch.rand(t, h, w, 3, generator=g)).clamp(0, 1)


def test_continuity_scan_finds_only_what_the_refine_added():
    src = _clip()
    out = src.clone()
    hits, text = continuity_scan(out, src)
    assert hits[0][1] < 1.5 and "nothing stands out" in text          # identical: no discontinuity
    # a jump the refine introduced at frame 12
    out[12:] += 0.3
    hits, text = continuity_scan(out, src, boundaries=[12])
    assert hits[0][0] == 12 and hits[0][1] > 2.5 and "CLEAR discontinuity" in text and "= a section boundary" in text
    # the same jump present in BOTH source and result is a cut in the footage: ratio ~1, not flagged
    src2 = src.clone()
    src2[12:] += 0.3
    hits, text = continuity_scan(out, src2)
    assert hits[0][1] < 1.5 and "nothing stands out" in text
    # without a source, the median of the clip is the reference
    hits, text = continuity_scan(out, None)
    assert hits[0][0] == 12 and "median jump" in text
    assert continuity_scan(out[:2], src[:2])[0] == [] and "too few frames" in continuity_scan(out[:2], src[:2])[1]


def test_seam_scan_finds_a_vertical_window_seam():
    g = torch.Generator().manual_seed(1)
    src = torch.rand(32, 48, 3, generator=g) * 0.1 + 0.5
    out = src.clone()
    out[:, 24:] += 0.3                                                 # a window seam at column 24
    text = seam_scan(out, src)
    assert "columns 24" in text and "seam check" in text
    assert "too small" in seam_scan(torch.rand(4, 4, 3), None)
