# SPDX-License-Identifier: GPL-3.0-only
import pytest
import torch

from bs_video_tiled_refine.composite import (accumulate, normalise, paste_feathered_latent, paste_feathered_pixels,
                                             paste_temporal_latent, paste_temporal_pixels)
from bs_video_tiled_refine.grid import feather_mask
from bs_video_tiled_refine.weights import (crossfade_weights, weights_flat, weights_gaussian, weights_overlap_linear,
                                           weights_pyramid, window_weights, window_weights_1d)


# reference copies of the core functions (comfy/context_windows.py) for parity
def _core_pyramid(length):
    if length % 2 == 0:
        max_weight = length // 2
        return list(range(1, max_weight + 1, 1)) + list(range(max_weight, 0, -1))
    max_weight = (length + 1) // 2
    return list(range(1, max_weight, 1)) + [max_weight] + list(range(max_weight - 1, 0, -1))


def _core_overlap_linear(length, overlap, first, last):
    w = torch.ones((length))
    if not first:
        w[:overlap] = torch.linspace(1e-37, 1, overlap)
    if not last:
        w[-overlap:] = torch.linspace(1, 1e-37, overlap)
    return w.tolist()


@pytest.mark.parametrize("n", [1, 2, 3, 8, 9, 16, 37])
def test_pyramid_parity_with_core(n):
    assert weights_pyramid(n) == _core_pyramid(n)
    assert weights_flat(n) == [1.0] * n


def test_overlap_linear_parity_with_core():
    assert weights_overlap_linear(16, 4, True, True) == _core_overlap_linear(16, 4, False, False)
    assert weights_overlap_linear(16, 4, False, True) == _core_overlap_linear(16, 4, True, False)
    assert weights_overlap_linear(16, 4, False, False) == [1.0] * 16


def test_gaussian_symmetric_and_positive():
    g = weights_gaussian(9)
    assert g[4] == max(g) and abs(g[0] - g[8]) < 1e-9 and min(g) > 0
    assert weights_gaussian(1) == [1.0]


def test_window_weights_shape_and_fusion_partition():
    w = window_weights((7, 12, 16), "pyramid")
    assert w.shape == (1, 1, 7, 12, 16) and float(w.min()) > 0
    # two overlapping windows fused by accumulate / normalise reproduce a constant field exactly
    x = torch.full((1, 3, 7, 12, 40), 2.5)
    acc, wsum = torch.zeros_like(x), torch.zeros((1, 1, 7, 12, 40))
    for x0 in (0, 12, 24):  # windows [0,16) [12,28) [24,40) cover all 40 columns
        w = window_weights((7, 12, 16), "gaussian")
        sl = (slice(None), slice(None), slice(None), slice(None), slice(x0, x0 + 16))
        accumulate(acc, wsum, x[sl], w, sl)
    assert torch.allclose(normalise(acc, wsum), x)
    with pytest.raises(ValueError):
        window_weights_1d(8, "nope")


def test_crossfade_weights():
    w = crossfade_weights(4)
    assert w.shape == (4,) and float(w[0]) > 0 and float(w[-1]) < 1 and torch.all(w[1:] > w[:-1])
    assert crossfade_weights(0).numel() == 0


def test_sequential_feathered_paste_is_exact_crossfade():
    # canvas 1 frame, 20 high, 48 wide; tile A at x 0..32 (hard edges), tile B at x 16..48 with a left ramp of 16
    canvas = torch.zeros((1, 20, 48, 3))
    a = torch.full((1, 20, 32, 3), 1.0)
    b = torch.full((1, 20, 32, 3), 3.0)
    paste_feathered_pixels(canvas, a, 0, 0, feather_mask(32, 20, 16, set()))
    m = feather_mask(32, 20, 16, {"L"})
    paste_feathered_pixels(canvas, b, 16, 0, m)
    for x in range(16, 32):
        mm = m[0, x - 16].item()
        assert abs(canvas[0, 5, x, 0].item() - (1.0 * (1 - mm) + 3.0 * mm)) < 1e-6
    assert torch.all(canvas[:, :, :16] == 1) and torch.all(canvas[:, :, 32:] == 3)
    # latent version behaves the same
    lc = torch.zeros((1, 4, 2, 20, 48))
    paste_feathered_latent(lc, torch.full((1, 4, 2, 20, 32), 1.0), 0, 0, feather_mask(32, 20, 16, set()))
    paste_feathered_latent(lc, torch.full((1, 4, 2, 20, 32), 3.0), 16, 0, m)
    assert torch.allclose(lc[0, 0, 0, 5, 16:32], canvas[0, 5, 16:32, 0])


def test_temporal_paste_crossfades():
    canvas = torch.zeros((10, 4, 4, 3))
    a = torch.full((6, 4, 4, 3), 1.0)
    b = torch.full((6, 4, 4, 3), 3.0)
    paste_temporal_pixels(canvas, a, 0, 0)
    paste_temporal_pixels(canvas, b, 4, 2)
    assert torch.all(canvas[:4] == 1) and torch.all(canvas[6:] == 3)
    assert 1 < canvas[4, 0, 0, 0] < canvas[5, 0, 0, 0] < 3
    lc = torch.zeros((1, 2, 10, 4, 4))
    paste_temporal_latent(lc, torch.full((1, 2, 6, 4, 4), 1.0), 0, 0)
    paste_temporal_latent(lc, torch.full((1, 2, 6, 4, 4), 3.0), 4, 2)
    assert torch.allclose(lc[0, 0, :, 0, 0], canvas[:, 0, 0, 0])
