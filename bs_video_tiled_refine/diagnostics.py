# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Where does a visible join come from? Measure it instead of guessing.

A refined clip can show a discontinuity for very different reasons, and they look alike on screen:
  * a temporal section join (a frame index that is a section boundary),
  * the model's own VAE temporal chunking (H3 encodes in 17-frame clips),
  * a spatial window seam (a vertical / horizontal band, not a frame jump),
  * a cut that is already in the source footage.
`continuity_scan` compares the frame-to-frame difference of the RESULT with the same difference in the SOURCE, so a
real cut in the footage scores 1 and only what the refine introduced stands out. `seam_scan` does the same across
columns and rows of one frame, which catches a spatial window seam.
"""
from __future__ import annotations

from typing import Optional

import torch


def _frame_deltas(x: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference between consecutive frames of [T,H,W,C]."""
    return (x[1:].to(torch.float32) - x[:-1].to(torch.float32)).abs().mean(dim=(1, 2, 3))


def continuity_scan(out: torch.Tensor, src: Optional[torch.Tensor] = None, top: int = 3,
                    boundaries: Optional[list[int]] = None) -> tuple[list[tuple[int, float]], str]:
    """Frames where the result jumps far more than the source does. -> ([(frame, ratio), ...], text).

    `boundaries` (section starts + overlap ends, spatial nothing) are named in the text when a hit lands on one."""
    if out.ndim != 4 or out.shape[0] < 3:
        return [], "continuity check: too few frames to measure"
    d_out = _frame_deltas(out)
    if src is not None and src.shape[0] == out.shape[0] and src.shape[1:] == out.shape[1:]:
        ref = _frame_deltas(src)
        what = "vs the same frame pair in the source"
    else:
        ref = d_out.median().expand_as(d_out)
        what = "vs the median jump of the clip"
    ratio = d_out / ref.clamp(min=1e-4)
    k = max(1, min(int(top), int(ratio.numel())))
    vals, idx = torch.topk(ratio, k)
    hits = [(int(i) + 1, float(v)) for i, v in zip(idx.tolist(), vals.tolist())]   # frame i+1 is the second of the pair
    bset = set(int(b) for b in (boundaries or []))
    parts = []
    for f, r in hits:
        tag = " = a section boundary" if f in bset else ""
        parts.append(f"frame {f} (x{r:.2f}{tag})")
    worst = hits[0][1] if hits else 0.0
    verdict = ("nothing stands out: the biggest jump is in line with the source" if worst < 1.5 else
               "a mild discontinuity" if worst < 2.5 else "a CLEAR discontinuity the refine introduced")
    return hits, f"continuity check ({what}): {verdict}. Biggest jumps at " + ", ".join(parts)


def seam_scan(frame: torch.Tensor, src: Optional[torch.Tensor] = None, top: int = 2) -> str:
    """Columns / rows of one frame [H,W,C] where the image steps much more than the source does: a spatial window seam."""
    if frame.ndim != 3 or min(frame.shape[0], frame.shape[1]) < 8:
        return "seam check: frame too small to measure"
    out = []
    for axis, name in ((1, "column"), (0, "row")):
        d = (frame.to(torch.float32).diff(dim=axis)).abs().mean(dim=tuple(i for i in range(3) if i != axis))
        if src is not None and src.shape == frame.shape:
            ref = (src.to(torch.float32).diff(dim=axis)).abs().mean(dim=tuple(i for i in range(3) if i != axis))
        else:
            ref = d.median().expand_as(d)
        ratio = d / ref.clamp(min=1e-4)
        k = max(1, min(int(top), int(ratio.numel())))
        vals, idx = torch.topk(ratio, k)
        out.append(f"{name}s " + ", ".join(f"{int(i) + 1} (x{float(v):.2f})" for i, v in zip(idx.tolist(), vals.tolist())))
    return "seam check (middle frame, vs the source): biggest steps at " + "; ".join(out)
