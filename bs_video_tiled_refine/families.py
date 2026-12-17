# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Model families and their static geometry facts.

The numbers here are *defaults* used when a live model / VAE object is not available (unit tests,
manual override). At runtime the adapters read the real values from the loaded objects whenever they
can (latent channels, spatial / temporal compression, DiT patch size, sampling type, sigma shift).

Sources: ComfyUI master `comfy/latent_formats.py`, `comfy/sd.py` (VAE wiring),
`comfy_extras/nodes_minimax_h3.py`, LTX-Video paper (arXiv:2501.00103).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Family(str, Enum):
    AUTO = "auto"
    H3 = "minimax_h3"
    LTX = "ltx"          # LTX-Video 0.9.x and 2.x share latent geometry (128 ch, 32x spatial, 8x temporal)
    GENERIC = "generic"  # unknown 5D video model: geometry read from the live objects only


# Order shown in the node combo boxes.
FAMILY_CHOICES = [Family.AUTO.value, Family.H3.value, Family.LTX.value]


@dataclass(frozen=True)
class FamilyDefaults:
    family: Family
    latent_channels: int
    spatial: int            # pixels per latent cell (spatial compression)
    temporal: int           # nominal frames per latent step (H3 is block structured, see frame_grid)
    patch_hw: int           # DiT spatial patch size in latent cells (odd latent sizes crash (1,2,2) models)
    frame_step: int         # valid pixel frame counts are frame_base + k * frame_step
    frame_base: int
    is_av: bool             # joint audio-video NestedTensor latent
    sampling: str           # "const" (flow with CONST parameterisation) or "flow"
    shift: Optional[float]  # default sigma shift of the checkpoint (None = read from the model)
    audio_shift: Optional[float] = None

    @property
    def align_px(self) -> int:
        """Pixel multiple every tile edge / overlap / padding must respect (latent stride x DiT patch)."""
        return self.spatial * self.patch_hw


DEFAULTS: dict[Family, FamilyDefaults] = {
    Family.H3: FamilyDefaults(Family.H3, 24, 16, 4, 2, 17, 5, True, "const", 12.0, 3.0),
    Family.LTX: FamilyDefaults(Family.LTX, 128, 32, 8, 1, 8, 1, False, "flow", None),
    Family.GENERIC: FamilyDefaults(Family.GENERIC, 16, 8, 4, 2, 4, 1, False, "flow", None),
}


def family_from_string(value: str) -> Family:
    if isinstance(value, Family):
        return value
    for fam in Family:
        if fam.value == value:
            return fam
    raise ValueError(f"Unknown model family {value!r}. Choose one of {FAMILY_CHOICES}.")
