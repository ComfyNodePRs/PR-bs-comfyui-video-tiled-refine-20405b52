# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Live previews of a run in passes or sections: an MP4 per pass in ComfyUI's temp folder, pushed to the node while the run is still going.

The mechanism is the core's own: the clip is written exactly as SaveVideo / the video preview do (`VideoFromComponents.save_to`)
and the node's UI output is sent with the same "executed" event ComfyUI sends when a node finishes, so the frontend renders the
video player on the node right away. Everything here fails soft: without ComfyUI (the CPU test stack) or when the frontend is
not there, the run goes on and the report says where the files are.
"""
from __future__ import annotations

import logging
import os
from fractions import Fraction
from typing import Callable, Optional

import torch

log = logging.getLogger("BS_Video_Tiled_Refine")

PREVIEW_PASS = "each pass: this pass's clip (context + new), fast"
PREVIEW_SO_FAR = "clip so far: the whole clip after every pass (slower as it grows)"
PREVIEW_OFF = "off"
PREVIEW_MODES = [PREVIEW_PASS, PREVIEW_SO_FAR, PREVIEW_OFF]


def write_preview_video(frames: torch.Tensor, audio: Optional[dict], fps: float, prefix: str, where: str = "temp") -> Optional[dict]:
    """Write frames [T,H,W,3] (+ AUDIO dict) as an MP4 into ComfyUI's temp (default) or output folder, the way SaveVideo does.
    -> {"filename", "subfolder", "type"} for the UI, or None when ComfyUI is not around or the write fails."""
    try:
        import folder_paths  # lazy: ComfyUI only
        from comfy_api.latest import InputImpl, Types
        base = folder_paths.get_temp_directory() if where == "temp" else folder_paths.get_output_directory()
        full, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, base, int(frames.shape[2]), int(frames.shape[1]))
        file = f"{filename}_{counter:05}_.mp4"
        path = os.path.join(full, file)
        comps = Types.VideoComponents(images=frames.to("cpu", torch.float32).contiguous(), audio=audio, frame_rate=Fraction(int(round(fps))))
        InputImpl.VideoFromComponents(comps).save_to(path, format=Types.VideoContainer.MP4, codec="auto", preset="ultrafast")
        return {"filename": file, "subfolder": subfolder, "type": where, "path": path}
    except Exception as exc:
        log.warning("[BS Video Tiled Refine] preview video not written: %s", exc)
        return None


def push_node_output(unique_id, entries: list[dict], animated: bool = True) -> bool:
    """Show `entries` on the node NOW (the frontend's "executed" event), while the node is still running."""
    if unique_id is None or not entries:
        return False
    try:
        from server import PromptServer  # lazy: ComfyUI only
        srv = PromptServer.instance
        output = {"images": [{k: v for k, v in e.items() if k != "path"} for e in entries], "animated": [bool(animated)]}
        srv.send_sync("executed", {"node": str(unique_id), "display_node": str(unique_id), "output": output,
                                   "prompt_id": getattr(srv, "last_prompt_id", None)}, getattr(srv, "client_id", None))
        return True
    except Exception as exc:
        log.debug("[BS Video Tiled Refine] preview not pushed to the UI: %s", exc)
        return False


def make_preview_sink(unique_id, prefix: str = "bs_continue", where: str = "temp") -> Callable:
    """A callable `(frames, audio, label, fps=24) -> entry | None` that writes one preview clip and shows the clips so far on the
    node. `sink.entries` holds what was written, for the node's final UI result."""
    entries: list[dict] = []

    def sink(frames: torch.Tensor, audio: Optional[dict], label: str, fps: float = 24.0):
        entry = write_preview_video(frames, audio, fps, f"{prefix}_{label}", where)
        if entry is not None:
            entries.append(entry)
            push_node_output(unique_id, entries)
        return entry

    sink.entries = entries
    return sink
