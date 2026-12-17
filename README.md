# Bone-Studio Video Tiled Refine — for ComfyUI

> **EN** · Generative **hires-fix for video models** (MiniMax H3 and LTX-Video) that fits in 24 GB: the clip
> is re-sampled in overlapping **spatial tiles** (each a full clip, so the video model keeps temporal
> coherence) and optional **temporal chunks**, then blended back with feathered masks. Long clips are refined
> section by section and streamed to disk, SeedVR2 adds a same-resolution clean-up, and the generate nodes
> continue a clip or bridge two clips with new frames.
>
> **ES** · **Hires-fix generativo para modelos de vídeo** (MiniMax H3 y LTX-Video) que cabe en 24 GB: el clip
> se vuelve a samplear en **tiles espaciales** solapados (cada tile es un clip completo, así el modelo de vídeo
> mantiene la coherencia temporal) y opcionalmente en **chunks temporales**, y se recompone con máscaras
> difuminadas. Los clips largos se refinan por secciones y se escriben a disco sobre la marcha, SeedVR2 añade
> una limpieza a la misma resolución, y los nodos de generación continúan un clip o unen dos clips con
> fotogramas nuevos.

![License: GPL v3](https://img.shields.io/badge/License-GPLv3-AC1F23.svg)
&nbsp;·&nbsp; ComfyUI ≥ 0.30 &nbsp;·&nbsp; Python 3.10–3.13 &nbsp;·&nbsp; torch + ComfyUI internals only

Supported model families: **MiniMax H3** (joint audio-video latent, CONST flow, sigma shift 12 / 3) and
**LTX-Video 0.9.x / 2.x**. The family is detected from the loaded model, VAE and latent (`model_family` =
`auto`); the **Video Model Detect** node shows what was detected. SeedVR2 (native in ComfyUI) is used by the
SeedVR2 nodes as a clean-up model. Requires ComfyUI **>= 0.30.0** (the release that added MiniMax H3 core
support). No extra pip dependencies.

Typical use: H3 generates natively at 1344x768; a local 2560x1440 needs a second generative pass, and a
full-frame 2K pass does not fit in 24 GB. This pack runs that pass tile by tile, or window by window.

## Install

**ComfyUI-Manager or the Comfy Registry:** search for **Bone-Studio Video Tiled Refine** (publisher
`bonestudio`, id `bs-comfyui-video-tiled-refine`), or with the Comfy CLI:

```bash
comfy node install bs-comfyui-video-tiled-refine
```

**By hand:** clone the repository into `ComfyUI/custom_nodes/` and restart ComfyUI. Nothing to `pip install`.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/juangea/bs-comfyui-video-tiled-refine
```

## Nodes

All nodes live under `Bone-Studio/video/tiled_refine`, in four submenus (18 nodes in the search, plus 7 kept for
older graphs).

### refine

* **Video Tiled Refine (pixel)** — USDU-style generative hires-fix of one clip. Source clip (IMAGE or LATENT)
  -> VAE decode -> pixel upscale (Lanczos or an UPSCALE_MODEL) -> spatial tile grid -> per tile: crop the
  current canvas (refined neighbours give context), VAE encode, sample from `start_sigma`, VAE decode,
  feathered paste -> optional seam-fix pass -> optional temporal chunk crossfade. Key inputs: `upscale_by` (or
  exact `width` / `height`), `tile_width` / `tile_height` / `tile_overlap` / `tile_padding`, `start_sigma`
  (0.45-0.55) or `denoise`, `refine_steps` (6-8), `temporal_frames` / `temporal_overlap` (snapped to the model
  grid: H3 17k+5, LTX 8n+1), `color_fix` (wavelet: exposure and colour from the source, detail from the model),
  `audio_denoise` (0 keeps the H3 / LTX-2 audio exactly). Outputs: `image`, `latent` (AV re-joined for H3) and a
  `report` with every decision.
* **Video Refine Phase (one model, frames -> target size)** — frames in, frames out, on one model. Pick
  `target` (1080p / 2K / 3.5K / 4K UHD by long edge, the model's native canvas, same size, or custom); the node
  chains as many tiled pixel passes as `max_jump` needs (864x480 -> 2560x1408 = native regeneration, then
  x1.5, x1.5), each with temporal chunks and the colour fix. `start_sigma` 0 = automatic ramp 0.55 -> 0.35
  across the jumps; `denoise` is the KSampler-style alternative. `tile_shape` = native canvas makes every H3
  tile a full 768p canvas of the target aspect. `dry_run` prints passes, tiles, chunks and the ETA.
* **Video Sectioned Refine (long clips, joint windows, locked overlap)** — refine at the final size with
  every spatial window fused at every sampling step (Mixture of Diffusers), so the whole frame follows one
  trajectory: no seams and no exposure drift. `temporal_mode` = joint windows denoises the clip once with
  temporal windows fused the same way; sequential sections chain long clips through a locked overlap.
  `vram_budget` picks the fewest windows that fit (tokens per DiT forward).
* **Video Sectioned Refine (from file: any length, streamed to disk)** — the same refine for a video of any
  length: the source (LoadVideo, a path, or frames + audio) is decoded section by section, upscaled to the
  target, refined, and encoded into the output file as it comes (h264 / hevc), the soundtrack copied in. Every
  section starts with the previous section's refined tail, locked, so each join lives inside one decode.
  `max_sections` refines the first sections only, as a quick settings check.
* **Video Refine Stage Save / Load** — write the frames, audio, fps and report of a stage to
  `<output>/bs_refine_stages/<name>.safetensors` and read them back in another prompt, so two models never
  share RAM and VRAM. The loader re-executes when the file changes.

### seedvr2

* **SeedVR2 Refine (same resolution, pre-blur, windows + sections)** — SeedVR2 (`seedvr2_7b_int8_convrot` +
  `seedvr2_ema_vae_fp16`) as a one-step restorer at the input's own resolution: `pre_blur` (the frames the
  model sees, 0.6-1.5 typical), `strength` blend over the unblurred source, per-window colour match, spatial
  windows from `vram_budget_gb` - `reserved_gb`, 4n+1 sections primed with the previous output and
  crossfaded. `preview_blur_only` shows the blurred frames on `blur_preview` so `pre_blur` can be tuned in
  seconds.
* **SeedVR2 Refine (from file: any length, streamed to disk)** — the same clean-up streamed from a file (or
  frames + audio) to an output file, one section at a time.

### generate

* **Video Continue (H3 ref2va: extend a clip seamlessly to a duration, pass after pass)** — continues a clip
  (or generates a shot from scratch) up to `total_seconds` in one prompt. Every pass generates
  `generation_frames` frames whose first frames are the clip's locked tail (whole 17-frame VAE clips); the pass's
  decode replaces that tail, so each join lives inside one decode. References (images, videos, audios) come
  from the node's own cuts of the source, or from chained reference sets dealt to the passes sequentially, at
  random or shuffled. The soundtrack is continued the same way with the H3 audio VAE. `motion_video` drives the
  camera move (as a synced reference and / or as the init of the new frames); `loop` closes the clip into a
  seamless loop; `live_preview` shows every pass on the node.
* **Video Continue LTX (LTX-2.x / 2.5: long clip in passes, the camera move of a previz)** — the LTX version:
  8n+1-frame passes whose first 8m+1 frames are the locked tail, an optional `first_frame` for the look, and
  the motion init from a previz (`motion_init_sigma`, `motion_init_blur`, `motion_init_gray`). Video only.
* **Video Continue Reference Set** — one set of references (up to 6 images, 3 videos with their
  soundtracks, 3 audios, an optional prompt) for one pass of Video Continue; chain several with `previous`.
* **Video Continue Conditioning Set** — a ready conditioning (for example the positive of the core MiniMax H3
  Reference to Video node) used as one set.
* **Video Bridge (H3 ref2va: generate the frames that join two clips)** — one generation of
  `generation_frames` frames = [tail of A | new frames | head of B], A and B locked, the conditioning built
  from `clip` + `prompt` with reference frames cut from the two clips (or your own `positive`), the gap's audio
  generated to continue both soundtracks. The output is A + fill + B with the original frames untouched.

### advanced

* **Video Bridge Reference Frames** — A's last frame, B's first frame and short reference clips cut from
  both, ready for MiniMax H3 Reference to Video.
* **Video Model Detect** — the detected family and the geometry the nodes will use (alignment, frame grid,
  CONST sampling, sigma shift).
* **Tiled Video Model Patch (MultiDiffusion)** — installs a tiled context handler on the MODEL: at every
  step the model runs on overlapping windows of the latent and the predictions are fused (`pyramid`,
  `gaussian`, `overlap-linear`, `flat`). Use it with any sampler (SamplerCustomAdvanced etc.) on a latent that
  does not fit in VRAM in one pass.
* **Video Latent Upscale (AV aware)** — resizes a clean video latent (`vae_roundtrip`, `bislerp`,
  `nearest-exact`, ...), audio and noise mask untouched, snapped to the model alignment. On H3 use
  `vae_roundtrip` or `bislerp`: componentwise interpolation of H3 tokens gives a frosted-glass look after
  refining.
* **Video Conditioning Upscale** — moves clip-level conditioning to an upscaled latent grid (H3 keyframes and
  references; LTX guide frames are stripped), reading both grids from the two latents.

The composable tiling nodes of earlier releases (Tiled Video Sampler, Video Tile Split / Merge for images and
latents, Video Temporal Chunk Split / Merge) are kept so saved graphs still load, and are hidden from the
node search.

## The sigma trap (H3)

MiniMax H3 is a CONST flow model with sigma shift ~12: `noisy = sigma * noise + (1 - sigma) * clean`, so a
schedule that starts at sigma 1.0 ignores the source clip, and `start_sigma` is a noise level, not a fraction
of steps: at 0.5 the tile starts as 50 % noise + 50 % source, at 0.3 as a light polish. With shift 12 only a
small part of a normal schedule lies below 0.5 (a 12-step `simple` schedule cut there leaves one step).
`refine_steps` therefore builds the requested number of steps from `start_sigma` down to 0 on the model's own
shift-aware curve. With `refine_steps` 0 the `sigmas` input is cut at `start_sigma` instead: feed it a schedule
with many steps (60-80 on H3). `denoise` > 0 converts a KSampler-style strength on the model's curve.

## Quality and memory tips

* **Jump at most x1.5 per pass** on real footage, and regenerate sub-768p sources at H3's native canvas first:
  Video Refine Phase does both by default.
* **Describe the footage in the prompt.** The prompt guides every tile and every window.
* **Feather the whole overlap** (`mask_blur` 0) and keep the wavelet colour fix on: tiles then share the
  source's exposure and colour.
* **Fit the machine first.** Smaller tiles or windows and shorter temporal chunks lower VRAM; `dry_run` and
  the report show tiles, tokens per forward and the ETA before anything is sampled. Keep `tiled_vae` and
  `free_vram_before_vae` on at 4K.
* The pixel canvas lives on the CPU as float32 (2560x1440 x 124 frames is ~5.5 GB of RAM); the from-file
  nodes keep only one section in memory, whatever the video length.
* H3 runs with batch size 1.

## Tests

`python -m pytest tests -q` runs 163 CPU tests against a fake ComfyUI stack: frame-grid arithmetic (H3
`17k+5`, audio length), tile grids and alignment, feather and fusion maths (parity with core context
windows), CONST-safe schedules, family detection, per-tile conditioning, full Tier 1 runs (a block-exact fake
VAE and an identity sampler must return the input clip), temporal chunk merging, MultiDiffusion fusion on plain
and packed H3 latents, phases, sectioned and streamed refines, SeedVR2, Video Continue, Video Bridge, stage
files and the node schemas and submenus.

## License

GPL-3.0-only. Copyright (C) 2026 Enob-Studio S.L. and Juan Gea. See `LICENSE` and `NOTICE` ("Bone-Studio" is
a trademark of Enob-Studio S.L. and is not covered by the GPL).
