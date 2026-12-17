# BS Video Tiled Refine

Refines a finished clip at a larger size, tile by tile, so a high-resolution pass fits in VRAM. The clip is enlarged, every overlapping tile is re-sampled as a full clip by the video model at low noise, and the tiles are blended back. Works with MiniMax H3 and LTX-Video.

## How to use
1. Connect **model**, **vae**, **positive**, **negative** and a **sampler** (KSamplerSelect).
2. Connect the clip to **latent** (the H3 audio-video latent keeps its sound) or to **image** (frames).
3. Set the size with **upscale_by**, or type exact **width** and **height**.
4. Start with **start_sigma** 0.5 and **refine_steps** 6.
5. Take **image** to your video output and read **report**.

## Settings that matter
- **upscale_by** / **width**, **height**: the target size, snapped to the model grid (32 px). 1344x768 with 1.9 gives 2560x1472.
- **tile_width**, **tile_height**: 768 is a good start. Smaller tiles use less VRAM and need more samplings.
- **tile_overlap**: 96 by default. Raise it first if a seam shows.
- **mask_blur**: keep 0, the feather then spans the whole overlap.
- **start_sigma**: how much the model may change. 0.3 is a light polish, 0.45-0.55 the usual refine. Never 1.0 on H3.
- **refine_steps**: steps from start_sigma to 0 on the model's own curve, 6-8.
- **cfg**: 1.0 is the usual value.
- **mode_type**: chess lets the later tiles see refined neighbours.
- **temporal_frames**: 0 keeps the whole clip in every tile. Set a chunk length for long clips or to save VRAM.
- **color_fix**: wavelet keeps the exposure and colour of the source, so all tiles match.
- **audio_denoise**: 0 keeps the H3 / LTX-2 sound exactly as it was.

## Outputs
- **image**: the refined frames.
- **latent**: the refined latent, with the H3 audio joined back.
- **report**: canvas, tile grid, schedule and a line per tile.

## Tips
- The enlargement inside the node is Lanczos (**upscale_method** lanczos); leave **upscale_model** empty.
- Write a prompt that describes the footage: it guides every tile.
- Use **denoise** instead of start_sigma when you think in KSampler terms; 0 keeps start_sigma in charge.
- If one tile looks wrong, turn on **debug_tiles** to save what each tile received and returned.
