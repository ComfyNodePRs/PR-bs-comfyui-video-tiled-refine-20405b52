# BS Video Refine Phase

Takes a clip to a chosen size on one video model (MiniMax H3 or
LTX-Video), frames in and frames out: from GetVideoComponents or Video
Refine Stage Load to Video Refine Stage Save or CreateVideo.

## How to use
1. Connect **model**, **vae**, **positive**, **negative** and
   **sampler** of one model, already patched with its LoRA.
2. Connect the frames to **image** and describe the footage in the
   prompt: it guides every tile.
3. Pick **target**: a long-edge preset, `model native canvas`,
   `same size` for a polish, or `custom`.
4. Run once with **dry_run** on and read **report** (passes, tiles,
   chunks, time estimate), then switch it off and run.

## Settings that matter
- **target_width** / **target_height**: for `custom`; set both for an
  exact size such as 2048 x 1152, or one to keep the aspect.
- **max_jump**: largest enlargement per pass (1.5); the node chains as
  many passes as the target needs.
- **start_sigma**: 0 = automatic, 0.55 on the first jump down to 0.35
  on the last. **denoise** above 0 replaces it (KSampler-style).
- **scheduler**: `model_curve` with the base model, `distilled_8` with
  a few-step turbo LoRA.
- **tile_size** / **temporal_frames**: 0 = family defaults; lower them
  to use less VRAM. **tile_shape** `native canvas` makes every H3 tile
  a full 768p canvas of the target aspect.
- **native_first_pass**: H3 sources below 768p are first regenerated
  whole at the native canvas.

## Outputs
- **image**: the frames at the target size; **width** / **height**.
- **report**: passes, tiles, chunks and the measured speed; **passes**
  holds the passes this phase built.

## Tips
- Keep **upscale_method** on `lanczos` and **upscale_model** empty.
- Paste the `measured ... s per unit` value into **seconds_per_unit**.
- **debug_tiles** saves every tile's middle frame to locate a change.
