# BS Video Sectioned Refine

Refines a clip at its final size with every spatial window fused at
every sampling step, so the whole frame follows one trajectory, with no
tile seams. Send the result to CreateVideo, SeedVR2 Refine or Video
Refine Stage Save.

## How to use
1. Enlarge the frames with Upscale Image set to `lanczos`, both sides
   multiples of 32 (2560 x 1440, 1920 x 1088, 2048 x 1152).
2. Connect them to **image**, plus **model**, **vae**, **positive**,
   **negative** and **sampler**. Describe the footage in the prompt.
3. Run once with **dry_run** on and read **report** (sections, windows,
   tokens per forward, time estimate), then switch it off and run.

## Settings that matter
- **temporal_mode**: `joint windows` (default) denoises the clip once,
  temporal windows fused like the spatial ones: no join. `sequential
  sections` chains clips too long to hold as one latent.
- **section_frames** / **section_overlap**: the temporal window (124 /
  22 on H3).
- **vram_budget**: tokens per forward; the fewest windows that fit are
  used. After an out-of-memory error pick the level below.
- **window_mode**: `fewest windows` is fastest; `native canvas windows`
  uses H3's 768p canvas.
- **denoise**: 0.6 for real footage on H3. **steps** 5 with the turbo
  LoRA on `distilled_8`, 12 on `model_curve` with the base model.
- **continuity**, **shared_noise**, **h3_guide**, **overlap_blend**: for
  `sequential sections` only.

## Outputs
- **image**: the refined frames, same size as the input.
- **report**: the plan, a continuity check and, with several windows, a
  seam check. **sections** / **windows**: how many were used.

## Tips
- In the continuity check, below x1.5 is in line with the source.
- Keep **free_vram_before_vae** on at 4K; **stage_prefix** also saves
  every finished section to disk.
