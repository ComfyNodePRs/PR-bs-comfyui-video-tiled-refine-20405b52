# BS Video Sectioned Refine

The from-file version: enlarges and refines a video of any length one
section at a time and writes the result to an MP4 as it goes, so the
whole clip never sits in memory. Its file can go straight on to SeedVR2
Refine (from file).

## How to use
1. Connect **video** (LoadVideo), or type **video_path**, or connect
   frames to **images** with their **audio**.
2. Connect **model**, **vae**, **positive** and **sampler**; describe
   the footage in the prompt.
3. Set **width** / **height** to the final size (multiples of 32).
4. Run with **dry_run** on, then with **max_sections** 1 to check the
   settings on the first seconds; set it back to 0 for the whole video.

## Settings that matter
- **upscale_method**: keep `lanczos`; leave **upscale_model** empty.
- **section_frames**: frames per section, one latent each (124 on H3;
  277 or 362 give fewer joins, slower sections).
- **context**: frames of the previous refined section locked at the
  start of each one (17, 34 or 51); every join lives inside one decode.
- **denoise**: 0.6 for real footage on H3. **steps** 5 with the turbo
  LoRA on `distilled_8`, 12 on `model_curve` with the base model.
- **vram_budget**: the fewest spatial windows that fit are used; after
  an out-of-memory error pick the level below.
- **codec** / **crf**: h264 or hevc; crf 16 is visually lossless for
  most footage, 12 for a master.
- **keep_audio**: copies the source soundtrack in untouched.

## Outputs
- **video**: the written file, for SaveVideo or the next stage.
- **path**: where the file is.
- **report**: the plan and the join step of every section.
- **sections**: how many sections were refined.

## Tips
- **live_preview** shows each refined section on the node; a cancelled
  run keeps every section already written.
- Keep **free_vram_before_vae** on at 4K.
