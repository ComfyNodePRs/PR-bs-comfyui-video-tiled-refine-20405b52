# BS SeedVR2 Refine

The from-file version: cleans up a video of any length with SeedVR2,
one section at a time, at the video's own resolution (the picture is not
enlarged), and writes the result to an MP4 as it goes.

## How to use
1. Load SeedVR2 with UNETLoader (seedvr2_7b_int8_convrot) into
   **model**; connect seedvr2_ema_vae_fp16 to **vae** and
   KSamplerSelect `euler` to **sampler**.
2. Connect the source to **video** (LoadVideo, or the video output of
   Video Sectioned Refine from file), or type **video_path**, or
   connect frames to **images** with their **audio**.
3. Run with **dry_run** on, then with **max_sections** 1 to test
   **pre_blur** and **strength** on the first seconds; set it back to 0
   for the whole video.

## Settings that matter
- **pre_blur**: blur of the frames the model sees, in pixels; 0.6-1.5
  is typical, tuned per clip. The colour match and the blend use the
  unblurred source.
- **strength**: blend over the source; 1 = full SeedVR2, 0.5 a light
  refine.
- **denoise**: keep 1.0, the trained one-step regime.
- **vram_budget_gb** / **reserved_gb**: your card's VRAM and what the
  weights need (10 for the 7B int8, 8.5 for the 3B). After an
  out-of-memory error lower the budget.
- **codec** / **crf**: h264 or hevc; crf 16 is visually lossless for
  most footage, 12 for a master.

## Outputs
- **video** / **path**: the written file and where it is.
- **report**: the plan and the measured speed.
- **sections**: how many sections were cleaned.

## Tips
- Tune **pre_blur** on a short clip with SeedVR2 Refine and its
  **blur_preview**, then use the same value here.
- **live_preview** shows every section on the node; a cancelled run
  keeps every section already written.
