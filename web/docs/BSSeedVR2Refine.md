# BS SeedVR2 Refine

Cleans up and rebuilds fine detail in a clip with SeedVR2 at the clip's
own resolution: the picture is not enlarged. It goes last, once the clip
is at its final size, and its frames go to CreateVideo.

## How to use
1. Load SeedVR2 with UNETLoader (seedvr2_7b_int8_convrot) into
   **model**; connect seedvr2_ema_vae_fp16 to **vae** and
   KSamplerSelect `euler` to **sampler**.
2. Connect the frames to **image**, already at the size you want.
3. Turn **preview_blur_only** on, wire **blur_preview** to Preview
   Image and tune **pre_blur**; then turn it off.
4. Run once with **dry_run** on and read **report**, then run.

## Settings that matter
- **pre_blur**: blur of the frames the model sees, in pixels. SeedVR2
  rebuilds detail best on a softened base; 0.6-1.5 is typical, tuned
  per clip. The colour match and the blend use the unblurred source.
- **strength**: blend over the source. 1 = full SeedVR2; 0.5 is a light
  refine that keeps skin and grain natural.
- **denoise**: keep 1.0, the one-step regime the model is trained on.
- **color_correction**: `wavelet` matches colour and exposure to the
  source per window.
- **vram_budget_gb** / **reserved_gb**: your card's VRAM and what the
  weights need (10 for the 7B int8, 8.5 for the 3B). After an
  out-of-memory error lower the budget.
- **section_frames** / **section_overlap**: 33 and 4 suit the model's
  temporal window.

## Outputs
- **image**: the cleaned frames, same size as the input.
- **report**: sections, windows, VRAM per step and the measured speed.
- **sections** / **windows**: how many were used.
- **blur_preview**: the first **preview_frames** frames, blurred.

## Tips
- For long videos use SeedVR2 Refine (from file).
- Paste the measured speed into **seconds_per_unit**.
