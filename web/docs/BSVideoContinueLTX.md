# BS Video Continue LTX

Builds a long clip on LTX-2.x / 2.5 in chained passes; each pass starts
from the locked tail of the clip so far, so every join lives inside one
decode. It starts from scratch or continues a clip, and can take its
camera move from a previz. Video only.

## How to use
1. Connect an LTX **model**, its **vae**, **positive** (LTXVConditioning
   or the text encoder), **negative** and **sampler**.
2. Connect **video** to continue a clip, or **first_frame** for the look
   of a new shot.
3. Connect **sigmas** from your LTX schedule, or leave it empty and the
   node builds one from **steps**, **max_shift**, **base_shift** and
   **terminal**.
4. Set **total_seconds**, run once with **dry_run** on, read **report**,
   then run.

## Settings that matter
- **fps**: 24 for LTX-2.5, 25 for LTX-2; written into the conditioning.
- **context**: tail frames locked at the start of each pass (`normal` =
  17 frames, 3 latent frames).
- **generation_frames**: frames per pass, 8n+1 (121 = 5 s at 24 fps).
- **cfg**: 1 for the distilled model, 3-4 for dev.
- **motion_video** + **motion_init**: the new frames start from the
  previz, so the camera move comes from it; prompt and first frame give
  the look.
- **motion_init_sigma**: start at 0.99-0.995 and sweep; higher keeps
  less of the previz look, lower holds the move more firmly.
- **motion_init_blur** / **motion_init_gray**: carry over masses and
  movement only. Scale the blur with the resolution.

## Outputs
- **image**: source plus continuation; **new_frames**: the new part.
- **report**: the pass plan, the joins and the measured speed.
- **passes**: how many passes ran.

## Tips
- **live_preview** shows every pass on the node while it runs.
- **stage_prefix** saves the clip after every pass.
