# BS Video Continue

Grows a clip on MiniMax H3 (ref2va or fl2va) to a target length, pass
after pass, in one prompt. Each pass starts from the locked tail of the
clip so far, so every join lives inside one decode.

## How to use
1. Connect **model**, **vae** and **sampler**; connect the clip to
   **video**, or leave it empty to start from scratch.
2. Connect the MiniMax **clip** and write **prompt** (what the camera
   keeps doing), or connect your own **positive**, or chain Reference
   Set / Conditioning Set nodes into **reference_sets**.
3. For sound, connect the H3 **audio_vae** and the clip's **audio**.
4. Set **total_seconds**; run once with **dry_run** on, then run.

## Settings that matter
- **width** / **height**: inference size (1344 x 768 is H3's 16:9
  canvas). The clip must match, or turn on **auto_resize**.
- **context**: tail frames each pass sees, locked. `short` (17) joins
  well; 34 or 51 when the motion needs more history.
- **generation_frames**: frames per pass (124 = 5 s, up to 362).
  **steps**: 4 with the 4-step LoRA, 12-20 with the base model.
- **add_current_tail**: each pass also sees the clip's current tail as
  a reference video, so speed and look follow the latest pass.
- **motion_video**: a long reference (a previz of the camera move),
  synced with **motion_sync**. **motion_init** starts the new frames
  from it; then turn **motion_reference** off and use
  **motion_init_blur** so only masses and movement carry over.

## Outputs
- **image** / **audio**: source plus continuation; **new_frames**: the
  continuation alone.
- **report**: plan, join steps, continuity check; **passes**: count.

## Tips
- Reference Set nodes and a motion reference work with **clip**
  connected. Reference videos add tokens to every step: keep them
  short, or lower **motion_scale** / **ref_video_scale**.
- **loop** makes the last pass bridge the tail back to frame 0;
  **live_preview** shows every pass on the node.
