# BS Video Refine Stage Save

Ends a refine stage: writes its frames, soundtrack, frame rate and
report to one file in the ComfyUI output folder. The next stage loads it
with Video Refine Stage Load in a separate prompt, so only one model is
loaded at a time.

## How to use
1. Connect the frames of the stage to **image** (for example the image
   output of Video Refine Phase).
2. Connect the original soundtrack to **audio** and its frame rate to
   **fps** (both from GetVideoComponents).
3. Connect the stage's **report** if you want it kept with the file.
4. Give the stage a **stage_name** and run the prompt.
5. In the next prompt, load it with Video Refine Stage Load under the
   same name.

## Settings that matter
- **stage_name**: the file name inside `bs_refine_stages` in the output
  folder. A file with the same name is overwritten.
- **precision**: `fp16` halves the file (2560 x 1440 x 120 frames is
  about 2.6 GB); `fp32` is exact.
- **fps**: the frame rate carried to the next stage.
- **audio_latent**: an H3 or LTX-2 audio latent, if you prefer to
  decode the sound in the next stage.

## Outputs
- **path**: the full path of the written file. The node also shows a
  short summary of what was saved.

## Tips
- Run each stage as its own prompt: when the next prompt starts,
  ComfyUI drops the previous models from RAM and VRAM.
- Use a new **stage_name** per stage to keep every intermediate result
  to compare.
