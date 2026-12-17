# BS Video Bridge

Generates the frames that join two clips on MiniMax H3 (ref2va or fl2va
checkpoint) in one generation: the tail of clip A and the head of clip
B are locked, the frames between them are new. The output is A + new
frames + B, ready for CreateVideo.

## How to use
1. Connect **model**, **vae** and **sampler**, and the clips to
   **video_a** (before the gap) and **video_b** (after it).
2. Connect the MiniMax **clip** and write **prompt**: the continuous
   camera move that joins the clips. The node builds the conditioning
   and its references itself. Or connect your own **positive**.
3. For sound, connect the H3 **audio_vae** plus **audio_a** and
   **audio_b**: the gap's audio continues both soundtracks.
4. Run once with **dry_run** on and read **report**, then run.

## Settings that matter
- **width** / **height**: inference size; 1344 x 768 is H3's 16:9
  canvas. Both clips must match, or turn on **auto_resize**.
- **generation_frames**: length of the one generation (124 = 5 s, up to
  362). The contexts come out of it; the report prints the split.
- **context**: frames of A and B the model sees, whole 17-frame VAE
  clips. `normal` (17 / 22) is the usual choice.
- **reference_mode**: the default (A's last frame, B's first frame and
  a short A tail clip) shows the camera's real speed and look.
  **ref_tail_frames** sets that clip's length (56 = 17 tokens).
- **steps**: 12-20 on `simple` with the base model, 4 with a 4-step
  LoRA, 8 with the 8-step LoRA. **cfg** stays 1.

## Outputs
- **image** / **audio**: A + fill + B, picture and sound.
- **fill** / **fill_frames**: the new frames alone and their count.
- **bridge_clip**: the working clip, contexts and fill.
- **report**: the split, a continuity check and a fill anatomy line.

## Tips
- The fill anatomy line says how close the first and last new frames
  sit to A's last and B's first frame.
- Trim the clips in the loaders first: the references follow the trim.
