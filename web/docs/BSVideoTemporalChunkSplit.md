# BS Video Temporal Chunk Split

Cuts a video latent into overlapping pieces in time, stacked along the batch, with a plan for Video Temporal Chunk Merge. On an H3 audio-video latent only the picture is cut; the audio travels in the plan.

## How to use
1. Connect the clip to **latent**.
2. Connect **model** or **vae** so the node knows the frame grid.
3. Set **chunk_frames** and **overlap_frames**.
4. Process the **chunks**, then connect them and the **plan** to Video Temporal Chunk Merge.

## Settings that matter
- **chunk_frames**: frames per chunk, snapped down to the model grid (H3 17k+5, LTX 8n+1). 73 is the default.
- **overlap_frames**: frames shared by consecutive chunks, snapped so every chunk starts on a latent block. 22 is a valid H3 value.
- **model_family**: auto; with no model or vae connected, set the family here.

## Outputs
- **chunks**: one latent per chunk, stacked along the batch.
- **plan**: chunk positions and the audio; connect it to the merge node.

## Tips
- The input latent must hold one clip (batch size 1).
- On H3 good overlaps are 5, 22 or 39 frames; on LTX 1, 9 or 17.
- Video Tiled Refine has the same chunking built in (**temporal_frames**).
