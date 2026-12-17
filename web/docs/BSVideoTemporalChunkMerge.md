# BS Video Temporal Chunk Merge

Joins the chunks made by Video Temporal Chunk Split back into one latent, crossfading the shared frames. On H3 the audio kept in the plan is joined back.

## How to use
1. Connect the processed chunks to **chunks**.
2. Connect the **plan** output of the same Video Temporal Chunk Split.
3. Decode the result, or send it to the next step.

## Settings that matter
- No settings: chunk positions, overlaps and audio come from the **plan**.

## Outputs
- **LATENT**: the full-length latent, audio included on H3.

## Tips
- The batch must hold one latent per chunk, in the order the split gave them.
- For a longer crossfade, raise **overlap_frames** on the split node.
