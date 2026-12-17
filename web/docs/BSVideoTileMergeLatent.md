# BS Video Tile Merge

Puts the latent tiles made by Video Tile Split (latent) back into one latent, blending the overlaps. On H3 the audio kept in the plan is joined back.

## How to use
1. Connect the processed tiles to **tiles**.
2. Connect the **plan** output of the same Video Tile Split (latent).
3. Decode the result, or send it to the next step.

## Settings that matter
- No settings: size, overlap, blend width and audio come from the **plan**.

## Outputs
- **LATENT**: the merged latent at the original size, audio included on H3.

## Tips
- The batch must hold one latent per tile, in the order the split gave them.
- The blend width is the **mask_blur** of the split node.
