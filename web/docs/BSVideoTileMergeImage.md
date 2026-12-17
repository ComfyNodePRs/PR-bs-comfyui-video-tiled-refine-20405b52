# BS Video Tile Merge

Puts the tiles made by Video Tile Split (image) back into one clip, with feathered blends where they overlap.

## How to use
1. Connect the processed tile batch to **tiles**.
2. Connect the **plan** output of the same Video Tile Split (image).
3. Send the result to your video output or the next step.

## Settings that matter
- No settings: the size, overlap and blend width come from the **plan**.

## Outputs
- **IMAGE**: the merged clip at the original size.

## Tips
- The batch must hold every tile with the same number of frames, in the order the split gave them.
- The blend width is the **mask_blur** of the split node; raise it there if a seam shows.
