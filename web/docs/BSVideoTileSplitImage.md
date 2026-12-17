# BS Video Tile Split

Cuts a clip of frames into overlapping spatial tiles, for your own per-tile processing. The tiles come out one after the other in a single batch (all frames of tile 0, then tile 1, and so on), with a plan for Video Tile Merge (image).

## How to use
1. Connect the frames to **image**.
2. Set **tile_width**, **tile_height** and **tile_overlap**.
3. Process the **tiles** batch, keeping the number of frames and their order.
4. Connect the processed batch and the **plan** to Video Tile Merge (image).

## Settings that matter
- **tile_width**, **tile_height**: tile size in pixels.
- **tile_overlap**: pixels shared by neighbouring tiles.
- **mask_blur**: width of the blend at the seams, used by the merge and capped at tile_overlap. Set it equal to the overlap for the softest blend.
- **align**: pixel multiple for tile edges; 32 for H3 and LTX. The frame is padded up to it.

## Outputs
- **tiles**: every tile as a clip, stacked in one batch.
- **plan**: the tile layout; connect it to the merge node.

## Tips
- The merge crops the padding away, so the result has the original size.
- For a complete tiled refine in one node, use Video Tiled Refine.
