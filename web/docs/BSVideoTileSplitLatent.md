# BS Video Tile Split

Cuts a video latent into overlapping spatial tiles, stacked along the batch, with a plan for Video Tile Merge (latent). On an H3 audio-video latent only the picture is tiled; the audio travels in the plan.

## How to use
1. Connect the clip to **latent**.
2. Connect **model** or **vae** so the node knows the model geometry.
3. Set **tile_width**, **tile_height** and **tile_overlap** in pixels.
4. Process the **tiles**, then connect them and the **plan** to Video Tile Merge (latent).

## Settings that matter
- **tile_width**, **tile_height**: tile size in pixels, turned into latent cells for you.
- **tile_overlap**: pixels shared by neighbouring tiles.
- **mask_blur**: width of the blend at the seams, used by the merge and capped at the overlap.
- **model_family**: auto; with no model or vae connected, set the family here.

## Outputs
- **tiles**: one latent per tile, stacked along the batch.
- **plan**: the tile layout and the audio; connect it to the merge node.

## Tips
- The input latent must hold one clip (batch size 1).
- Keep the number and order of the tiles until the merge.
- For a complete tiled refine in one node, use Video Tiled Refine.
