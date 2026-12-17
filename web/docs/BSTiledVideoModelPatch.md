# BS Tiled Video Model Patch

Gives the model a tiled mode: at every sampling step it runs on overlapping windows of the latent and the predictions are fused. Use it to sample a latent that is too large for one pass with any sampler node. Works with MiniMax H3 and LTX-Video.

## How to use
1. Connect your **model**, and the **vae** if you have it at hand.
2. Set the window size with **tile_width** and **tile_height**.
3. Send the patched MODEL to your guider and SamplerCustomAdvanced.
4. Give the sampler the enlarged latent (Video Latent Upscale) and a schedule that starts near sigma 0.5.
5. Move keyframes and references to the new size with Video Conditioning Upscale.

## Settings that matter
- **tile_width**, **tile_height**: window size in pixels, turned into latent cells for you. Larger windows mean fewer windows per step.
- **tile_overlap**: how much the windows share, in pixels.
- **temporal_tile**: 0 keeps the whole clip in every window. A frame count splits LTX-Video clips in time; H3 stays whole.
- **temporal_overlap**: frames shared by temporal windows.
- **fuse_method**: pyramid by default; gaussian, overlap-linear and flat are the other blends.
- **model_family**: auto; check it with Video Model Detect.

## Outputs
- **MODEL**: the same model with the tiled mode installed.

## Tips
- On H3 the schedule must start below 1.0, around 0.5, so the source clip keeps its weight.
- Tiled Video Sampler does the enlargement, the conditioning and the schedule in one node.
