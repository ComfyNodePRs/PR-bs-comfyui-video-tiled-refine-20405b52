# BS Video Conditioning Upscale

Moves clip-level conditioning to the grid of an enlarged latent. H3 keyframes and references follow the new size; LTX guide frames are removed. Place it between Video Latent Upscale and your sampler.

## How to use
1. Connect your **positive** and **negative**.
2. Connect the original latent to **source_latent**.
3. Connect the enlarged latent (Video Latent Upscale) to **target_latent**.
4. Send the two outputs to the guider of the refine sampler.

## Settings that matter
- **upscale_method**: how the conditioning latents are resized; bislerp is the default (vae_roundtrip is read as bislerp here).
- **rescale_refs**: on, H3 references grow by the same factor, so they keep their size relative to the frame. Keyframes always move to the new grid.
- **model_family**: auto; connect **model** or **vae** to help the detection.

## Outputs
- **positive**, **negative**: the conditioning on the new grid.

## Tips
- Both grids are read from the two latents: there is nothing to type by hand.
- Tiled Video Sampler does this step for you; this node is for your own sampler chain.
