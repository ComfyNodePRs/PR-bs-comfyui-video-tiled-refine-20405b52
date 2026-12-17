# BS Video Latent Upscale

Brings a clean video latent to a new size, snapped to the model grid. The H3 or LTX-2 audio and the noise mask pass through untouched. Use it before a sampler on a Tiled Video Model Patch.

## How to use
1. Connect the clean clip to **latent**.
2. Connect the **vae** (needed by vae_roundtrip) and, if you can, the **model**.
3. Set **scale_by**, or exact **width** and **height**.
4. Send **latent** to your sampler, and pair it with Video Conditioning Upscale when the conditioning carries keyframes or references.

## Settings that matter
- **scale_by**: factor on the pixel size. The result is snapped to 32 px on H3 and LTX.
- **width**, **height**: set both for an exact size; 0 uses scale_by.
- **upscale_method**: vae_roundtrip (default) decodes, enlarges with Lanczos and encodes again. bislerp works in latent space and is fast. On H3 use one of these two.
- **model_family**: auto; check it with Video Model Detect.

## Outputs
- **latent**: the resized latent, audio and noise mask kept.
- **info**: old and new size in cells and pixels, and the method used.

## Tips
- Refine the result with a start_sigma of about 0.5.
- Read **info** to confirm the final pixel size before the long sampling.
