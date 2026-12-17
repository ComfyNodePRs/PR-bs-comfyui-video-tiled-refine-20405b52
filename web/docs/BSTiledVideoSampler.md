# BS Tiled Video Sampler

Enlarges a clean video latent and refines it in one node. At every sampling step the model runs on overlapping windows that are fused before the next step, so the whole frame follows one trajectory. Works with MiniMax H3 and LTX-Video.

## How to use
1. Connect **model**, **positive**, **negative**, a **sampler** and a **noise** (RandomNoise).
2. Connect the clean first-pass clip to **latent** (the H3 audio-video latent is fine).
3. Connect the **vae**: the default enlargement needs it.
4. Set **upscale_by**, or exact **width** and **height**.
5. Decode the output latent with your usual VAE decode.

## Settings that matter
- **upscale_by**: the target size, snapped to the model grid. Use 1.0 when the latent already has the final size.
- **latent_upscale_method**: keep vae_roundtrip (decode, Lanczos, encode). On H3 use vae_roundtrip or bislerp.
- **start_sigma**: 0.45-0.55 for a refine, lower for a light polish. Never 1.0 on H3.
- **refine_steps**: 6 is a good value.
- **tile_width**, **tile_height**: 1024 by default. Fewer, larger windows run faster.
- **tile_overlap**: 64 is enough, the windows are fused at every step.
- **fuse_method**: pyramid is the default blend of the windows.
- **temporal_tile**: 0 keeps the whole clip in every window (H3 always does).
- **audio_denoise**: 0 keeps the sound of the input.

## Outputs
- **LATENT**: the refined latent at the new size, audio included on H3.

## Tips
- The node moves keyframes and references in the conditioning to the new size for you.
- The node shows the step and the time left while it runs.
- For a pixel-space refine with a report, use Video Tiled Refine.
