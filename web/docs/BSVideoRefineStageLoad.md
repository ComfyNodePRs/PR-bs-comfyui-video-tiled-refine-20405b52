# BS Video Refine Stage Load

Starts the next refine stage from a file written by Video Refine Stage
Save: the frames for the next refine node, the soundtrack and frame
rate for CreateVideo.

## How to use
1. Type the **stage_name** you gave Video Refine Stage Save.
2. Connect **image** to the next refine node (for example Video Refine
   Phase or Video Sectioned Refine).
3. Connect **audio** and **fps** to CreateVideo for the final video.
4. Run the prompt.

## Settings that matter
- **stage_name**: the same name as on the save node. Files live in
  `bs_refine_stages` in the ComfyUI output folder.

## Outputs
- **image**: the saved frames.
- **audio**: the saved soundtrack, or None when the stage has none.
- **audio_latent**: the saved audio latent, or None.
- **fps**: the saved frame rate.
- **info**: what the file holds, the previous stage's report and the
  list of stages in the folder.

## Tips
- The node re-runs on its own when the file changes, so saving the
  stage again under the same name refreshes the next stage.
- Read **info** to check the size, frame count and report of the
  previous stage before you run the next one.
- A wrong name stops with an error that lists the stages available.
