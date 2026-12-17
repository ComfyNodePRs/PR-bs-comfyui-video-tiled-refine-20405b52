# BS Video Bridge Reference Frames

Cuts the reference material for a bridge from the two clips: the
picture at each end of the gap and short clips around it. Use it when
you build the Video Bridge conditioning yourself with the core MiniMax
H3 Reference to Video node.

## How to use
1. Connect the same clips you give Video Bridge to **video_a** (before
   the gap) and **video_b** (after it).
2. Wire **a_last** and **b_first** to the reference images of MiniMax
   H3 Reference to Video: `<Picture 1>` and `<Picture 2>`.
3. Wire **a_tail** to a reference video, `<Video 1>`, when the camera
   speed matters.
4. Connect that node's positive to **positive** on Video Bridge.

## Settings that matter
- **tail_frames**: length of **a_tail** and **b_head** (56 by default).
  It snaps to 17k+5 frames and is capped at the clip length. 56 frames
  are 17 tokens, about half the cost of a 124-frame bridge; a reference
  video adds its tokens to every step.

## Outputs
- **a_last**: the last frame of A.
- **b_first**: the first frame of B.
- **a_tail**: the last frames of A, a short reference video.
- **b_head**: the first frames of B, a short reference video.

## Tips
- Name the tags in your prompt (`<Picture 1>`, `<Picture 2>`,
  `<Video 1>`) in the order you wired them.
- Video Bridge can cut the same material itself: connect **clip** and
  write its **prompt** instead.
