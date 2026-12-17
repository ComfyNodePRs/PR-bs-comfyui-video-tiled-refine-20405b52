# BS Video Continue Reference Set

One set of references for one pass of Video Continue: images, videos
with their soundtracks, audios and an optional prompt of its own, the
same material MiniMax H3 Reference to Video accepts. Chain several sets
and Video Continue deals them to its passes.

## How to use
1. Connect the pictures to **image_1**, **image_2** ... (up to 6, one
   frame each). They become `<Picture 1>`, `<Picture 2>` ... in the
   prompt.
2. Connect short reference clips to **video_1** ... (up to 3), with
   their sound on **video_audio_1** ... if they have one.
3. Connect standalone sound references to **audio_1** ... (up to 3).
4. To add another set, connect this node's **ref_sets** to **previous**
   of the next Reference Set node.
5. Connect the last node of the chain to **reference_sets** on Video
   Continue, and connect the MiniMax **clip** there too.

## Settings that matter
- **prompt**: optional text for the passes that use this set; name its
  tags (`<Picture 1>`, `<Video 1>`, `<Audio 1>`). Empty = the prompt of
  Video Continue.
- **previous**: the sets before this one. Pass 1 uses the first set of
  the chain.

## Outputs
- **ref_sets**: the chain so far, for **previous** of the next set or
  **reference_sets** of Video Continue.

## Tips
- All the material of one node goes to the same pass; use one node per
  pass you want to vary.
- Reference videos add their tokens to every step: keep them short (56
  frames = 17 tokens), or lower **ref_video_scale** on Video Continue.
- **reference_order** on Video Continue picks sequential, random or
  shuffled dealing.
