# BS Video Model Detect

Shows which video model family the pack sees and the geometry its nodes will use. Run it once when you set up a graph, or when a tiled node picks the wrong family.

## How to use
1. Connect the **model**.
2. Add the **vae** and a **latent** or **image** of your clip for the full answer.
3. Leave **model_family** on auto and run the graph.
4. Read the text the node shows on itself.

## Settings that matter
- **model_family**: auto detects MiniMax H3 or LTX-Video. Choose a family here to see what an override would give.

## Outputs
- **description**: the same text as on the node.
- **info**: the detected geometry as data.

## Tips
- The text lists the family, pixel alignment for tiles, the valid frame counts and the sigma shift.
- With a clip connected it also gives the next valid frame count for its length.
- A CONST model (H3) needs refine schedules that start below 1.0; the text reminds you.
- If auto gives the wrong family, set the same override on the tiled nodes.
