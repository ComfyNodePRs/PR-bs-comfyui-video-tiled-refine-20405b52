# BS Video Continue Conditioning Set

Uses a ready conditioning as one reference set of Video Continue.
Build it with the core MiniMax H3 Reference to Video node, with its own
prompt and references, and chain one set per pass you want to vary.

## How to use
1. Build a positive with MiniMax H3 Reference to Video (prompt, up to 9
   reference images, 3 videos with their sound, 3 audios).
2. Connect it to **conditioning**.
3. To add another set, connect this node's **ref_sets** to **previous**
   of the next Conditioning Set or Reference Set node.
4. Connect the last node of the chain to **reference_sets** on Video
   Continue.

## Settings that matter
- **label**: a name for the set, shown in the report.
- **previous**: the sets before this one; Conditioning Sets and
  Reference Sets mix freely in one chain.

## Outputs
- **ref_sets**: the chain so far, for **previous** of the next set or
  **reference_sets** of Video Continue.

## Tips
- The conditioning is used as it is. The clip's current tail and the
  motion reference of Video Continue are added to it as extra,
  unnamed references; your prompt cannot name them.
- To have them named in the prompt, use Video Continue Reference Set
  instead: that node's material is tokenized by Video Continue.
