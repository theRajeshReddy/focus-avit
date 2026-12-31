# Method

The [manuscript](../paper/main.pdf) defines the causal controller and its reliability rules in Section 3.

![Architecture](figures/architecture.png)

| Stage | Role | Origin |
|---|---|---|
| Priority map | Prior segmentation and optional RGB surprise guide spatial sampling | Focus Only on What's Important |
| Mixed-resolution tokens | Quadtree converts requested detail to a budget-capped partition | Active Vision Transformers plus Focus-aViT allocation |
| Frozen encoder | Produces spatial feature representations from the selected layout | Active Vision Transformers |
| Feature projections and decoder | Bridge frozen features to object segmentation | Projection-adapted Cutie |
| Reliability-guided memory | Object-wise admission and stale sensory recovery | Focus-aViT |

The spatial canvas resets on each frame; the decoder retains separate temporal memory. Dense initialization uses the first annotated frame. Subsequent frames use earlier predictions and current RGB only. Stable frames use mask-guided allocation, periodic refresh can invoke RGB guidance, and severe tracking risk can invoke dense recovery. See the paper for exact thresholds and policy details.
