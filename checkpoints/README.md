# Checkpoints

The included `proj_patch.pt` contains the four learned replacement projection tensors
(393,728 scalars), not additive deltas. The patch SHA-256 is
`08CDFD54D1C9039C141FF0CF4BF68A9D6763A08A517176259FC38C5D91FAA534`.
Projection training used DAVIS 2017 train, 3,000 iterations, AMP disabled, learning rate
3e-4 and batch size 2. See the manuscript for the training protocol and limitations.

Follow [the reproduction guide](../docs/REPRODUCE.md) to obtain the public Cutie small-mega checkpoint and reconstruct
the archived checkpoint using PyTorch 2.6.0. The intermediate filename
`avit720_proj_only.pth` preserves the serialization filename; move it to
`inputs/proj.pth` for inference. SHA-256 of the reconstructed file:
`ac99dbdb83c8a1aa58930e7e2c6902db9fd041a4dedc9fb6ddfc90bef7bfaaa8`.
The harness validates its bytes before inference. The helper verifies the replacement
tensors and does not modify original input checkpoints.

Upstream models are obtained from [aViT](https://huggingface.co/Small-ML/aViT)
and [Cutie](https://github.com/hkchengrex/Cutie/releases/tag/v1.0). Follow their
original terms, including the DINOv3 license for the upstream backbone.
