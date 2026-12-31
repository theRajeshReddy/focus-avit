# CPU token-layout demonstration

Run from the repository root:

```bash
python -m pip install torch numpy pillow
python examples/token_layout.py --output outputs/demo
```

The script generates deterministic synthetic moving objects and applies the released mask-guided priority rule and quadtree compiler. It compares the resulting layout against dense 16-pixel tiles. Outputs are a JSON sequence of exact boxes and a PNG overlay. No model weights or datasets are required. This demonstration isolates the spatial allocation branch; it uses synthetic masks as priors and does not run the encoder, decoder, memory policy, or measure accuracy.

![A synthetic frame with the mask-guided token layout](figures/synthetic_demo.png)

The [project website](https://therajeshreddy.github.io/focus-avit-site/#demo) provides an interactive version of the same sequence.
