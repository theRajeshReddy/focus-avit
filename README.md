<h1 align="center">Focus-aViT</h1>
<p align="center"><strong>Task-Aware Spatial Token Allocation and Reliability-Guided Memory for Video Object Segmentation</strong></p>
<p align="center">Rajesh Reddy Chintha · Harsha Karipineni</p>
<p align="center">
  <a href="paper/main.pdf">Paper</a> ·
  <a href="https://therajeshreddy.github.io/focus-avit-site/">Project page</a> ·
  <a href="docs/DEMO.md">CPU demo</a> ·
  <a href="docs/RESULTS.md">Results</a> ·
  <a href="docs/REPRODUCE.md">Reproduce</a> ·
  <a href="#citation">Citation</a>
</p>

Focus-aViT uses previous segmentation predictions to allocate spatial tokens in a frozen Active Vision Transformer. When tracking becomes unreliable, it increases spatial coverage. A separate reliability rule controls object-memory writes in projection-adapted Cutie. The controller adds no trainable weights.

<p align="center"><img src="docs/figures/quality_tokens.png" width="100%" alt="Paired quality changes, token ratios and step speedups across tested GPUs"></p>

Across 100 DAVIS and VOST development videos, the controller uses approximately 74–75% fewer noninitial spatial tokens. On T4 it is 2.76–3.47× faster than the practical dense baseline; on L4 step latency is 1.2–4.7% higher. Paired quality intervals span zero.

## Method

<p align="center"><img src="docs/figures/architecture.png" width="100%" alt="Online Focus-aViT architecture with spatial allocation, frozen encoder and reliability-guided object memory"></p>

1. **Spatial allocation** — mask-guided priorities, conditional RGB refresh and dense recovery choose a mixed-resolution quadtree layout.
2. **Frozen aViT + Cutie** — a single encoder layout is computed per frame, with learned feature projections for the segmentation readout.
3. **Reliability-guided memory** — individual objects are admitted at eligible write steps and stale sensory state is selectively recovered.

Read the [method guide](docs/METHOD.md) and [manuscript](paper/main.pdf).

## Results

The 30 DAVIS and 70 VOST validation videos informed development. All primary comparisons share the frozen aViT backbone and adapted Cutie readout. Quality is DAVIS J&F or VOST J; step times are in milliseconds.

| GPU | Dataset | Dense quality | Focus-aViT quality | Dense step ms | Focus-aViT step ms | Dense / Focus-aViT |
|---|---|---:|---:|---:|---:|---:|
| RTX 3050 Laptop | DAVIS J&F | 82.32 | 83.87 | 119.72 | 113.34 | 1.06× |
| RTX 3050 Laptop | VOST J | 34.39 | 36.24 | 123.92 | 118.30 | 1.05× |
| T4 | DAVIS J&F | 82.41 | 83.87 | 245.09 | 88.93 | 2.76× |
| T4 | VOST J | 34.53 | 36.23 | 281.18 | 81.06 | 3.47× |
| L4 | DAVIS J&F | 82.47 | 83.89 | 49.47 | 50.08 | 0.99× |
| L4 | VOST J | 34.50 | 36.14 | 46.28 | 48.45 | 0.96× |

Quality point estimates are higher in all six comparisons, with paired confidence intervals spanning zero. The paper also reports a matched-precision dense comparison. On the 50-video LVOS V1 overlap, Focus-aViT scores 50.44 versus 46.09 J&F; on SegTrack V2 it scores 87.72 versus 91.21 J.

See [all benchmark and ablation results](docs/RESULTS.md) and the [L4 precision and runtime study](paper_evidence/l4_targeted/README.md).

<p align="center"><img src="docs/figures/qualitative.png" width="100%" alt="Selected positive and negative DAVIS tracking outcomes"></p>

The two DAVIS examples have the largest positive and negative per-video J&F differences.

## Quick start

The [interactive demo](https://therajeshreddy.github.io/focus-avit-site/#demo) illustrates the spatial allocation rule on a synthetic sequence. To run it locally, use a Python virtual environment:

```bash
python -m pip install torch numpy pillow
python examples/check_evidence.py
python examples/token_layout.py --output outputs/demo
```

The CPU demo requires no trained model or dataset. For full CUDA inference, follow [benchmark reproduction](docs/REPRODUCE.md). To regenerate the tables or compile the manuscript, follow [paper reproduction](paper/REPRODUCE.md).

## Repository overview

| Path | Contents |
| --- | --- |
| `inputs/focus_avit/`, `focus_runtime/`, `harness.py` | Spatial planning, mixed-resolution encoding and memory control |
| `benchmark/`, `vost70/`, `verify.py` | Cross-device benchmark runners and evaluation |
| `local_study/` | Baseline, ablation and supplementary benchmark scripts |
| `checkpoints/` | Projection patch and checkpoint reconstruction |
| `paper_evidence/` | Verified numerical evidence and SHA-256 manifest |
| `paper/` | Manuscript, figures, tables and build scripts |
| `examples/`, `docs/` | CPU demo and research documentation |

## Citation

```bibtex
@misc{chintha2026focusavit,
  title = {Focus-aViT: Task-Aware Spatial Token Allocation and Reliability-Guided Memory for Video Object Segmentation},
  author = {Chintha, Rajesh Reddy and Karipineni, Harsha},
  year = {2026},
  url = {https://github.com/theRajeshReddy/focus-avit}
}
```

Related work: [Focus Only on What's Important](https://arxiv.org/abs/2611.34863), [Active Vision Transformers](https://arxiv.org/abs/2611.39952), and [Cutie](https://github.com/hkchengrex/Cutie).

Original project code is released under the [MIT license](LICENSE). Third-party components retain their respective licenses.
