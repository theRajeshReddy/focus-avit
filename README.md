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
<p align="center"><a href="LICENSE"><img alt="MIT code license" src="https://img.shields.io/badge/Code%20license-MIT-1e40af?style=flat-square"></a></p>

Focus-aViT is an online controller that directs a frozen Active Vision Transformer to spend fine-resolution tokens around predicted objects, increases coverage when tracking deteriorates, and selectively updates persistent object memory in projection-adapted Cutie.

<p align="center"><img src="docs/figures/quality_tokens.png" width="100%" alt="Paired quality changes, token ratios and step speedups across tested GPUs"></p>

The paper reports approximately 74–75% fewer noninitial tokens and device-dependent latency across 100 DAVIS/VOST development videos. Paired quality intervals include zero. The L4 results show a practical dense latency advantage.

## Method

<p align="center"><img src="docs/figures/architecture.png" width="100%" alt="Online Focus-aViT architecture with spatial allocation, frozen encoder and reliability-guided object memory"></p>

1. **Spatial allocation** — mask-guided priorities, conditional RGB refresh and dense recovery choose a mixed-resolution quadtree layout.
2. **Frozen aViT + Cutie** — a single encoder layout is computed per frame, with learned feature projections for the segmentation readout.
3. **Reliability-guided memory** — individual objects are admitted at eligible write steps and stale sensory state is selectively recovered.

Read the [method guide](docs/METHOD.md) and [manuscript](paper/main.pdf).

## Interactive demonstration

<p align="center"><img src="docs/figures/synthetic_demo.png" width="80%" alt="Synthetic video frame with actual mask-guided mixed-resolution layout"></p>

Explore dense and mask-guided layouts on the [project page](https://therajeshreddy.github.io/focus-avit-site/#demo) or run the [CPU demonstration](docs/DEMO.md). Synthetic inputs illustrate spatial allocation and do not measure segmentation accuracy.

## Results

Full DAVIS (30 videos) and VOST (70 videos) comparisons on an RTX 3050 Laptop GPU, NVIDIA T4 and NVIDIA L4, using identical checkpoint tensors and policies.

| GPU | Dataset | Dense quality | Focus-aViT quality | Dense step ms | Focus-aViT step ms | Dense / Focus-aViT |
|---|---|---:|---:|---:|---:|---:|
| RTX 3050 Laptop | DAVIS J&F | 82.32 | 83.87 | 119.72 | 113.34 | 1.06× |
| RTX 3050 Laptop | VOST J | 34.39 | 36.24 | 123.92 | 118.30 | 1.05× |
| T4 | DAVIS J&F | 82.41 | 83.87 | 245.09 | 88.93 | 2.76× |
| T4 | VOST J | 34.53 | 36.23 | 281.18 | 81.06 | 3.47× |
| L4 | DAVIS J&F | 82.47 | 83.89 | 49.47 | 50.08 | 0.99× |
| L4 | VOST J | 34.50 | 36.14 | 46.28 | 48.45 | 0.96× |

The default dense comparison is the practical baseline. A matched FP32/TF32 software precision comparison is also reported in the paper. Quality point estimates improve on all six device/dataset comparisons, with paired confidence intervals spanning zero. The L4 VOST step latency is higher than the default dense baseline, with a paired interval supporting that difference. Realized noninitial tokens decrease by roughly 74–75% across these benchmark environments.

- [Manuscript PDF](paper/main.pdf)
- [Project website](https://therajeshreddy.github.io/focus-avit-site/)
- [Manuscript source](paper/main.tex)
- [Full cross-device summary](paper_evidence/cross_device/combined_summary.csv)
- [Reproduction instructions](paper/REPRODUCE.md)

## L4 numerical and runtime diagnostics

The separate eight-video L4 precision and runtime study did not qualify any new candidate under
the 3% improvement gate. The exact-runtime trial preserved predictions on all eight clips.
The full results above remain the primary comparison.
[Pilot evidence and reproduction](paper_evidence/l4_targeted/README.md).


<p align="center"><img src="docs/figures/qualitative.png" width="100%" alt="Selected positive and negative DAVIS tracking outcomes"></p>

The qualitative examples show the largest positive and negative per-video differences. The [results guide](docs/RESULTS.md) links the complete benchmark and ablation evidence.

## Quick start

For the CPU-only demo, install PyTorch and NumPy in a virtual environment:

```bash
python -m pip install torch numpy pillow
python examples/check_evidence.py
python examples/token_layout.py --output outputs/demo
```

For full CUDA inference, checkpoint reconstruction, data acquisition, exact source revisions and verification commands, follow [the benchmark reproduction guide](docs/REPRODUCE.md). The [paper build guide](paper/REPRODUCE.md) describes CPU-only table and figure regeneration.

## Repository overview

| Path | Contents |
| --- | --- |
| `inputs/focus_avit/`, `focus_runtime/`, `harness.py` | Spatial planning, mixed-resolution encoding and memory control |
| `benchmark/`, `vost70/` | Benchmark runners and evaluation |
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
