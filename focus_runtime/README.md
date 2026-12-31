# Inference implementation

The benchmark runners construct the shared inference harness with the frozen aViT backbone and projection-adapted Cutie checkpoint.

| Module | Responsibility |
| --- | --- |
| `decoder_study.py` | Shared image preparation and decoder utilities |
| `long_boundary.py` | Shared sequence and VOST input utilities |
| `guard_v2.py` | Object memory admission, bucket handling and sensory recovery |
| `latency_opt.py` | Timing and optimized memory operations |
| `encoder_cutie_opt.py` | Exact encoder and Cutie runtime optimizations |

These modules are imported by [the cross-device benchmark](../benchmark/publication_study.py) and [the local study](../local_study/publication_study.py). Prepare the inputs and run the entry points described in [docs/REPRODUCE.md](../docs/REPRODUCE.md).
