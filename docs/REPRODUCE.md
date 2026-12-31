# Reproduce the full benchmarks

The benchmark covers the 30 DAVIS 2017 validation videos and 70 VOST validation videos. Each video is evaluated using dense default-fast, dense FP32/TF32-fast, and Focus-aViT with dense initialization, partial memory writes and stale sensory recovery. Arm order rotates by video.

### Dependencies and inputs

Use a CUDA-enabled PyTorch and torchvision environment, then install `requirements.txt`. The reported laptop environment used Python with PyTorch 2.6.0+cu124; the T4/L4 environments used PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130. Install the matching CUDA builds before installing the remaining requirements. The exact model source revisions used are:

- [Active Vision Transformers](https://github.com/nmjfry/active-vision-transformers/tree/5803511a0492298247ac6ab0118187cf2559fc01) (copy the `avit` Python package to `inputs/avit`).
- [Cutie](https://github.com/hkchengrex/Cutie/tree/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a) (place the complete checkout at `inputs/Cutie-ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a`).
- [aViT model weights](https://huggingface.co/Small-ML/aViT). Place the 720-multifovea DINOv3 ViT-B checkpoint at `inputs/avit.pt`, SHA-256 `ac453a607cc67c13106671cf899da0e6f6a5e441cd3c192f3e26f5f61f1c4a60`.
- [Cutie small-mega weights](https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-small-mega.pth). Use the supplied projection replacement tensors and `checkpoints/rebuild.py` as shown below.
- [ResNet-18 weights](https://download.pytorch.org/models/resnet18-5c106cde.pth). Place at `inputs/cache/hub/checkpoints/resnet18-5c106cde.pth`.
- [DAVIS 2017](https://davischallenge.org/davis2017/code.html). Extract validation JPEG and PNG files under `inputs/DAVIS/JPEGImages/480p` and `inputs/DAVIS/Annotations/480p`. The split is specified in `inputs/val30.json`.
- [VOST](https://www.vostdataset.org/). Extract official validation JPEG and PNG files under `vost70/dataset/JPEGImages` and `vost70/dataset/Annotations`. The supplied manifest contains source sizes, frame counts and SHA-256 hashes.

Use the respective official licenses for upstream models, data and software. The evaluation code in `vost70/official_source/evaluation` retains its upstream license.

The original projection patch is supplied under `checkpoints/proj_patch.pt`. Reconstruct the archived checkpoint with PyTorch 2.6.0 and the following command, then place the result at `inputs/proj.pth`.

```bash
curl -L --fail -o checkpoints/cutie-small-mega.pth https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-small-mega.pth
python -c "from checkpoints.rebuild import ensure_rebuilt_ckpt; ensure_rebuilt_ckpt('inputs/avit720_proj_only.pth','checkpoints/cutie-small-mega.pth','checkpoints/proj_patch.pt')"
mv inputs/avit720_proj_only.pth inputs/proj.pth
```

Expected SHA-256 for the reconstructed file is `ac99dbdb83c8a1aa58930e7e2c6902db9fd041a4dedc9fb6ddfc90bef7bfaaa8`. The harness validates the checkpoint before inference.

### Run and verify

```bash
export FOCUS_INPUT_ROOT="$PWD/inputs"
python -B -u benchmark/publication_study.py baseline
python -B -u benchmark/verify_publication_study.py baseline
```

Use a separate working copy for each GPU. The runner writes masks, timing, policy traces and immutable per-video JSON records to `benchmark/baseline/`. The verifier checks mask hashes, frame counts, per-object memory decisions, DAVIS CPU metric parity and native-resolution VOST metric parity, then generates per-video, per-object, aggregate and paired-bootstrap CSV files. Timing is synchronized step latency, with host-inclusive latency reported separately.

The verifier recomputes scores from the saved masks on each invocation. A changed runner source or configuration intentionally requires a fresh working copy rather than mixing protocols. The cross-device runner and verifier both accept `baseline` (full set) or `baseline_pilot` (fixed subset). For the seven-arm laptop baseline, memory factorial and adaptive sampling, use the separate [local development study](../local_study/README.md). For manuscript regeneration, see [paper/REPRODUCE.md](../paper/REPRODUCE.md).
