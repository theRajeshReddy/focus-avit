# Local development study reproduction

This directory contains the original experiment runners for the broader local development matrix, with project root discovery made portable. The cross-device replication has its separate entry point at `benchmark/publication_study.py` and uses three selected arms.

Set `FOCUS_INPUT_ROOT` to the repository's `inputs` directory after preparing the exact checkpoint and official datasets as described in the [benchmark reproduction guide](../docs/REPRODUCE.md). In a separate working copy, run the seven-arm baseline, memory factorial, upstream adaptive policies and independent metric verification using the following commands.

```bash
python -B -u local_study/publication_study.py baseline
python -B -u local_study/verify_publication_study.py baseline
python -B -u local_study/publication_study.py memory
python -B -u local_study/verify_publication_study.py memory
python -B -u local_study/publication_study.py adaptive
python -B -u local_study/verify_publication_study.py adaptive
```

## Supplementary experiments

The following inputs are distributed by their original providers. Obtain them under the applicable dataset and model terms, and run each study in a separate working copy.

| Study | Additional inputs and entry point |
| --- | --- |
| Detector-guided sampling | Install Ultralytics and place YOLO11n weights at `local_study/yolo11n.pt` (SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`). Run `python -B -u local_study/detector_study.py`. |
| Projection diagnostics | Place the official DAVIS archive, including train annotations, at `inputs/davis.zip`. Run `python -B -u local_study/projection_study.py train`, followed by the `eval` phase. For the alternate-backbone diagnostic, place the 720 levelsets checkpoint at `local_study/avit_levelsets.pt` and run the `alternate` phase. |
| Memory membership | Run `python -B -u local_study/memory_controls.py full` after completing the memory study. |
| LVOS V1 (50-video overlap) | See below. |
| SegTrack V2 | Obtain the SegTrack V2 dataset from the [official project](https://web.engr.oregonstate.edu/~lif/SegTrack2/). Place the dataset archive at `segtrack_cache/SegTrackv2.zip` (SHA-256 `947bea619d956b382ff1118cd01b09c8b8e76127908bdf94409ff26b285ecf26`). Run `python -B -u local_study/segtrack_study.py`. |

The detector, projection evaluation and memory control outputs can be verified with `local_study/verify_publication_study.py`, using phases `detector`, `projection_eval` and `memory_controls/full` respectively. Complete the corresponding inference runs first.

### LVOS V1

From the [official LVOS download page](https://lingyihongfd.github.io/lvos.github.io/dataset.html), obtain the V1 evaluation archive and its validation metadata. Use these locations:

- `lvos_v2_cache/valid_v1.zip` (SHA-256 `2c0e476a4ee8698b0ce4e66747ee3789ffaaf37ba11f6918ec181e57ce4ee747`).
- `local_study/lvos_valid_meta.json` (SHA-256 of the metadata used in the paper `ddea54b75ae0c7cf5e310a8208e78bf97e052f06d8fd112b9b648de5815e5a86`).
- `local_study/lvos_evaluator/lvos-evaluation-25cb02d1455b5d0c964a9836ff5242fb51df55ee/` from the [pinned upstream evaluator](https://github.com/LingyiHongfd/lvos-evaluation/tree/25cb02d1455b5d0c964a9836ff5242fb51df55ee). Install its scoring dependencies, including scikit-image.

```bash
python -B -u local_study/lvos_study.py inspect
python -B -u local_study/lvos_study.py infer
python -B -u local_study/lvos_study.py score
```

The inspection should report 50 videos and 65 objects. Inference saves predictions and scoring uses the pinned native metric implementation.

### Archived analyses

The failure and residual-selection analyses require saved masks and traces from earlier experiments, including historical encoder-optimization outputs. Those complete prediction archives are outside this release. The derived output tables are included in [paper_evidence](../paper_evidence/). See the paper for interpretation and the scripts for the exact analysis definitions.

The archived numeric evidence used to build the manuscript tables is supplied in `paper_evidence`. The portable copies have undergone source/compile checks; complete local development runs were verified in the original research environment, and the full cross-device runs were separately verified using the portable benchmark path.

