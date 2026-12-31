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

Additional runners cover detector-guided sampling, reduced projection training, secondary datasets, count-matched memory controls, residual optimizations and failure analysis. The detector runner requires ultralytics and its detector checkpoint; the external runners require the official LVOS V1 overlap and SegTrack V2 data. See their input conventions and CLI. The historical failure and residual-selection analyses require the original saved prediction files under their recorded relative output paths; these are outside the released code and data. Their derived, verified tables are included in `paper_evidence`. Run secondary commands in a separate working copy after obtaining the indicated inputs.

The archived numeric evidence used to build the manuscript tables is supplied in `paper_evidence`. The portable copies have undergone source/compile checks; complete local development runs were verified in the original research environment, and the full cross-device runs were separately verified using the portable benchmark path.

