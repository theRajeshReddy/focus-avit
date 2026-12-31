# Manuscript reproduction

From the repository root, install the separate figure-building requirements:

```bash
python -m pip install -r paper/requirements-build.txt
cd paper
python build_evidence.py --evidence ../paper_evidence
python build_cross_device.py --evidence ../paper_evidence
python build_main_results.py --evidence ../paper_evidence
latexmk -pdf main.tex
```

For table-only regeneration, pass `--tables-only` to `build_evidence.py`; ReportLab and Pillow are required for figures. Alternatively use `tectonic --keep-logs main.tex`. The supplied bibliography,
eleven generated tables, and three figure PDFs are sufficient to compile without
training or benchmark data. The qualitative figure is provided; regeneration
requires the official DAVIS data and complete prediction masks. For the exact
selection rule, see `qualitative_selection.json`.

The [benchmark reproduction guide](../docs/REPRODUCE.md) documents model and data acquisition, reconstruction, and the full benchmark. For the exploratory L4 tests, with the same inputs and L4
environment, run from the root:

```bash
python -B -u benchmark/targeted_l4.py precision_pilot
python -B -u benchmark/score_precision.py precision_pilot
python -B -u benchmark/targeted_exact.py system_pilot
python -B -u benchmark/score_precision.py system_pilot
```

For the broader laptop baseline, adaptive and memory studies, see the [local development study](../local_study/README.md).

The paper uses the supplied full-benchmark results and separate pilot evidence, which
can be checked against `paper_evidence/PUBLIC_SHA256_MANIFEST.csv`. All data and
upstream model terms remain applicable.
