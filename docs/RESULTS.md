# Results and evidence

![Main comparisons](figures/quality_tokens.png)

The [paper](../paper/main.pdf) presents the main results and paired intervals. Higher quality and fewer tokens do not guarantee lower step latency on every device. DAVIS uses J&F; VOST uses J. Development-set results and external subsets have distinct scopes.

| Study | Evidence |
|---|---|
| Full RTX/T4/L4 comparisons | [Cross-device summaries](../paper_evidence/cross_device/combined_summary.csv) |
| Local baseline comparison | [Baseline](../paper_evidence/baseline/) |
| Adaptive sampling | [Adaptive](../paper_evidence/adaptive/) |
| Recovery detector | [Detector](../paper_evidence/detector/) |
| Memory ablations | [Memory](../paper_evidence/memory/) |
| Retrospective memory controls | [Memory controls](../paper_evidence/memory_controls/) |
| External evaluations | [LVOS V1](../paper_evidence/lvos_v1/), [SegTrack V2](../paper_evidence/segtrack/) |
| L4 exploratory diagnostics | [L4 pilot](../paper_evidence/l4_targeted/) |
| Evidence integrity | [SHA-256 manifest](../paper_evidence/PUBLIC_SHA256_MANIFEST.csv), [verification status](../paper_evidence/verification_status.json) |

The public [interactive explorer](https://therajeshreddy.github.io/focus-avit-site/#explorer) reads archived aggregate rows. For protocols and exact uncertainty estimates, consult the manuscript and paired CSVs.
