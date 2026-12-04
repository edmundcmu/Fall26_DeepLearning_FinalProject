# Frozen UMA U0 baseline — full test cell family

Completed on 2026-12-01 using frozen UMA-M-1.1, `oc20` and `traineval`, FP32 on an NVIDIA L4. No training or adapter update was performed. The model checkpoint SHA-256 was verified as `c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68`.

The evaluation contains all 1,035 unique configurations in the existing oblique test cell family (601 H2Cu54 and 434 Cu54), including all 200 previously selected test frames. Three previously identified duplicates were excluded across the source dataset. The source-index list and data checksum are in `test_manifest.json`; the exact evaluated extxyz is `test_full.extxyz`.

| Metric | MAE | RMSE |
|---|---:|---:|
| Raw energy (eV/configuration) | 1.271963 | 1.430656 |
| Aligned energy (eV/configuration) | 0.648646 | 0.658467 |
| H force components (eV/Å) | 0.040542 | 0.102740 |
| Cu force components (eV/Å) | 0.016644 | 0.031930 |
| All force components (eV/Å) | 0.017147 | 0.034933 |

Aligned energies use the previously saved U0 composition offsets fitted on the original 500 training configurations; no offsets were fitted on test data. `metrics.json` includes the offsets, counts, hashes and timing. `test_predictions.npz` contains energies, concatenated forces, offsets and source indices. Raw energy, aligned energy and per-species force MAEs were recomputed independently from these predictions and source labels.

This run intentionally evaluated the previously sealed test family at the user's request. These labels and aggregate results are now observed and the set should not be treated as a completely untouched final test. The data lack trajectory identifiers and pretraining overlap has not been established. Metrics do not establish diffusion or MD accuracy.

`analysis/` and `Matching_Analysis/` are regenerated from `test_full.extxyz`, `test_predictions.npz`
and `metrics.json` by `src/analysis/u0_test.py` (their original scripts are in commit a6c1fc9).
`Matching_Analysis/ANALYSIS_FINDINGS.md` was written by hand. From the repository root:

```sh
python -m src.analysis reproduce --only u0_test u0_test_matching --out /tmp/analysis_check
```
