# Random LoRA full-data results

Five distinct masks sampled uniformly without replacement from 11 inclusion-maximal candidates; the training seed was 41 for all five. The 50% budget is an upper bound and actual parameter counts differ.

| Metric | U0 | Full LoRA | Random mean ± sample SD |
|---|---:|---:|---:|
| Normalized objective | 0.88011 | 0.0240363 | 0.0269783 ± 0.00541521 |
| Aligned energy MAE (eV/config.) | 0.52661 | 0.09529 | 0.106746 ± 0.0210392 |
| Raw energy MAE (eV/config.) | 1.39939 | 1.52 | 1.51689 ± 0.0115816 |
| H force MAE (eV/Å) | 0.0371871 | 0.00833772 | 0.00840404 ± 0.000367479 |
| Cu force MAE (eV/Å) | 0.0195375 | 0.00405184 | 0.00421292 ± 0.000170842 |

Each method was evaluated on the same 466 checkpoint_val frames, also used to select its best checkpoint. This is not an independent final test estimate. Earlier work evaluated frozen U0 on the test family; no test labels were opened in these runs. Five masks with one shared training seed characterize mask variability only; sampling without replacement is not independent sampling. Energy alignment uses offsets fitted from frozen U0 on the training set.
