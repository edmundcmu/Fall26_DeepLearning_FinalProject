# Tight-budget adapter results, seed 41

Twelve completed training and checkpoint-validation runs compare the 10% and 25% budgets. The full 343,040 adapter parameters define the denominator, giving budget ceilings of 34,304 and 85,760. Each run trains newly initialized adapters for 27,000 updates on the 2,250-frame training set. Checkpoints were selected using the normalized objective on the 466-frame checkpoint-validation split. No adapted model here was evaluated on the test set.

All runs use code commit `32dc7c2acff18400a4b9c9dc00e8311b1d86558f`, training seed 41, UMA checkpoint SHA-256 `c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68`, the same split and the same training-derived calibration. The masks were committed in the pinned commit. The 25% FA-JOINT run was interrupted shortly after starting in order to run random masks first, and then resumed from its saved state. Its log contains each of the 27,000 updates once.

| Budget | Method | Trainable parameters | Best step | H MAE (meV/Å) | Cu MAE (meV/Å) | Aligned energy MAE (eV/config) | Objective |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10% | Random_01 | 31,744 | 27,000 | 9.411 | 5.800 | 0.1122 | 0.03599 |
| 10% | Random_02 | 33,536 | 27,000 | 8.895 | 5.052 | 0.1335 | 0.03784 |
| 10% | Random_03 | 30,208 | 27,000 | 9.444 | 6.461 | 0.1296 | 0.04429 |
| 10% | FA-JOINT | 33,536 | 21,375 | 9.854 | 7.113 | 0.1273 | 0.04741 |
| 10% | FA-Independent | 31,744 | 22,500 | 9.385 | 6.294 | 0.1231 | 0.04212 |
| 10% | Force-Gradient | 31,744 | 27,000 | 9.217 | 5.223 | 0.1093 | 0.03216 |
| 25% | Random_01 | 81,408 | 27,000 | 8.249 | 5.535 | 0.1183 | 0.03653 |
| 25% | Random_02 | 81,408 | 22,500 | 8.048 | 4.589 | 0.1004 | 0.02638 |
| 25% | Random_03 | 82,944 | 27,000 | 8.375 | 4.861 | 0.1151 | 0.03090 |
| 25% | FA-JOINT | 82,176 | 22,500 | 8.594 | 5.475 | 0.1058 | 0.03177 |
| 25% | FA-Independent | 79,616 | 27,000 | 8.747 | 4.348 | 0.0824 | 0.02175 |
| 25% | Force-Gradient | 82,688 | 22,500 | 8.752 | 4.642 | 0.0738 | 0.02178 |

Frozen U0 on the same checkpoint-validation split has H-force MAE 37.187 meV/Å, Cu-force MAE 19.538 meV/Å and aligned-energy MAE 0.52661 eV/config. The three random masks at each budget come from uniform sampling of inclusion-maximal masks. RandomFill and seed 42 are not included in this result set.

Each method has lower H-force MAE at 25% than at 10% in this seed-41 comparison. All three random masks have lower H-force MAE than FA-JOINT at each budget. FA-Independent has the lowest normalized objective at 25%, while Force-Gradient has the lowest at 10%. The checkpoint-validation set both selected checkpoints and supplied these metrics. These are single-seed comparisons across three random masks, and the 10% and 25% masks differ. Full LoRA from the earlier six-group configuration used a different adapter initialization and is contextual, with H-force MAE 8.338 meV/Å on checkpoint validation.

`comparison_seed41.csv` contains full-precision metrics, `comparison_seed41.png` plots four validation metrics, and `training_validation_curves.png` plots training loss and checkpoint-validation objective. Training curves show means over 225 logged updates and use a logarithmic scale. The archive contains all per-run weights, optimizer/RNG restart states, predictions, metrics, logs, and provenance. SHA-256 of `seed41_10_25_complete.tar.gz` is `0230b05f2cc0992c557795831975f341eade48fa015a6b96b3646b3611f45c18`.
