# Full LoRA: 2,250-frame training and checkpoint validation

Training: 27,000 updates, batch size 1, seed 41; 12 epochs. Calibration was fitted only on the 2,250 training frames.
Validation: 466 checkpoint_val frames; best checkpoint step 24,750 (epoch 11).

| Metric | Frozen U0 | Best Full LoRA |
| --- | ---: | ---: |
| Normalized objective | 0.88011 | 0.0240363 |
| Aligned energy MAE (eV/configuration) | 0.52661 | 0.09529 |
| Raw energy MAE (eV/configuration) | 1.39939 | 1.52 |
| H force component MAE (eV/Å) | 0.0371871 | 0.00833772 |
| Cu force component MAE (eV/Å) | 0.0195375 | 0.00405184 |

Energy alignment uses fixed composition-dependent offsets estimated from frozen U0 on the training split; raw and aligned energy errors answer different questions.
The same checkpoint_val frames selected the best checkpoint and produced these metrics, so they are not an independent final performance estimate. The test split was not read during this training or analysis; frozen U0 was evaluated on that test family in an earlier experiment, so it is not a completely unseen test set for the project.
The figure 01 shows the 225-update moving average of single-frame training losses and half-epoch validation measurements. Figures 02–04 compare energy and force predictions; per_configuration.csv records per-frame residuals. The results cover one training seed.
