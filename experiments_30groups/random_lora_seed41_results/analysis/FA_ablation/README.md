# 30-group FA post-training ablation

Both trained adapters were loaded from the verified best checkpoint (step 27000). Full-model predictions were reproduced against saved 466-frame checkpoint_val arrays before any ablation. For each model, exactly one active group was disabled during inference, with all other weights, calibration, frames and settings unchanged. No model was retrained, no test data was used.

`delta_objective = J_without_group - J_full`: positive values mean removing the group worsened validation objective; negative values mean it improved that objective for this trained checkpoint. These are conditional post-training effects, not proof of what would happen after retraining without a group. The same validation frames were used to select the original best checkpoints; rankings are exploratory and single-seed.

There are 19 FA-JOINT and 21 FA-Independent ablations. Individual JSON files contain full metrics. Full status and console logs are retained. Training-derived calibration and checkpoint provenance are recorded in each baseline.
