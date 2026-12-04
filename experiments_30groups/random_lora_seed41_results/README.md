# 30-group Random LoRA: five-run interim results

**Complete:** six runs and their checkpoint validation passed the suite integrity check.

Training used commit `56dcb9e6a0d8fac78fa002dc2afe2e900223383b`, not necessarily the commit on which this results branch is based. All six start from frozen UMA U0 checkpoint SHA-256 `c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68`, fresh adapters, training seed 41, 2,250 training frames, batch size 1, and 27,000 updates. The 466-frame checkpoint_val set selected the best checkpoint; it is not an independent test set. No test data was used for this experiment.

`Random_01`–`Random_03` were sampled uniformly without replacement from feasible inclusion-maximal masks; `RandomFill_01`–`RandomFill_03` use random-order fill. Mask sampling seed: 20261203. These are different sampling distributions; a family comparison has only three masks per family and uses a single training seed. The 30-group setup is not directly matched to prior 6-group results.

The plots and comparison CSV are in `analysis/`, and per-run logs, validation predictions, metrics and provenance are in `runs/`. Energy in the comparison figure uses training-derived offsets; raw energy is also in the CSV. Predictions and metrics were checked against the same 466 validation frame IDs and training-derived calibration. The run mask and configuration are in the pinned training commit and run provenance. Model weights and optimizer checkpoints are provided in the complete six-run archive.

The full EC2 run archive SHA-256 is `9ad51011aa048f99ae13f79f6dca31f0f38589673ea51bcbd2b67374015874d5`; it was verified after download.

Full six-run archive, including weights and optimizer state: [GitHub Release](https://github.com/edmundcmu/Fall26_DeepLearning_FinalProject/releases/tag/random-lora-30groups-seed41-complete). Archive SHA-256: `3454ac4947ef44d0da3327d686b8fdcce8bc8ce40c4c2ee2e8861d2c3d3bb1d0`.
