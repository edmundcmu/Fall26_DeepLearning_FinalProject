# 30-group Random LoRA: five-run interim results

**Interim snapshot:** five runs completed. RandomFill_03 is still training and is excluded from these figures and comparisons. This branch will be updated after the sixth run and final verification.

Training used commit `56dcb9e6a0d8fac78fa002dc2afe2e900223383b`, not necessarily the commit on which this results branch is based. All five start from frozen UMA U0 checkpoint SHA-256 `c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68`, fresh adapters, training seed 41, 2,250 training frames, batch size 1, and 27,000 updates. The 466-frame checkpoint_val set selected the best checkpoint; it is not an independent test set. No test data was used for this experiment.

`Random_01`–`Random_03` were sampled uniformly without replacement from feasible inclusion-maximal masks; `RandomFill_01`–`RandomFill_02` use random-order fill. Mask sampling seed: 20261203. These are different sampling distributions; a family comparison has only three versus two masks so far and uses a single training seed. The 30-group setup is not directly matched to prior 6-group results.

The plots and comparison CSV are in `analysis/`, and per-run logs, validation predictions, metrics and provenance are in `runs/`. Energy in the comparison figure uses training-derived offsets; raw energy is also in the CSV. Predictions and metrics were checked against the same 466 validation frame IDs and training-derived calibration. The run mask and configuration are in the pinned training commit and run provenance. Model weights and optimizer checkpoints will be supplied with the complete six-run archive.

Snapshot archive SHA-256: `b463dc8bcdf253302be9c8dfd02bb2d3c5cea09cbb9cbc0fb3482bc23cdc5ab2`. The snapshot archive was downloaded and its digest verified against EC2.
