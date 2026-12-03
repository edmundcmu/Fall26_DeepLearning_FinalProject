# Random LoRA: five masks on 2,250 training frames

This branch contains logs, metrics, predictions, plots, configurations and scripts. The full reproducibility bundle with adapter weights, optimizer states, training and validation data, and comparison inputs is available as the `random-lora-2250-five-masks` GitHub Release asset. Paths and the regeneration command below refer to that extracted bundle.

All five runs completed 12 epochs (27,000 updates) and used the same 466 checkpoint-validation frames, pretrained frozen U0, 2,250-frame training calibration and training order as the Full LoRA comparison. The full training-data sequence was checked against the Full LoRA log for every run. No test labels were opened for these runs. The U0 test family had been examined in earlier work, so it is not a pristine untouched project-wide test.

Five distinct masks were sampled without replacement using Python `random.Random(20261202).sample` from the eleven inclusion-maximal candidates under a 171,520-parameter budget. See `code/mask_manifest.json` and `code/candidate_population.json` for the complete selection. All runs share training seed 41; the five results measure variation across selected masks, not independent training-seed variation. One mask has 163,840 parameters because the budget is an upper bound and groups have discrete sizes.

`runs/random_2250/` contains each training log, configuration, calibration, best and final adapters, optimizer checkpoint, predictions and evaluation. `analysis/` contains plots, metrics and per-configuration data. `comparison/` contains the Full LoRA and U0 predictions and the validation frames required for analysis; `data/train/` contains the 2,250 training frames; `code/` contains the suite and project code. The pretrained U0 checkpoint and Python environment are not bundled.

The validation set selected the best checkpoint as well as producing these comparison metrics, so these are not independent final test estimates. Energy alignment uses offsets fitted using frozen U0 predictions on the training data; raw-energy MAE is also reported. Two runs selected their final checkpoint, so 12 epochs do not prove convergence for every mask.

To regenerate the analysis from this directory with Python, NumPy, matplotlib and ASE installed:

```sh
python3 code/analyze_random_suite.py --suite runs/random_2250 --full comparison/FullLoRA --val comparison/validation/structures.extxyz --out analysis
```
