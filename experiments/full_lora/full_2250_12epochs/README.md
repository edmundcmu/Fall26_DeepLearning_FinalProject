# Full LoRA: 2,250 training frames, 12 epochs

This bundle records the Full LoRA run using UMA-M-1.1 (OC20), the project's six candidate adapter groups, rank 2, batch size 1, seed 41, and 27,000 optimizer updates. It uses the Vincent split: 2,250 training frames and 466 `checkpoint_val` frames. U0 energy offsets and scales were fitted on the 2,250 training frames. The run used a g7e.2xlarge GPU instance.

At 12 epochs, validation loss from epochs 9.5–12 ranged from 0.0240 to 0.0272 without a sustained downward trend. In accordance with the requested plateau decision, training stopped at 12 rather than extending to 20 epochs. The selected checkpoint is epoch 11, step 24,750 (validation objective 0.0240363). Plateau detection is a judgment from a short noisy curve, not proof that further training cannot improve it.

- `analysis/ANALYSIS.md` summarizes the comparison and its limits; the PNG figures and per-frame CSV are next to it.
- `runs/full_2250_seed41/` includes best and final adapters, the resumable optimizer checkpoint, training logs, U0 calibration, evaluation metrics and predictions, and a four-epoch snapshot.
- `full_lora_2250_12epochs_run.tar.gz` is the original archive copied from the instance; its SHA-256 is `f24c0ff45e5c7c93f4ff939505784353479bae1ae13988582fdd9f734c9aa06f`.
- `code/` contains run scripts, model/data source, configs, and the train and validation data used. The pretrained UMA checkpoint is not included; its SHA-256 is recorded in `provenance.json` and `calibration.json`.

The validation split was used both to select the checkpoint and to report these metrics, so it does not provide an independent final performance estimate. No test data was opened in this run; the project had evaluated frozen U0 on that test family previously. Only one training seed was used.

The analysis code is now `src/analysis/runs.py` (`full_lora_report`; the original
`analyze_full_lora.py` is in commit a6c1fc9). To regenerate `analysis/` from the files in this
repository and compare it with the committed files, from the repository root:

```sh
python -m src.analysis reproduce --only full_lora --out /tmp/analysis_check
```

## Complete bundle and model weights

The branch contains analysis, plots, scripts, validation predictions, and logs. The complete archive, including adapter weights and optimizer state, is available in the local project folder and as a [GitHub release asset](https://github.com/edmundcmu/Fall26_DeepLearning_FinalProject/releases/tag/full-lora-2250-12epochs). Bundle SHA-256: `1bc5c58d8a109faf8330562115606fa23d4cec4caa5c5ea80ff4c402e4d1ce03`.
