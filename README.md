# Fall26_DeepLearning_FinalProject
This is the final project of Fall 2026 11-785 Introduction to Deep Learning.

## Environment setup

Run the following commands from the project root to create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate uma
```

## Repository layout

```
src/                      FA-JOINT pipeline (run from the repo root: python -m src.<module>)
  data.py  objective.py  probes.py  selection.py  train.py  evaluate.py
  LoRA/                   LoRA adapters: config, sites, layers, model, uma, interface
  utils/                  seeding, device and numeric settings
configs/                  locked experiment settings (adapter_selection.yaml, baseline.yaml)
tests/                    pytest suite (python -m pytest)
experiments/              baseline runs: uma_cuh_baseline (U0), starter_baseline
  uma_cuh_baseline/       the one copy of the Cu/H data (data/prepared_full, data/prepared,
                          data/raw), the U0 results and the metric every evaluation uses
docs/                     AWS setup guide, future work
aws/                      deployment scripts for the shared EC2 instance
```

List the sites each adapter group captures in a UMA checkpoint:

```bash
python -m src.LoRA --checkpoint <uma-m-1p1.pt>
```

Train one adapter mask from fresh adapters with the locked `final_training` settings (Full LoRA is
`--groups all`; Random LoRA and FA-JOINT pass their groups). An interrupted run continues with `--resume`:

```bash
python -m src.train --checkpoint <uma-m-1p1.pt> --groups all --out runs/final/Full_LoRA_s41
python -m src.train --checkpoint <uma-m-1p1.pt> --groups R_early S_late A_late --out runs/final/FA-JOINT_s41
```

Evaluate U0 or trained adapters with the U0 baseline's metric (test needs `--unlock-test --selection-record`):

```bash
python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label U0 --dataset checkpoint_val --output runs/eval/U0
python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label FA-JOINT_s41 \
    --adapters <run>/best_adapters.pt --dataset checkpoint_val --output runs/eval/FA-JOINT_s41
```
