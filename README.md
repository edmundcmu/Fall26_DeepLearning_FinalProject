# Fall26_DeepLearning_FinalProject
This is the final project of Fall 2026 11-785 Introduction to Deep Learning.

## Results

What we ran, what we found and why the plan changed, from the midterm hypothesis to the latest
runs: **[docs/EXPERIMENT_HISTORY.md](docs/EXPERIMENT_HISTORY.md)**.

## Environment setup

Run the following commands from the project root to create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate uma
```

## Repository layout

```
src/                      the pipeline, the only project code (run from the repo root: python -m src.<module>)
  data.py  objective.py  probes.py  selection.py  train.py  evaluate.py
  additivity.py           IDL §4.3 check: combined, scaled probe adapters vs summed responses
  LoRA/                   LoRA adapters: config, sites, layers, model, uma, interface
  utils/                  seeding, device and numeric settings
  analysis/               figures and summaries of finished runs (python -m src.analysis)
configs/                  protocol configs: the default experiment adapter_selection_30g_L1000.yaml
                          (30 groups, a <= 10), the six-group adapter_selection.yaml (v1) and
                          adapter_selection_v2_L1000.yaml; U0 train calibration, selector split of
                          the val frames, runs-file template (final_runs.txt)
scripts/run_suite.sh      standard runner: trains and evaluates every run of a runs file
tests/                    pytest suite (python -m pytest)
experiments/              results, analyses and run records only (no training code)
  uma_cuh_baseline/       U0 baseline, the one copy of the Cu/H data (data/prepared_full,
                          data/prepared, data/raw) and the metric every evaluation uses
  u0_full_test/           U0 on all 1,035 test-family frames
  full_lora/              Full LoRA, 2,250 frames, 27,000 updates (+ report/)
  random_lora/            five Random LoRA masks, 2,250 frames (mask_manifest.json)
  random_lora_preliminary/  three Random LoRA masks on the earlier 500 / 100 split
  starter_baseline/       first zero-shot baseline script (baseline.yaml lists its default settings)
docs/                     TRAINING.md (standard training procedure), AWS setup, future work
aws/                      deployment scripts for the shared EC2 instance
```

## Training

Final training follows one procedure for every method: **[docs/TRAINING.md](docs/TRAINING.md)**.
In short, list the runs in a runs file and start the runner on the GPU host:

```bash
nohup bash scripts/run_suite.sh runs/final_s41 configs/final_runs.txt > /dev/null 2>&1 &
cat runs/final_s41/status.txt
```

Each run is `python -m src.train` with the locked `final_training` settings, followed by
`python -m src.evaluate` on checkpoint_val. Only the adapter groups change between methods. Every
command uses the thirty-group protocol (`configs/adapter_selection_30g_L1000.yaml`) unless
`--config` names another; the six-group Full / Random LoRA runs used `configs/adapter_selection.yaml`:

```bash
python -m src.train --checkpoint <uma-m-1p1.pt> --out runs/x/Full_LoRA --groups all
python -m src.train --checkpoint <uma-m-1p1.pt> --out runs/x/Random_01 \
    --mask experiments_30groups/random_lora_30g/Random_01.json
python -m src.train --checkpoint <uma-m-1p1.pt> --out runs/x/FA-JOINT --mask runs/selection/FA-JOINT.json
```

Analyse a finished suite against U0, Full LoRA and Random LoRA (figures, per-configuration CSV,
summary), or regenerate every analysis committed under `experiments/` and compare it with the files:

```bash
python -m src.analysis suite runs/final_s41 --out runs/final_s41/analysis --full --random
python -m src.analysis reproduce --out /tmp/analysis_check
```

Evaluate U0 or trained adapters with the U0 baseline's metric (test needs `--unlock-test --selection-record`):

```bash
python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label U0 --dataset checkpoint_val --output runs/eval/U0
python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label FA-JOINT_s41 \
    --adapters <run>/best_adapters.pt --dataset checkpoint_val --output runs/eval/FA-JOINT_s41
```

List the sites each adapter group captures in a UMA checkpoint:

```bash
python -m src.LoRA --checkpoint <uma-m-1p1.pt>
```
