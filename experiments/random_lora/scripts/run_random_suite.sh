#!/usr/bin/env bash
# Record of how the five Random LoRA masks (runs/random_2250/random_0k) were executed on the GPU
# host, with train_random_2250.py and evaluate_random_2250.py. Those scripts were merged into
# src/train.py and src/evaluate.py; the originals are in commit b03b57a under RandomLoRA/full_2250_five_masks/scripts/
# (e.g. git show b03b57a:RandomLoRA/full_2250_five_masks/scripts/train_random_2250.py), and the per-mask config.yaml files
# in commit 1cba5ee. This runner became scripts/run_suite.sh (docs/TRAINING.md); the same five
# runs are these lines of a runs file:
#   Random_01  --mask experiments/random_lora/mask_manifest.json --run random_01
#   ...
#   Random_05  --mask experiments/random_lora/mask_manifest.json --run random_05
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uma
cd "$HOME/uma_full_2250_run"
export PYTHONPATH="$PWD"
suite=runs/random_2250
for name in random_01 random_02 random_03 random_04 random_05; do
  run="$suite/$name"
  export RANDOM_RUN_DIR="$run"
  echo "RUNNING=$name" > "$suite/status.txt"
  if [ ! -f "$run/training_complete.txt" ]; then
    resume=()
    if [ -f "$run/latest_state.pt" ]; then resume=(--resume); fi
    python -u scripts/train_random_2250.py "${resume[@]}" >> "$run/training_console.log" 2>&1
    rc=$?
    echo "TRAIN_EXIT_CODE=$rc" >> "$run/training_console.log"
    if [ "$rc" -ne 0 ]; then echo "FAILED=$name:train:$rc" > "$suite/status.txt"; exit "$rc"; fi
    echo TRAINING_COMPLETE > "$run/training_complete.txt"
  fi
  if [ ! -f "$run/evaluation_complete.txt" ]; then
    python -u scripts/evaluate_random_2250.py > "$run/evaluation_console.log" 2>&1
    rc=$?
    echo "EVALUATION_EXIT_CODE=$rc" >> "$run/evaluation_console.log"
    if [ "$rc" -ne 0 ]; then echo "FAILED=$name:evaluation:$rc" > "$suite/status.txt"; exit "$rc"; fi
    echo EVALUATION_COMPLETE > "$run/evaluation_complete.txt"
  fi
done
echo SUITE_COMPLETE > "$suite/status.txt"
