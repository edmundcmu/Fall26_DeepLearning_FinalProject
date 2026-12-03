#!/usr/bin/env bash
# Record of the preliminary Random LoRA repeats (masks 42 and 43) on the earlier 500 / 100-frame
# split. The Python scripts it ran were removed when training and evaluation were merged into
# src/train.py and src/evaluate.py, which train only on the locked full split. The originals are
# in commit b03b57a under RandomLoRA/training/scripts/ (e.g. git show b03b57a:RandomLoRA/training/scripts/train_random_mask42.py).
set -u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uma
cd "$HOME/uma_lora_project"
export PYTHONPATH="$PWD"
for mask in 42 43; do
  run="runs/random/seed41_mask${mask}"
  python -u "scripts/train_random_mask${mask}.py" > "$run/console.log" 2>&1
  rc=$?
  echo "TRAIN_EXIT_CODE=$rc" >> "$run/console.log"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
  python -u "scripts/evaluate_random_mask${mask}.py" > "$run/evaluation_console.log" 2>&1
  rc=$?
  echo "EVAL_EXIT_CODE=$rc" >> "$run/evaluation_console.log"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
done
echo REPEATS_COMPLETE > runs/random/repeats_complete.txt
