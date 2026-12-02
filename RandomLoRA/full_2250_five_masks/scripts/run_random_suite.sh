#!/usr/bin/env bash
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
