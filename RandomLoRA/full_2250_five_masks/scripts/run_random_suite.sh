#!/usr/bin/env bash
# Record of how the five Random LoRA masks (runs/random_2250/random_0k) were executed on the
# GPU host. The Python scripts it ran were merged into src/train.py and src/evaluate.py; the
# originals are in commit b03b57a (git checkout b03b57a -- RandomLoRA/full_2250_five_masks/scripts).
# The same runs with the merged code, from the repository root:
#   for k in 01 02 03 04 05; do
#     groups=$(python -c "import sys, yaml; print(*yaml.safe_load(open(sys.argv[1]))['adapters']['active_groups'])" \
#              RandomLoRA/full_2250_five_masks/configs/random_$k/config.yaml)
#     python -m src.train --checkpoint <uma-m-1p1.pt> --groups $groups --out runs/final/Random_${k}_s41
#     python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label Random_${k}_s41 \
#         --adapters runs/final/Random_${k}_s41/best_adapters.pt --output runs/eval/Random_${k}_s41_checkpoint_val
#   done
# An interrupted src.train run continues with the same command plus --resume.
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
