#!/usr/bin/env bash
# Record of how the Full LoRA run (runs/full_2250_seed41) was executed on the GPU host.
# The Python scripts it ran were merged into src/train.py and src/evaluate.py; the originals
# are in commit b03b57a (git checkout b03b57a -- FullLoRA_FullData/full_2250_12epochs/code/scripts).
# The same run with the merged code, from the repository root:
#   python -m src.train --checkpoint <uma-m-1p1.pt> --groups all --out runs/final/Full_LoRA_s41
#   python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label U0 --output runs/eval/U0_checkpoint_val
#   python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label Full_LoRA_s41 \
#       --adapters runs/final/Full_LoRA_s41/best_adapters.pt --output runs/eval/Full_LoRA_s41_checkpoint_val
# This first stage ran 9000 updates (--max-updates 9000); run_12epochs.sh extended it to 27000.
set -u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uma
cd "$HOME/uma_full_2250_run"
export PYTHONPATH="$PWD"
run=runs/full_2250_seed41
python -u scripts/calibrate_u0_train.py > "$run/calibration_console.log" 2>&1
rc=$?
echo "CALIBRATION_EXIT_CODE=$rc" >> "$run/calibration_console.log"
if [ "$rc" -ne 0 ]; then echo "PIPELINE_FAILED=calibration:$rc" > "$run/pipeline_status.txt"; exit "$rc"; fi
python -u scripts/train_full_2250.py > "$run/training_console.log" 2>&1
rc=$?
echo "TRAIN_EXIT_CODE=$rc" >> "$run/training_console.log"
if [ "$rc" -ne 0 ]; then echo "PIPELINE_FAILED=train:$rc" > "$run/pipeline_status.txt"; exit "$rc"; fi
python -u scripts/evaluate_checkpoint_val.py > "$run/evaluation_console.log" 2>&1
rc=$?
echo "EVALUATION_EXIT_CODE=$rc" >> "$run/evaluation_console.log"
if [ "$rc" -ne 0 ]; then echo "PIPELINE_FAILED=evaluation:$rc" > "$run/pipeline_status.txt"; exit "$rc"; fi
echo PIPELINE_COMPLETE > "$run/pipeline_status.txt"
