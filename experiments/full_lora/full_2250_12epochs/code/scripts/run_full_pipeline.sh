#!/usr/bin/env bash
# Record of how the Full LoRA run (runs/full_2250_seed41) was executed on the GPU host, with
# train_full_2250.py, train_full_2250_12epochs.py and evaluate_checkpoint_val.py. Those scripts
# were merged into src/train.py and src/evaluate.py; the originals are in commit b03b57a under
# FullLoRA_FullData/full_2250_12epochs/code/scripts/ (e.g. git show b03b57a:FullLoRA_FullData/full_2250_12epochs/code/scripts/train_full_2250.py).
# The standard way to run it now (docs/TRAINING.md) is one line in a runs file:
#   Full_LoRA  --groups all
# This first stage ran 9000 updates; run_12epochs.sh then resumed it to 27000.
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
