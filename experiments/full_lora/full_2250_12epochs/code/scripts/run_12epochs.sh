#!/usr/bin/env bash
# Record of how the Full LoRA run (runs/full_2250_seed41) was executed on the GPU host, with
# train_full_2250.py, train_full_2250_12epochs.py and evaluate_checkpoint_val.py. Those scripts
# were merged into src/train.py and src/evaluate.py; the originals are in commit b03b57a under
# FullLoRA_FullData/full_2250_12epochs/code/scripts/ (e.g. git show b03b57a:FullLoRA_FullData/full_2250_12epochs/code/scripts/train_full_2250.py).
# The standard way to run it now (docs/TRAINING.md) is one line in a runs file:
#   Full_LoRA  --groups all
# Here the 9000-update run was resumed to 27000 (src.train --resume replays the same update
# sequence as one uninterrupted 27000-update run).
set -u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uma
cd "$HOME/uma_full_2250_run"
export PYTHONPATH="$PWD"
run=runs/full_2250_seed41
while [ ! -f "$run/pipeline_status.txt" ]; do sleep 15; done
if ! grep -qx PIPELINE_COMPLETE "$run/pipeline_status.txt"; then
  echo 'EXTENSION_FAILED=original_pipeline' > "$run/pipeline_12epochs_status.txt"
  exit 1
fi
mkdir -p "$run/epoch4_snapshot"
cp "$run/latest_state.pt" "$run/best_adapters.pt" "$run/final_adapters.pt" "$run/training.jsonl" "$run/training_console.log" "$run/evaluation_console.log" "$run/epoch4_snapshot/"
for f in "$run"/*checkpoint_val*; do [ ! -f "$f" ] || cp "$f" "$run/epoch4_snapshot/"; done
python -u scripts/train_full_2250_12epochs.py --resume > "$run/training_12epochs_console.log" 2>&1
rc=$?
echo "TRAIN_12_EXIT_CODE=$rc" >> "$run/training_12epochs_console.log"
if [ "$rc" -ne 0 ]; then echo "EXTENSION_FAILED=train:$rc" > "$run/pipeline_12epochs_status.txt"; exit "$rc"; fi
python -u scripts/evaluate_checkpoint_val.py > "$run/evaluation_12epochs_console.log" 2>&1
rc=$?
echo "EVALUATION_12_EXIT_CODE=$rc" >> "$run/evaluation_12epochs_console.log"
if [ "$rc" -ne 0 ]; then echo "EXTENSION_FAILED=evaluation:$rc" > "$run/pipeline_12epochs_status.txt"; exit "$rc"; fi
echo PIPELINE_12EPOCHS_COMPLETE > "$run/pipeline_12epochs_status.txt"
