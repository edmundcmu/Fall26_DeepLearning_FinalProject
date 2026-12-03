#!/usr/bin/env bash
# Record of how the Full LoRA run (runs/full_2250_seed41) was executed on the GPU host.
# The Python scripts it ran were merged into src/train.py and src/evaluate.py; the originals
# are in commit b03b57a (git checkout b03b57a -- FullLoRA_FullData/full_2250_12epochs/code/scripts).
# The same run with the merged code, from the repository root:
#   python -m src.train --checkpoint <uma-m-1p1.pt> --groups all --out runs/final/Full_LoRA_s41
#   python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label U0 --output runs/eval/U0_checkpoint_val
#   python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label Full_LoRA_s41 \
#       --adapters runs/final/Full_LoRA_s41/best_adapters.pt --output runs/eval/Full_LoRA_s41_checkpoint_val
# Here the 9000-update run was resumed to 27000: the src.train command above with --resume
# (resuming replays the same update sequence as one uninterrupted 27000-update run).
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
