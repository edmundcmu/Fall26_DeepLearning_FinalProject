#!/usr/bin/env bash
# Standard runner for final training (docs/TRAINING.md). Trains and evaluates every run of a
# runs file, one after another, the way the Full and Random LoRA runs were run
# (experiments/random_lora/scripts/run_random_suite.sh).
#
#   bash scripts/run_suite.sh <suite dir> <runs file>
#   nohup bash scripts/run_suite.sh runs/final_s41 configs/final_runs.txt > /dev/null 2>&1 &
#
# Runs file: one run per line, "<name> <src.train arguments>", e.g.
#   FA-JOINT   --mask runs/selection/FA-JOINT.json
# Whole-line comments (#) and blank lines are skipped; relative paths are from the repository root.
#
# Output, for each run <name>:
#   <suite>/<name>/                       src.train output: training.jsonl, best_adapters.pt,
#                                         final_adapters.pt, latest_state.pt, provenance.json, ...
#   <suite>/<name>/training_console.log   training stdout + stderr, then TRAIN_EXIT_CODE=
#   <suite>/<name>/eval_checkpoint_val/   src.evaluate output: metrics.json, predictions
#   <suite>/<name>/evaluation_console.log evaluation stdout + stderr, then EVALUATION_EXIT_CODE=
#   <suite>/<name>/training_complete.txt, evaluation_complete.txt
# and once per suite: <suite>/U0/ (U0 on checkpoint_val, same metric), <suite>/runs.txt (the runs
# file), <suite>/status.txt (RUNNING=<name>, FAILED=<name>:<step>:<exit code> or SUITE_COMPLETE).
#
# Rerunning the same command skips finished steps and resumes an interrupted training run from
# its latest_state.pt. Lines may be appended to the runs file later; existing lines may not change.
#
# Environment: UMA_CHECKPOINT (default: the checkpoint path on the shared GPU host),
# SELECTION_CONFIG (the protocol config of every src.train and src.evaluate call of the suite,
# from the repository root; default configs/adapter_selection_30g_L1000.yaml, as src.data
# DEFAULT_CONFIG; the six-group runs need SELECTION_CONFIG=configs/adapter_selection.yaml; the
# suite keeps the one it was started with, in <suite>/config.txt) and CONDA_ENV (default uma;
# set it empty to use the Python already on PATH).
set -uo pipefail

if [ $# -ne 2 ]; then
  echo "usage: bash scripts/run_suite.sh <suite dir> <runs file>" >&2
  exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runs_file="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
suite="$(mkdir -p "$1" && cd "$1" && pwd)"
checkpoint="${UMA_CHECKPOINT:-/home/ubuntu/uma_cuh_baseline/checkpoints/checkpoints/uma-m-1p1.pt}"
conda_env="${CONDA_ENV-uma}"
default_config=configs/adapter_selection_30g_L1000.yaml  # src.data.DEFAULT_CONFIG
legacy_config=configs/adapter_selection.yaml             # the default until 2026-12-03 (six groups)
config="${SELECTION_CONFIG:-$default_config}"

if [ -n "$conda_env" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "$conda_env"
fi
cd "$repo"
export PYTHONPATH="$repo"

status="$suite/status.txt"
fail() { echo "FAILED=$1" > "$status"; echo "FAILED=$1" >&2; exit "$2"; }

# Every run of a suite uses one config. A suite started before config.txt existed (runs.txt but
# no config.txt) used the default of that time, the six-group $legacy_config: it keeps it.
if [ ! -f "$suite/config.txt" ] && [ -f "$suite/runs.txt" ]; then
  if [ -n "${SELECTION_CONFIG:-}" ] && [ "$SELECTION_CONFIG" != "$legacy_config" ]; then
    echo "$suite was started before config.txt existed, i.e. with $legacy_config, not $SELECTION_CONFIG" >&2
    exit 2
  fi
  config="$legacy_config"
fi
if [ ! -f "$config" ]; then
  echo "SELECTION_CONFIG: no file $config (paths are from the repository root)" >&2
  exit 2
fi
if [ -f "$suite/config.txt" ]; then
  if [ "$(cat "$suite/config.txt")" != "$config" ]; then
    echo "$suite was started with SELECTION_CONFIG=$(cat "$suite/config.txt"), not $config" >&2
    exit 2
  fi
else
  echo "$config" > "$suite/config.txt"
fi
if grep -Eq '^[^#].*(^|[[:space:]])--config([[:space:]=]|$)' "$runs_file"; then
  echo "$runs_file: set the config with SELECTION_CONFIG, not --config in a run line" >&2
  exit 2
fi

# The suite keeps the runs file it was started with; later invocations may only append to it.
if [ -f "$suite/runs.txt" ]; then
  old_size=$(wc -c < "$suite/runs.txt")
  if ! head -c "$old_size" "$runs_file" | cmp -s - "$suite/runs.txt"; then
    echo "$runs_file changes lines of $suite/runs.txt; only appending runs is allowed" >&2
    exit 2
  fi
fi
[ "$runs_file" -ef "$suite/runs.txt" ] || cp "$runs_file" "$suite/runs.txt"

evaluate() {  # <label> <run dir> [--adapters <file>]
  local label=$1 dir=$2 rc
  shift 2
  [ -f "$dir/evaluation_complete.txt" ] && return 0
  if [ ! -f "$dir/eval_checkpoint_val/metrics.json" ]; then  # metrics.json is written last
    python -u -m src.evaluate --checkpoint "$checkpoint" --config "$config" --label "$label" \
      --dataset checkpoint_val --output "$dir/eval_checkpoint_val" "$@" \
      < /dev/null > "$dir/evaluation_console.log" 2>&1
    rc=$?
    echo "EVALUATION_EXIT_CODE=$rc" >> "$dir/evaluation_console.log"
    [ "$rc" -eq 0 ] || fail "$label:evaluation:$rc" "$rc"
  fi
  echo EVALUATION_COMPLETE > "$dir/evaluation_complete.txt"
}

echo "RUNNING=U0" > "$status"
mkdir -p "$suite/U0"
evaluate U0 "$suite/U0"

while read -r name args <&3; do
  case "$name" in ''|'#'*) continue ;; esac
  case "$name" in */*|.|..|U0) fail "runs-file:bad-name:$name" 2 ;; esac
  run="$suite/$name"
  echo "RUNNING=$name" > "$status"
  mkdir -p "$run"
  if [ ! -f "$run/training_complete.txt" ]; then
    resume=()
    if [ -f "$run/latest_state.pt" ]; then resume=(--resume); fi
    # $args is deliberately unquoted: it holds several src.train arguments.
    python -u -m src.train --checkpoint "$checkpoint" --config "$config" --out "$run" $args \
      ${resume[@]+"${resume[@]}"} < /dev/null >> "$run/training_console.log" 2>&1
    rc=$?
    echo "TRAIN_EXIT_CODE=$rc" >> "$run/training_console.log"
    [ "$rc" -eq 0 ] || fail "$name:train:$rc" "$rc"
    echo TRAINING_COMPLETE > "$run/training_complete.txt"
  fi
  adapters="$run/best_adapters.pt"
  [ -f "$adapters" ] || adapters="$run/final_adapters.pt"  # no checkpoint_val step was reached
  evaluate "$name" "$run" --adapters "$adapters"
done 3< "$suite/runs.txt"

echo SUITE_COMPLETE > "$status"
