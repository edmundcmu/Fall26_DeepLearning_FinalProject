#!/usr/bin/env bash
# FA-JOINT-Full-H, from the trained Full LoRA to the finals at 10% and 25% (prereg addendum A5,
# docs/TIGHT_BUDGET.md). Run once on the GPU host, from a worktree of the deployed commit:
#
#   nohup bash scripts/run_fa_joint_full.sh > ~/uma-data/runs/fa_joint_full.log 2>&1 & disown
#
# Steps (each is skipped if already done, so the same command resumes after an interruption):
#   1. wait until $R/full_lora_30g_s41/status.txt says SUITE_COMPLETE (exit if it says FAILED)
#   2. responses: every group alone inside the Full LoRA (GPU, ~30 min)  -> $R/fa_joint_full_responses
#   3. check on the nine half-budget masks (CPU, seconds; reported only, not a gate)
#   4. select + plan at 10% and 25% (CPU, seconds) -> $R/fa_joint_full_{b10,b25}, $R/final_runs_fajf_{b10,b25}.txt
#   5. the two final suites, at the same time on the one GPU -> $R/final_30g_{b10,b25}_fajf_s41
#   6. while they train: the maximal-mask enumeration (CPU, niced; diagnostic)
#
# Environment: R (default ~/uma-data/runs), UMA_CHECKPOINT (as scripts/run_suite.sh), CONDA_ENV
# (default uma; empty = the Python on PATH). A lock file refuses a second copy, and the final
# suites inherit it, so it is held until they finish: run_suite itself has no lock.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R="${R:-$HOME/uma-data/runs}"
checkpoint="${UMA_CHECKPOINT:-/home/ubuntu/uma_cuh_baseline/checkpoints/checkpoints/uma-m-1p1.pt}"
conda_env="${CONDA_ENV-uma}"
full="$R/full_lora_30g_s41"
responses="$R/fa_joint_full_responses"

mkdir -p "$R"
exec 9> "$R/fa_joint_full.lock"
if ! flock -n 9; then
  echo "$(date): another run_fa_joint_full.sh (or its final suites) holds $R/fa_joint_full.lock" >&2
  exit 1
fi
if [ -n "$conda_env" ]; then
  set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate "$conda_env"; set -u
fi
cd "$repo"
export PYTHONPATH="$repo"
say() { echo "$(date '+%F %T %Z') $*"; }

# 1. the Full LoRA
until grep -qx SUITE_COMPLETE "$full/status.txt" 2>/dev/null; do
  if grep -q '^FAILED' "$full/status.txt" 2>/dev/null; then
    say "Full LoRA suite failed: $(cat "$full/status.txt")"; exit 1
  fi
  say "waiting for $full: $(cat "$full/status.txt" 2>/dev/null || echo 'no status yet')"
  sleep 300
done

# 2. responses (a rerun skips the finished groups)
if [ ! -f "$responses/additivity.json" ]; then
  say "responses"
  python -u -m src.fa_joint_full responses --checkpoint "$checkpoint" \
    --adapters "$full/Full-LoRA/final_adapters.pt" --out "$responses"
fi

# 3. the check (reported only)
if [ ! -f "$responses/check.json" ]; then
  say "check"
  python -u -m src.fa_joint_full check --responses "$responses" \
    --probes experiments_30groups/probes_30g_L1000_s41 --out "$responses/check.json" \
    || say "check failed (reported only; the finals go ahead)"
fi

# 4. masks and runs files
for b in b10 b25; do
  if [ ! -d "$R/fa_joint_full_$b" ]; then
    say "select $b"
    python -u -m src.fa_joint_full select --responses "$responses" \
      --config "configs/adapter_selection_30g_L1000_$b.yaml" --out "$R/fa_joint_full_$b"
  fi
  python -u -m src.fa_joint_full plan --selection "$R/fa_joint_full_$b" --out "$R/final_runs_fajf_$b.txt"
done

# 5. the finals: two suites on the one GPU (1.23x the throughput of one at a time)
pids=()
for b in b10 b25; do
  suite="$R/final_30g_${b}_fajf_s41"
  if grep -qx SUITE_COMPLETE "$suite/status.txt" 2>/dev/null; then continue; fi
  say "final suite $b -> $suite"
  SELECTION_CONFIG="configs/adapter_selection_30g_L1000_$b.yaml" \
    bash scripts/run_suite.sh "$suite" "$R/final_runs_fajf_$b.txt" > "$suite.log" 2>&1 &
  pids+=($!)
done

# 6. diagnostic, on the CPU while the suites train
for b in b10 b25; do
  nice -n 19 python -u -m src.fa_joint_full enumerate --responses "$responses" \
    --selection "$R/fa_joint_full_$b" > "$R/fa_joint_full_$b.enumeration.log" 2>&1 \
    || say "enumeration $b failed (diagnostic only)"
done

rc=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || rc=$?; done
for b in b10 b25; do say "$b: $(cat "$R/final_30g_${b}_fajf_s41/status.txt")"; done
exit "$rc"
