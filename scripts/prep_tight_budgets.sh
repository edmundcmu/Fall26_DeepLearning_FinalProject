#!/usr/bin/env bash
# CPU preparation of the tight-budget protocol (docs/TIGHT_BUDGET.md), run ONCE on the GPU host
# (the uma environment: src.random_masks and src.selection need torch and ase), before any
# tight-budget training. For each budget (b10 = 34,304, b25 = 85,760 parameters) it writes:
#
#   experiments_30groups/random_lora_30g_<b>/          Random_01-03     (maximal_uniform, seed 20261203)
#   experiments_30groups/random_lora_30g_fill_<b>/     RandomFill_01-03 (random_order_fill, same seed)
#   experiments_30groups/selection_30g_L1000_<b>/      FA-JOINT, FA-JOINT-prune, FA-Independent,
#                                                      Force-Gradient (+ enumeration, bootstrap, ...)
#                                                      from the existing seed-41/42 L1000 probes
#   experiments_30groups/sh_<b>/pool.json              SH pool: 27 + 31 reserve masks, seed $SH_POOL_SEED,
#                                                      none equal to a Random / RandomFill mask
#
# Nothing is trained. Every step refuses to overwrite its output, so a rerun after a failure
# needs the half-written directory removed first. Commit all four directories (and the
# pre-registration) before the first tight-budget training run.
#
#   PROBES=runs/probes_30g_L1000 bash scripts/prep_tight_budgets.sh
#
# Environment: PROBES (the src.probes output with both seeds and force_gradient.json; default
# runs/probes_30g_L1000), SH_POOL_SEED (default 20261207, predeclared), CONDA_ENV (default uma;
# empty = the python on PATH), WORKERS (enumeration processes; default every CPU).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
probes="${PROBES:-runs/probes_30g_L1000}"
sh_seed="${SH_POOL_SEED:-20261207}"
conda_env="${CONDA_ENV-uma}"
if [ -n "$conda_env" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "$conda_env"
fi
cd "$repo"
export PYTHONPATH="$repo"
workers=()
[ -n "${WORKERS:-}" ] && workers=(--workers "$WORKERS")

for f in "$probes/manifest.json" "$probes/force_gradient.json"; do
  [ -f "$f" ] || { echo "missing $f (set PROBES)" >&2; exit 2; }
done

for b in b10 b25; do
  cfg="configs/adapter_selection_30g_L1000_$b.yaml"
  rnd="experiments_30groups/random_lora_30g_$b"
  fill="experiments_30groups/random_lora_30g_fill_$b"
  sel="experiments_30groups/selection_30g_L1000_$b"
  pool="experiments_30groups/sh_$b/pool.json"
  echo "=== $b: $(grep -E '^  parameter_budget:' "$cfg")"

  [ -d "$rnd" ]  || python -m src.random_masks --config "$cfg" --costs "$probes/manifest.json" --out "$rnd"
  [ -d "$fill" ] || python -m src.random_masks --config "$cfg" --costs "$probes/manifest.json" --out "$fill" \
                      --method random_order_fill
  [ -d "$sel" ]  || python -m src.selection --config "$cfg" --probes "$probes" --out "$sel" \
                      --gradient-scores "$probes/force_gradient.json" \
                      --random-manifest "$rnd/mask_manifest.json" "$fill/mask_manifest.json" \
                      --enumeration reported ${workers[@]+"${workers[@]}"} 2>&1 | tee "$sel.log"
  [ -f "$pool" ] || python -m src.successive_halving pool --config "$cfg" --costs "$probes/manifest.json" \
                      --seed "$sh_seed" --exclude "$rnd/mask_manifest.json" "$fill/mask_manifest.json" \
                      --out "$pool"
  [ -f "$sel.log" ] && mv "$sel.log" "$sel/"

  python - "$sel" "$rnd" "$fill" "$pool" <<'EOF'
import json, sys
from pathlib import Path
sel, rnd, fill, pool = map(Path, sys.argv[1:])
print(f"{'mask':16s} {'params':>8s}  groups")
for name in ("FA-JOINT", "FA-JOINT-prune", "FA-Independent", "Force-Gradient"):
    r = json.loads((sel / f"{name}.json").read_text())
    print(f"{name:16s} {r['total_params']:8d}  {' '.join(r['group_ids'])}")
for d in (rnd, fill):
    for m in json.loads((d / "mask_manifest.json").read_text())["masks"]:
        print(f"{m['name']:16s} {m['trainable_parameters']:8d}  {' '.join(m['groups'])}")
p = json.loads(pool.read_text())
print(f"SH pool: {p['n_pool']} + {p['n_reserve']} reserve masks of {p['population']:,} (seed {p['seed']})")
EOF
done
echo "Done. Commit experiments_30groups/{random_lora_30g,random_lora_30g_fill,selection_30g_L1000,sh}_b{10,25}."
