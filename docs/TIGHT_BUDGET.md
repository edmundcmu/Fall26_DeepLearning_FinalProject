# Tight-budget experiments (10% and 25%)

Branch `edmund/tight-budget-fa-joint-full` (named `edmund/tight-budget-sh` until 2026-12-08, when SH was dropped). The decisions are fixed in advance in
[PREREG_TIGHT_BUDGET.md](PREREG_TIGHT_BUDGET.md). This file explains what runs and how to run it.

## Current plan (2026-12-07): FA-JOINT-Full-H is the primary new method

The gate failed: at half budget, short-run H-force rankings ran opposite to the final ones
(ρ = −0.67 at 1,125 updates and −0.72 at 2,250). So SH is not run (prereg addenda A2–A3). The
primary new method is **FA-JOINT-Full-H** (addendum A4). It is FA-JOINT's selection rule, unchanged,
applied to each group's response inside a trained Full LoRA instead of to the 50-frame probes,
and fitted and scored on the H-force rows. The sections after this one describe the original SH
plan and are kept for the record.

After A4, addendum A5 fixed the rest before any Full-LoRA response existed:
- The nine-mask check is reported, not a gate: FA-JOINT-Full-H is trained at both budgets either way.
- RandomFill_01–03 are trained on AWS at both budgets (6 random masks per budget with Benny's
  Random_01–03). Benny trains Tier 1 only.
- If the primary has fill groups (a* = 0), its core groups alone are also trained (diagnostic arm).
- Diagnostics: cancellation index, core/fill, the exhaustive rank of every mask among the
  inclusion-maximal masks, and J of every trained mask for a post-hoc J vs final H-force check.

On the GPU host, from a worktree of the deployed commit, one command does everything. It waits for
the Full LoRA, then runs the steps below; rerunning it resumes, and a lock refuses a second copy.

```bash
cd ~/uma-releases/<release>
nohup bash scripts/run_fa_joint_full.sh > ~/uma-data/runs/fa_joint_full.log 2>&1 & disown
```

| Step | What | Where (`R=~/uma-data/runs`) | Time |
|---|---|---|---|
| 1 | wait for `$R/full_lora_30g_s41/status.txt` = SUITE_COMPLETE | | until ~01:45 EST |
| 2 | `responses`: each group alone inside the Full LoRA | `$R/fa_joint_full_responses` | ~30 min GPU |
| 3 | `check` on the nine half-budget masks (reported only) | `.../check.json` | seconds |
| 4 | `select` + `plan` at 10% and 25% | `$R/fa_joint_full_{b10,b25}`, `$R/final_runs_fajf_{b10,b25}.txt` | seconds |
| 5 | two final suites at once on the one GPU | `$R/final_30g_{b10,b25}_fajf_s41` | ~3 h per run pair |
| 6 | `enumerate` (CPU, niced) while they train | `$R/fa_joint_full_{b}/enumeration_{H,all}.json` | minutes |

Each suite trains, in this order (A5): FA-JOINT-Full-H, RandomFill_01, _02, _03,
FA-JOINT-Full-H-core (if any fill), FA-JOINT-Full (if it differs from FA-JOINT). Expected, if
nothing fails: primary ~05:15 EST, RandomFill ~08:15 / 11:15 / 14:15, core ~17:15, all rows ~20:15.

`select` writes `FA-JOINT-Full-H.json` (primary), `FA-JOINT-Full.json` (every Eq. 2 row, as
FA-JOINT), their `-prune` and `FA-Independent-` variants, `FA-JOINT-Full-H-core.json` if the primary
has fill groups, and `summary.json`. `tests/test_fa_joint_full.py` checks two things on the original
probes. First, the same selection code with every Eq. 2 row reproduces the committed FA-JOINT masks
at 10% and 25%. Second, the check code reproduces the final report's −0.15 and 0.881. The tests
also run select, plan and enumerate end to end on those probes, relabelled as responses.

## In one paragraph

At half budget, every mask landed inside the random range: H-force MAE 8.18–8.89 meV/Å for all
nine masks. So we repeat the comparison at two tight budgets, 10% (34,304 parameters, exactly one
block's R+S+A) and 25% (85,760 parameters). The original methods (FA-JOINT, Force-Gradient,
FA-Independent) and the Random control are re-selected on CPU from the existing probes, with only
the budget changed. The new method is **successive halving (SH)**:
- Draw 27 random inclusion-maximal masks.
- Train each for 0.5 epoch, then rank them by selector-dev H-force MAE.
- Keep the best third and train them longer. Repeat until one mask is left.
- Continue that winner to the full 27,000 updates.

A secondary method, **LOO-Knapsack**, ablates each group from the trained Full LoRA and keeps the
groups whose removal hurts H-force most. Before SH, a **gate** checks on the nine existing
half-budget masks whether a short run's H-force MAE predicts the final one.

## Why a short run costs nothing extra

src.train:
- seeds LoRA A from (seed, group) and the frame order from the seed;
- uses a constant learning rate;
- on `--resume` restores the adapters, the optimizer, the frame order and the RNG states.

So, with seed 41, the first U updates of any run of a mask are identical, up to GPU
non-determinism. A 1,125-update short run is the beginning of that mask's 27,000-update final run,
and resuming it to 27,000 *is* the final run. Three consequences:
- The SH winner needs no fresh retraining.
- The candidates share common random numbers: they differ only in the mask, not in seed luck.
- The gate's short runs of the half-budget masks must reproduce their old logs at update 1,125,
  which doubles as a reproducibility check.

## Every training run (full scenario)

One "final run" = 27,000 updates ≈ 1.85 GPU-h (0.247 s/update including the checkpoint_val
evaluation every 1,125 updates). A selector_dev evaluation takes ≈ 40 s.

| # | Run | Budget | What | GPU-h | Tier |
|---|---|---|---|---|---|
| 1 | Gate: 9 half-budget masks × (1,125 → 2,250 updates), each stage scored on selector_dev | 50% | proxy check | ≈ 2.0 | 1 |
| 2 | Gate: RandomFill_01–03 with seed 42 (same two stages; seed 41 vs 42 gives the within-mask noise) | 50% | noise | ≈ 0.65 | 1 |
| 3 | Gate: 9 existing final adapters on selector_dev | 50% | ceiling | ≈ 0.15 | 1 |
| 4 | LOO ablation: Full LoRA with each of the 30 groups switched off, on selector_dev | – | secondary method | ≈ 0.5 | 2 |
| 5 | FA-JOINT, Force-Gradient, Random_01–03 (5 final runs per budget) | 10%, 25% | original methods + control | 2 × 9.3 | 1 |
| 6 | SH: 27 × 1,125, then 9 to 3,375, then 3 to 10,125, then the winner to 27,000 | 10%, 25% | new method | 2 × 7.0 | 1 |
| 7 | LOO-Knapsack final run | 10%, 25% | secondary method | 2 × 1.85 | 2 |
| 8 | Best of SH rung 0 (= random search over the same 27 masks, no halving), resumed to 27,000 | 10%, 25% | control for SH | 2 × ≤ 1.85 | 2 |
| 9 | RS-58: the 31 reserve masks at 1,125; the best of all 58 resumed to 27,000 | 10%, 25% | matched-compute control | 2 × ≈ 5 | 2b, only if 2 jobs/GPU give ≥ 1.4× throughput |
| 10 | RandomFill_01, FA-Independent (if its mask differs from FA-JOINT's), RandomFill_02, RandomFill_03 | 10%, 25% | more Random, last selector | 2 × 7.4 | 3 |

Totals:
- Tier 1: ≈ 36 GPU-h.
- Tiers 1–2: ≈ 44 GPU-h.
- Full scenario with 2b and 3: ≈ 69 GPU-h.

Two GPUs give 56 GPU-h between Monday 20:00 and Tuesday 23:59 EST. Tier 3 therefore fits only
partly, unless running two jobs per GPU raises throughput (test it first; see step 1).

U0 and Full LoRA do not depend on the budget and are not rerun. The test set is not touched by any
script here: `src.short_runs` refuses it. Opening it is a separate team decision.

## Steps

The paths are from the repository root on the GPU host, inside the `uma` environment
(`export PYTHONPATH=$PWD`). `CKPT` is the pinned `uma-m-1p1.pt`.

**0. CPU preparation (once, before any tight-budget training).** These steps change nothing
already committed.

```bash
PROBES=runs/probes_30g_L1000 bash scripts/prep_tight_budgets.sh
```

For each budget, this writes:
- the Random_01–03 and RandomFill_01–03 masks (seed 20261203, as at half budget);
- the FA-JOINT / FA-Independent / Force-Gradient selections from the seed-41 probes;
- the SH pool (seed 20261207, no Random / RandomFill mask in it).

It prints every mask. Commit these directories and the pre-registration before step 2.

**0b. GPU smoke test (≈ 10 min, before leaving SH running overnight).** This runs the whole
train → evaluate → promote → resume → final-evaluation chain on 3 candidates with tiny rungs, into
a throwaway directory:

```bash
python -m src.successive_halving run --config configs/adapter_selection_30g_L1000_b10.yaml \
    --checkpoint $CKPT --pool experiments_30groups/sh_b10/pool.json --out runs/smoke_sh \
    --n-candidates 3 --rungs 10 20 --keep 1 --final-updates 30
```

Each selector_dev evaluation still takes about 40 s. Delete `runs/smoke_sh` afterwards.

**1. Concurrency test (15 min).**
1. Start two training jobs on one GPU (for example two gate jobs: `--jobs 2` in step 2).
2. Compare the seconds per update in their `training.jsonl` with 0.247 s.
3. If the total throughput is ≥ 1.4×, use `--jobs 2` for every short-run step and run RS-58.

**2. Gate (GPU-A, ≈ 3.2 GPU-h).**

```bash
python -m src.proxy_validation run --checkpoint $CKPT --out runs/proxy_validation \
    --final FA-JOINT=<dir>/FA-JOINT/best_adapters.pt ... RandomFill_03=<dir>/RandomFill_03/best_adapters.pt
python -m src.proxy_validation analyze --out runs/proxy_validation
```

`analyze` writes `validation_summary.json` and prints the predeclared outcome and the action:

| Outcome | Action |
|---|---|
| PASS | SH-27 as in step 5 |
| PASS-1ep | SH-18: `--n-candidates 18 --rungs 2250 6750 20250 --keep 6 2` |
| UNDECIDED | SH-18 anyway, labelled "proxy not validated" |
| FAIL | Cancel SH. LOO-Knapsack becomes the primary new method, and SH's slots go to RandomFill_01–03 |
| REPRO-ANOMALY | Run the old methods only until the difference is understood |

**3. Original methods (one GPU per budget).**

```bash
SELECTION_CONFIG=configs/adapter_selection_30g_L1000_b10.yaml \
  nohup bash scripts/run_suite.sh runs/final_30g_b10_s41 configs/final_runs_b10.txt > /dev/null 2>&1 &
```

The 25% suite is the same with `b25`. Later runs are added by appending lines to the end of the
runs file; the candidates are listed in its header.

**4. LOO (any GPU, ≈ 0.5 GPU-h, then CPU).**

```bash
python -m src.loo_ablation ablate --checkpoint $CKPT --config configs/adapter_selection_30g_L1000.yaml \
    --adapters <Full LoRA final_adapters.pt> --out runs/loo_full_lora
python -m src.loo_ablation select --loo runs/loo_full_lora/loo.json \
    --config configs/adapter_selection_30g_L1000_b10.yaml --costs runs/probes_30g_L1000/manifest.json \
    --out experiments_30groups/loo_b10          # and b25
```

The six-group Full LoRA file works: the adapters are loaded by site, and both groupings cover the
same sites. Then append the `LOO-Knapsack` line to the runs file.

**5. SH (one GPU per budget, ≈ 7 GPU-h each).**

```bash
python -m src.successive_halving run --config configs/adapter_selection_30g_L1000_b10.yaml \
    --checkpoint $CKPT --pool experiments_30groups/sh_b10/pool.json --out runs/sh_b10 [--jobs 2]
```

- **Outputs:** `runs/sh_b10/ledger.json` records every score, the promotions, the SH winner and
  the best of rung 0. The winner's directory `runs/sh_b10/candidates/<name>/` is a complete final
  run, with `eval_checkpoint_val/metrics.json`.
- **Crashes:** rerun the same command. Finished stages and evaluations are skipped, and an
  interrupted stage resumes.
- **Preview:** `--dry-run` prints the commands without running anything.

**6. Controls for SH.**

```bash
python -m src.successive_halving finish --name <RS-rung0 from the ledger> ...same flags...   # skip if it is the SH winner
python -m src.successive_halving reserve ...same flags...                                    # RS-58, tier 2b only
python -m src.successive_halving finish --name <RS-58 from the ledger> ...same flags...
```

**7. Tier 3:** append lines to the runs files in the order the header lists.

## Files

| File | Purpose |
|---|---|
| `configs/adapter_selection_30g_L1000_b10.yaml`, `_b25.yaml` | The thirty-group config with only `parameter_budget` changed (checked by a test) |
| `configs/final_runs_b10.txt`, `_b25.txt` | Runs files for `scripts/run_suite.sh` |
| `scripts/prep_tight_budgets.sh` | Step 0 |
| `src/short_runs.py` | Idempotent train-to-U / evaluate helpers, budget and maximality checks, Spearman |
| `src/successive_halving.py` | SH: pool, run, reserve, finish, status |
| `src/proxy_validation.py` | The gate: run, analyze |
| `src/loo_ablation.py` | LOO: ablate, select |
| `experiments_30groups/half_budget_reference.json` | The nine half-budget final results the gate compares against |
| `tests/test_tight_budget.py` | CPU tests: configs, pool, SH rungs and ranking, LOO knapsack against brute force, gate |
