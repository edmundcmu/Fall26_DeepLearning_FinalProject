# Pre-registration: tight-budget comparison

The body below is the version committed in `dacb2ab` (2026-12-07), before the gate runs. It is not
edited any more: every later change is in the [addendum](#addendum) at the end, with a timestamp, a
reason, and what had been seen. **The addendum supersedes the body** where they differ; in
particular, the primary new method is now FA-JOINT-Full-H, not SH. How to run each step is in
[TIGHT_BUDGET.md](TIGHT_BUDGET.md).

## Question

At tight budgets, does a mask chosen by a data-driven method reach a lower H-force MAE than a
random mask with the same number of parameters? The two budgets are 10% (34,304) and 25% (85,760)
of the 343,040 adapter parameters.

## Arms

All arms are trained at both budgets.

| Arm | Mask source | Selection compute |
|---|---|---|
| FA-JOINT, FA-Independent, Force-Gradient | `src.selection` on the existing seed-41 L1000 probes; config unchanged except `parameter_budget` (fill_budget, a ≤ 10) | probes already run (≈ 2 GPU-h, shared by both budgets) |
| Random_01–03 | maximal_uniform, seed 20261203, n = 3 | 0 |
| RandomFill_01–03 (tier 3) | random_order_fill, same seed | 0 |
| **SH (primary new method)** | Pool of 27 masks uniform over the maximal masks, seed 20261207, excluding every Random / RandomFill mask. Rungs 1,125 / 3,375 / 10,125 updates, keeping 9 / 3 / 1 | ≈ 5.8 GPU-h per budget |
| RS-rung0 (control for SH) | Best of SH rung 0 (same 27 masks, 1,125 updates, no halving) | about half of SH's |
| RS-58 (tier 2b) | Best of rung 0 over the 27 pool masks plus 31 reserve masks; run only if running 2 jobs per GPU gives ≥ 1.4× throughput | ≈ SH's |
| **LOO-Knapsack (secondary new method)** | ΔH_g = selector_dev H-force MAE of the trained Full LoRA with group g switched off, minus with all groups on. The selected mask is the inclusion-maximal mask with the largest ΣΔH_g | ≈ 0.5 GPU-h, shared |

**Scoring and ties.** SH and RS score the adapters at the end of each rung (`final_adapters.pt`)
on selector_dev H-force MAE. Ties are broken by lower Cu-force MAE, then by pool order. The SH
winner is resumed to 27,000 updates; that resumed run is its final run. LOO ties are broken by
the larger sum, then the larger parameter count, then config order.

## Fixed for every arm

- **Training:** seed 41; AdamW, lr 1e-4, weight decay 0.001, constant schedule, batch 1, float32,
  27,000 updates. No arm gets tuned hyperparameters.
- **Checkpoint:** the best of the 24 checkpoint_val objectives (every 1,125 updates), as at half
  budget.
- **Data:**
  - selection uses only train and selector_dev;
  - checkpoint_val chooses checkpoints and gives every reported number;
  - the test set stays sealed (opening it is a separate team decision).
- **Masks:** every mask is inclusion-maximal within its budget. `src.short_runs.check_mask` checks
  this for `--groups` runs, and `src.train --mask` checks the budget.

## Gate (before SH)

The nine half-budget masks are rerun to 1,125 and to 2,250 updates and scored on selector_dev. The
noise runs are RandomFill_01–03 with seed 42 (only seeds 41 and 42 are used in this project). The ceiling is the
nine existing final adapters scored on selector_dev.

Notation:
- **ρ_U** = Spearman between the selector_dev H-force MAE at U updates and the final
  checkpoint_val H-force MAE (n = 9).
- **r_U** = within-mask SD / between-mask SD of the selector_dev H-force MAE at U updates.
- **ceiling** = Spearman between the final adapters' selector_dev H-force MAE and their
  checkpoint_val H-force MAE.

| Outcome | Condition | Action |
|---|---|---|
| REPRO-ANOMALY | checkpoint_val val_loss at 1,125 differs from the original log by > 1% (relative) for any mask | old methods only; SH postponed |
| PASS | ρ_1125 ≥ 0.5 and r_1125 < 0.5 | SH-27 |
| PASS-1ep | not PASS, but ρ_2250 ≥ 0.5 and r_2250 < 0.5 | SH-18: first 18 pool masks, rungs 2,250 / 6,750 / 20,250, keep 6 / 2 / 1 |
| UNDECIDED | neither, and ceiling < 0.5 | SH-18, labelled "proxy not validated" |
| FAIL | neither, and ceiling ≥ 0.5 | no SH; LOO-Knapsack is primary; RandomFill_01–03 take SH's GPU time |

With n = 9, a Spearman of 0.5 has a one-sided p of about 0.09. The threshold of 0.5 is a working
threshold, not a significance test.

## Metrics and success

**Metrics:**
- **Primary:** the final run's checkpoint_val H-force MAE.
- **Secondary:** Cu-force MAE, aligned energy MAE, normalized objective.
- **Guardrail:** a secondary metric more than 10% worse than the median Random mask is flagged.

**Success**, judged separately for SH and LOO-Knapsack. N = 3 random masks cannot support a
significance claim, so we declare three levels:
1. **Consistent with improvement:** below the Random mean at both budgets.
2. **Stronger evidence:** below every Random mask at both budgets. If the method were no better
   than random, this would happen with probability 1/16 (≈ 0.06).
3. **Everything else** (SH vs RS-rung0 and RS-58, vs FA-JOINT, vs Force-Gradient) is described,
   not tested.

We also report the relative improvement over the Random mean and the rank among the Random masks.

## Reporting rules

- **Compute:** every arm reports its selection GPU-h, final-run GPU-h and the total.
- **No re-runs to improve results:** no other seed is run to improve a result. A crash is only
  resumed (`--resume`).
- **All arms are reported**, including failed ones and SH finalists that did not win. The selected
  masks' selector_dev scores are not used as evidence (winner's curse).
- **Diagnostic, after the fact:** at each tight budget, the Spearman of the 1,125-update
  selector_dev H-force MAE against the final H-force MAE, over the masks no proxy chose
  (FA-JOINT, Force-Gradient, Random, LOO-Knapsack). Their split final runs give these pairs for
  free.

## Known limitations (declared now)

- **One seed and N = 3 random masks** per budget (6 if tier 3 runs).
- **The gate is checked at 50% only.**
- **SH is a search, not a transferable selector.** It uses more selection compute than FA-JOINT.
- **lr 1e-4 is kept for comparability**, although small masks may prefer a larger rate.
- **No published evidence that short runs rank MLIP fine-tunes.**
- **Few S masks in the 10% pool:** at 10% only 20% of the maximal masks contain an S group, so a
  uniform pool of 27 holds few of them.

## Addendum

Each entry: timestamp (EST), what changed, why, and what had been seen.

**A1. 2026-12-07, before 23:32. RS-58 is not run.** While the gate ran 2 jobs on one GPU, each
1,125-update stage took 451 s of training against 277 s alone (6,658 s per 27,000 updates in the
half-budget FA-JOINT run): 2 × 277 / 451 ≈ 1.23× throughput, below the 1.4× the body requires for
RS-58. Seen: only these timings and the reproducibility check below (FA-JOINT's checkpoint_val
val_loss at 1,125 updates: 0.1563935 against 0.1563941 in the original log, 4 × 10⁻⁶ relative). No
selector_dev score had been seen.

**A2. 2026-12-07, 23:32. SH is no longer the primary new method.** SH searches over random masks
with real training; it is not a cheap, model-informed selector, which is what this project asks
about, and it costs about 5.8 GPU-h per budget. It could at most be a reference for how much a
search can find. Decided before any gate result was seen (the gate runs were still running).

**A3. 2026-12-07, after 23:32. Gate result, and SH is not run.**

| | 1,125 updates | 2,250 updates | threshold |
|---|---|---|---|
| ρ_U (vs final H-force MAE) | −0.67 | −0.72 | ≥ 0.5 |
| r_U (within / between SD) | 0.74 | 1.52 | < 0.5 |

Neither stage passes, so the outcome is FAIL or UNDECIDED. The ceiling, which decides between
them, is not measured yet: only the three FA final adapters are on the GPU host, and the six Random
ones are in the release `random-lora-30groups-seed41-complete`. **Deviation:** SH-18 is not run even
if the outcome is UNDECIDED. At half budget the short-run H-force ranking ran opposite to the final
ranking, and seed noise was as large as the differences between masks, so SH's eliminations would
have no basis. Its GPU time goes to FA-JOINT-Full (A4). The result itself is reported.

**A4. 2026-12-07, about 23:45. The primary new method is FA-JOINT-Full-H** (`src/fa_joint_full.py`).
- **Definition.** FA-JOINT's selection rule, unchanged: the Eq. 5 joint fit (ridge 10⁻³ relative,
  0 ≤ a ≤ 10), J on selector_dev, greedy fill, ties. Only the responses change: q_g = f(θ + Δ_g) −
  f(θ), where Δ_g is group g's adapters in a trained Full LoRA and every other group is off. No
  training is involved.
- **Rows.** FA-JOINT-Full-H fits Eq. 5 and scores J on the H-force rows only. FA-JOINT-Full uses
  every Eq. 2 row, as FA-JOINT; its masks and check are reported, and it is trained only if GPU
  time remains. Reason: the primary metric is the H-force MAE, and at half budget the final
  objective and H-force MAE rank the masks in opposite orders (ρ = −0.63), so a J that tracks the
  objective would select against H. Decided before any Full-LoRA response was computed.
- **Why not LOO-Knapsack.** Summing ΔH_g cannot see that several groups do the same job: training
  the Full LoRA spreads that job's credit over them, and the knapsack may take several of them.
  Avoiding duplicates is what matters at a tight budget. The joint fit can see it: once one group
  is in, a second with a parallel response adds almost nothing to J. LOO-Knapsack is the fallback.
- **Why not conditional probing.** Its probes cost about as much as short real training (A3 shows
  that short training does not rank the masks), on less data, with the same probe signal that
  failed.
- **Full LoRA.** Retrained under the thirty-group protocol: `src.train --groups all`, seed 41,
  27,000 updates (suite `full_lora_30g_s41`). The existing Full LoRA was trained with another code
  base, and its weights exist only as a release asset. The responses use its `final_adapters.pt`,
  because `best_adapters.pt` is chosen on checkpoint_val.
- **Check, before any final run.** Compute the Spearman of J(S), from the Full-LoRA responses on
  the H-force rows, against the final checkpoint_val H-force MAE of the nine half-budget masks.
  - ρ ≥ 0.5: train FA-JOINT-Full-H at 10% and at 25%.
  - Otherwise: do not train it, report the check, and fall back to LOO-Knapsack.
  - Every cell (Full-LoRA responses or the original probes, by H or all rows, against H or the
    objective) is reported.
- **What had been seen when the check rule was written.** The check code had been run on the
  original probes only, to confirm that it reproduces the final report: −0.15 against the
  objective, and a top-direction share of 0.881 on selector_dev. Those cells are: probes/all −0.23
  (H) and −0.15 (objective); probes/H 0.08 (H) and 0.28 (objective). No Full-LoRA response had
  been computed.
- **Success.** The body's levels apply to FA-JOINT-Full-H in place of SH.
- **Compute.** Report FA-JOINT-Full's selection cost with everything counted (Full LoRA ≈ 1.85
  GPU-h plus responses ≈ 0.5 GPU-h), and separately what this project added. One Full LoRA serves
  both budgets.
- **Diagnostics.** Report:
  - `additivity.json`: the distance between the sum of the 30 responses and the Full LoRA's own
    response, which measures the linearity Eq. 5 assumes;
  - the responses' top-direction share, to compare with the probes' 0.881;
  - the bound hits of a*.

**Limitations added by A3 and A4.**
- **The check is weak.** It compares against single-seed final runs at half budget, and the gate
  found seed noise comparable to the differences between masks.
- **Rescaling is approximate.** Eq. 5 approximates "group g trained alone" by rescaling g's share
  of a jointly trained Full LoRA (a ≤ 10). The approximation fails if training g alone would learn
  something g never learned inside the Full LoRA.

**A5. 2026-12-08, 01:25. The check is not a gate; random control, core arm and diagnostics added.**
Written while the Full LoRA was still training, before any Full-LoRA response was computed.
`scripts/run_fa_joint_full.sh` runs everything below on the GPU host.
- **The check (A4) is reported, not a gate.** FA-JOINT-Full-H is trained at 10% and 25% whatever
  its outcome. Reason: nine single-seed points cannot decide it. With no real link, ρ ≥ 0.5 still
  happens with P ≈ 0.09, and A3 found seed noise as large as the differences between masks. The
  tight-budget finals test the method directly. LOO-Knapsack is not run; its GPU time goes to the
  random control.
- **Random control: N = 6 per budget.** RandomFill_01–03 (the body's tier 3: random_order_fill,
  seed 20261203, committed in `32dc7c2`) are trained at both budgets on the AWS GPU, after
  FA-JOINT-Full-H. Benny trains Tier 1 only (FA-JOINT, Force-Gradient, Random_01–03). The success
  levels of the body apply with every Random and RandomFill run that finishes by 2026-12-08 23:59
  EST. Level 2 (below every one, at both budgets) then has chance (1/7)² ≈ 0.02 if the method is
  no better than random, instead of 1/16. This treats Random and RandomFill masks as one pool of
  random maximal masks; they come from two samplers, so the figure is approximate. The comparison
  with Random_01–03 alone (the body's definition) is also reported.
- **Core-only arm** (`FA-JOINT-Full-H-core`). Fill groups are the selected groups with a* = 0.
  Greedy takes them only because they still fit, and the tie-break picks the cheapest first
  (A groups), then the earliest. If FA-JOINT-Full-H has any fill group, its core groups (a* > 0)
  are also trained alone. This arm is not inclusion-maximal, which deviates from the body. It is a
  diagnostic (does the fill help or hurt?), not a selection method, and is not judged for success.
- **FA-JOINT-Full** (every Eq. 2 row) is trained last, only if its mask differs from every earlier
  one. On the original probes it equals FA-JOINT's mask, which Benny trains.
- **AWS order, per budget, both budgets at once on the one GPU:** FA-JOINT-Full-H, RandomFill_01,
  _02, _03, the core arm, FA-JOINT-Full. A mask identical to an earlier line or to a Tier-1 mask is
  not trained again; it takes that run's result. The primary is always trained.
  `python -m src.fa_joint_full plan` writes this list; the order is fixed now.
- **Diagnostics added** (all reported; none changes a mask or a run):
  - **Cancellation index**: ‖Σ_g D q_g‖² / Σ_g ‖D q_g‖² over all 30 groups and over each selected
    set, on the fit set and on selector_dev. It is 1 if the responses are orthogonal on average,
    below 1 if co-adapted groups cancel, and up to K if they are parallel.
  - **Core and fill groups** of every variant.
  - **Exhaustive check of greedy**: J of every inclusion-maximal mask (7,237 at 10%, 3,373,725 at
    25%), on H and on all rows. Report the best mask and the rank of every selected and trained
    mask. The best mask is not trained.
  - **Post-hoc J vs final H**: at each budget, the Spearman of J (Full-LoRA responses, H rows) against
    the final checkpoint_val H-force MAE, over every mask that finishes there. Report it with and
    without the FA-JOINT-Full masks, which J itself chose. `select` writes these J values in
    `summary.json` (`J_by_mask`) before any final run starts.
- **What had been seen.**
  - The Full LoRA's suite status only; no Full-LoRA response had been computed.
  - The new code was tested on the original probes relabelled as responses. On them, H rows select
    R0 R9 A4 A7 at 10% (core R0 R9) and ten groups at 25% (core again R0 R9). Every Eq. 2 row gives
    FA-JOINT's committed masks, and greedy ranks first among all maximal masks on H rows.
  - These are probe results, not Full-LoRA results.

**A6. 2026-12-08, about 23:00 EST. Seed-42 repeat of the seed-41 Tier-1 set.** Written after every
seed-41 final at both budgets had been seen, and before any seed-42 final finished.
- **Seed-41 verdict (final, unchanged by anything below).** FA-JOINT-Full-H fails level 1 and
  level 2. Its H-force MAE is above the mean of the six random masks at both budgets (+4.6% at 10%,
  +3.3% at 25%) and above the mean of Random_01–03 alone (+1.9%, +3.6%). It is below one of six
  random masks at 10% and none at 25%.
- **What.** Benny's seed-41 set (`results/tight_budget_seed41` on
  `benny/tight-budget-10-25-seed41-results`) is trained again with `--seed 42`, and nothing else:
  FA-JOINT, Force-Gradient, FA-Independent and Random_01–03, at both budgets. Same mask files
  (identical at `32dc7c2` and `24b48bd`), same budget configs, same training and evaluation code
  (`src/train.py`, `src/evaluate.py` and `scripts/run_suite.sh` are identical at `32dc7c2`, Benny's
  runs, and `24b48bd`, the AWS runs). Only the adapter initialisation and the frame order change.
  - Benny: 25%.
  - AWS: 10%, two suites at once on the one GPU, started 2026-12-09 03:52 UTC.
    `final_30g_b10_s42_a`: FA-JOINT, Random_01, Random_03. `final_30g_b10_s42_b`: Random_02,
    Force-Gradient, FA-Independent.
  - FA-JOINT-Full-H, FA-JOINT-Full and RandomFill_01–03 get no seed-42 run. FA-JOINT-Full-H's
    verdict rests on seed 41 alone.
  - Earlier AWS suites with another list (FA-JOINT-Full-H first) were started at 03:38 UTC and
    stopped before producing any result: the 25% one at 03:40 UTC during its U0 evaluation, the 10%
    one at 03:52 UTC at step 3,099 of 27,000 of FA-JOINT-Full-H, before any checkpoint_val
    evaluation. Their directories are kept as `*.stopped` and are not analysed.
- **Why.** IDL §4.3 planned paired seed repeats (`final_training.repeat_seeds`). In short runs, A3
  found the seed noise of a mask about as large as the spread between masks (r_U 0.74 and 1.52).
  The seed-41 final H-force MAEs of all 11 masks at a budget lie within 1.7 meV/Å (10%) and
  0.7 meV/Å (25%) of each other. One seed cannot separate a mask effect from seed noise. The repeat
  covers the same set at both budgets; it is not a re-run of one arm to improve it.
- **Cutoff.** Seed-42 runs that finish by 2026-12-09 12:00 EST enter the analysis. Unfinished runs
  are reported as unfinished. The AWS instance stops at the cutoff. No third seed.
- **Reported, whatever the outcome.**
  - Per mask: seed-41 and seed-42 H-force MAE, and their difference.
  - The seed-to-seed difference within a mask, compared with the spread between masks.
  - FA-JOINT, Force-Gradient and FA-Independent against Random_01–03 at seed 42 and on the
    two-seed mean (rank and relative difference; described, not tested, as in the body).
  - The post-hoc J vs final H Spearman (A5's J values) at seed 42 and on the two-seed mean, over
    these six masks.
- **What had been seen.** All seed-41 finals at 10% and 25%, 11 masks per budget. No seed-42
  result.
