# Pre-registration: tight-budget comparison (DRAFT, not yet frozen)

This file is frozen by committing it before the first tight-budget training run. Every later
change goes into the addendum at the end, with a timestamp and a reason. How to run each step is in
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

(Empty. Each entry: timestamp, what changed, why, and whether any result had been seen.)
