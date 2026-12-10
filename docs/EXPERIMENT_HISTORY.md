# Experiment history: from the FA-JOINT idea to the tight-budget tests

Last updated 2026-12-09, after the seed-42 runs finished.

This file tells the story of the experiments in the order they happened. For each stage it says
what we expected, what we ran, what we found, and why we changed course. Every number comes from
a file in this repository; the [last section](#where-the-files-are) says which.

## Summary

Adapting UMA works: training small LoRA adapters cuts the hydrogen force error on held-out
geometries from 37.2 to about 8–9 meV/Å, whichever adapters we train. Our idea was that a smart
choice of *which* adapters to train (FA-JOINT) would beat a random choice under the same
parameter budget. So far it has not:

- At half of all adapter parameters, FA-JOINT, two simpler selectors and six random choices all
  ended within the same narrow range.
- At 10% and 25% of the parameters (seed 41), FA-JOINT was worse than every random choice. Our
  revised method, FA-JOINT-Full-H, was also no better than random.
- With a second training seed (seed 42), no selector is below the random mean at both budgets.

The differences between masks (at most 1.7 meV/Å) are small next to the effect of adapting at all
(about 28 meV/Å). The second seed shows that at 10% they are mostly training noise, while at 25%
they are real.

## Terms used below

| Term | Meaning |
|---|---|
| U0 | The pretrained UMA-M-1.1 model with no adaptation (frozen). The starting point. |
| LoRA adapter | A small trainable low-rank update added to a frozen weight matrix: W' = W + BA, rank 2. |
| Group | One adapter decision unit. In the final design: one role (R, S or A) in one of UMA's 10 blocks, so 30 groups. R = the radial network that turns atom distances into interaction weights (7,936 params); S = the two convolutions that build messages between neighbouring atoms (19,968); A = the per-atom update (6,400). |
| Mask | Which groups get an adapter (trained) and which do not (stay frozen): one yes/no per group. |
| Budget | The most adapter parameters a mask may use. "50%" = 171,520 of the 343,040 that all 30 groups need. |
| Inclusion-maximal | A mask that has no room left: no unused group would still fit in the budget. Every mask we train is inclusion-maximal, so all methods use about the same number of parameters. |
| Full LoRA | All 30 groups adapted (100%, twice the 50% budget). A reference, not a competitor. |
| Random / RandomFill | No-selection controls. Random: a mask drawn uniformly from all inclusion-maximal masks. RandomFill: groups taken in a random order until nothing more fits. |
| Probe | A short training run of one group alone (1,000 updates on 50 training configurations), used only to measure that group's effect. |
| Response | How a group changes the predicted energies and forces (probe prediction minus U0 prediction). |
| J (proxy) | FA-JOINT's score for a set of groups: the error that would remain if their responses were combined as well as possible. Lower is better. Computed before any real training. |
| H-force MAE | The primary metric: mean absolute error of the predicted forces on hydrogen atoms, per x/y/z component, against the DFT reference, in meV/Å. Lower is better. |
| Objective | The training loss evaluated on validation: energy, H-force and Cu-force errors, each scaled to U0's typical size and weighted 0.10 / 0.45 / 0.45. U0 scores 0.88. |
| selector_dev / checkpoint_val | The two halves (466 configurations each) of the validation cell family. selector_dev is used only to score selection methods; checkpoint_val picks each run's best checkpoint and gives every reported number. |
| Seed | The random seed of final training (adapter initialisation and data order). Most runs use seed 41. |

## The starting hypothesis (midterm report)

**Claim.** If we must choose which adapter groups to train under a fixed parameter budget, choosing
groups whose force corrections *complement* each other (FA-JOINT) gives a lower held-out
hydrogen-force error than ranking groups one by one (FA-Independent), ranking them by force
gradients (Force-Gradient), or choosing at random.

**How FA-JOINT works.**
1. Probe each group alone and record its response.
2. Treat the responses as features in a linear fit of U0's remaining errors (coefficients between
   0 and an upper bound, small ridge penalty). The error left after the fit is J.
3. Add groups greedily, each time the one that lowers J the most per parameter, until the budget
   is full.
4. Throw away the probes and train the chosen groups from scratch.

In short, it is forward stepwise regression with one feature per group. Because the fit is joint,
a group that only repeats a correction already chosen adds little, and FA-JOINT skips it.
FA-Independent scores each group alone and cannot see such repeats.

**What the claim silently assumes.**
- (A) A short probe shows what a group can do in full training.
- (B) Responses add up roughly linearly.
- (C) J ranks masks in the same order as their trained accuracy.

The rest of the project is, in effect, a test of these three assumptions.

**Planned setup.** 4–8 groups, 20–50-update probes, 2,000–4,000 training updates, three seeds per
method. Most of these changed, as the stages below explain.

## Stage 1. Baselines: does adapting UMA help at all?

**Question.** How wrong is U0 on our Cu/H data, and how much can adapters fix?

**What we ran.**
- U0 on checkpoint_val, and on the test family once.
- Full LoRA on the 2,250 training configurations (six-group configuration).

**Found.**
- U0's H-force MAE is 37.19 meV/Å on checkpoint_val (40.54 on the test family).
- Full LoRA brings it to 8.34 meV/Å, a 78% reduction.
- Full LoRA's validation loss stopped improving around epoch 9–12, so final training was set to
  12 epochs (27,000 updates) instead of the planned 2,000–4,000.

**So.** Adaptation clearly works. The open question is only whether the *choice* of adapters
matters.

## Stage 2. Six-group pilot: the selectors cannot be told apart

**Design.** Six groups: the three roles (R, S, A) in blocks 0–4 ("early") or 5–9 ("late"). Budget
50%. With so few groups, only 11 inclusion-maximal masks exist.

**What happened.**
- **v1, 50-update probes.** The fitted coefficients hit their upper bound of 1. FA-JOINT and
  FA-Independent chose the same mask (R_early, R_late, A_early, A_late).
- **v2, 1,000-update probes.** FA-JOINT, FA-Independent and Force-Gradient all chose that same
  mask.
- **Training that mask** gave an H-force MAE of 8.64 meV/Å. Five random six-group masks, trained
  the same way, gave 7.90–8.75, and Full LoRA gave 8.34. The selected mask is inside the random
  range.

**Why we changed course.** When every method picks the same mask, no comparison is possible.

**What changed.**
- Split every group by block: 30 groups, about 76 million inclusion-maximal masks at 50%.
- Keep 1,000-update probes.
- Raise the coefficient bound to 10.

## Stage 3. Thirty groups at half budget (50%)

**What we ran.**
- Probes for all 30 groups with probe seeds 41 and 42.
- Selection by FA-JOINT, FA-Independent and Force-Gradient.
- Six random masks (Random_01–03, RandomFill_01–03), drawn and committed *before* any probe
  response was read.
- Every mask trained from scratch: seed 41, 27,000 updates.

**Results (checkpoint_val, seed 41).**

| Model | Params | H force (meV/Å) | Objective |
|---|---:|---:|---:|
| U0 | 0 | 37.19 | 0.880 |
| Full LoRA, six-group config (100%) | 343,040 | 8.34 | 0.0240 |
| FA-JOINT | 171,520 | 8.41 | 0.0326 |
| FA-Independent | 163,328 | 8.59 | 0.0216 |
| Force-Gradient | 168,960 | 8.60 | 0.0228 |
| Six random masks: mean ± SD (range) | 165,888–171,520 | 8.50 ± 0.29 (8.18–8.89) | 0.0261 ± 0.0046 |

- Every adapted model cut the H-force error by 76–78%, close to Full LoRA.
- All three selectors fall inside the random range on H force, so selection did not help.
- On the objective, FA-JOINT was eighth of nine. Its copper-force and energy errors are high.
- Across the nine masks, the objective and the H-force MAE rank the masks in *opposite* orders
  (Spearman ρ = −0.63). The masks that fit hydrogen best tend to fit copper and energy worse.

**Why the selector did not help (diagnostics).**
- **Assumption A fails: the 30 responses are nearly the same correction.** One direction carries
  88% of their combined size, and that direction is mostly copper forces (92%), not hydrogen
  forces. After one or two groups, the rest have almost nothing new to add.
- **Most picks are tie-breaks.** R9 alone lowers J from 0.924 to 0.415, and J is lowest (0.387)
  after R9 + A9. Of the remaining 17 picks, 12 add a group whose fitted coefficient is zero. Those
  picks are decided by the tie-break rule (cheapest first), not by the data.
- **The choice is unstable.** Over 1,000 resamples of the 50 probe configurations, FA-JOINT
  returned 125 different masks, and the reported one appears in only 1.4% of them.
- **Assumption C fails: J does not predict training.** Across the nine trained masks, the
  Spearman correlation between J and the final objective is −0.15 (−0.23 against H-force MAE).
  The objective after 2 epochs of real training predicts the final objective much better
  (ρ = 0.83).
- **Trained models rely on groups the probes ignored.** Switching groups off one at a time in the
  trained models shows FA-Independent depends most on R7 and R5, yet the probe fit gave both a
  coefficient of zero.
- **The hardest data points.** The largest remaining errors are on H₂ molecules squeezed far below
  their normal bond length (< 0.6 Å). They are 2.4% of the training configurations but carry 55%
  of the training loss.

**Turning point.** J reaches its minimum after only two groups, R9 + A9: 14,336 parameters, about 4%
of Full LoRA. At 50%, the budget is so large that any mask covers the useful corrections. If
selection matters anywhere, it should be at tight budgets.
- An exploratory "stop when J stops improving" variant picked R9 + A9 for both probe seeds. It was
  not trained; it is on branch `edmund/fa-joint-stop`.
- The tight-budget study uses 10% and 25%. The 4% budget mentioned in the video and on Piazza was
  not run.

## Stage 4. Tight budgets (10% and 25%): the plan and two changes of course

Budgets: 10% = 34,304 parameters, 25% = 85,760. Training, data and checkpoint rule are the same as
at 50%. The plan and every later change are fixed in advance, with timestamps, in
[PREREG_TIGHT_BUDGET.md](PREREG_TIGHT_BUDGET.md).

### 4a. The plan (2026-12-07)

- **Old methods:** FA-JOINT, FA-Independent and Force-Gradient, re-run on the existing probes with
  only the budget changed. Benny trains them with Random_01–03.
- **New primary method: successive halving (SH).** Train 27 random masks briefly, keep the best
  third, train those longer, and repeat until one remains. This only works if short training
  ranks masks the same way as full training. So a *gate* had to pass first: on the nine 50%
  masks, does the H-force error after 0.5–1 epoch predict the final H-force error?
- **Success, declared in advance** (the primary metric is H-force MAE):
  - Level 1: below the random mean at both budgets.
  - Level 2: below every random mask at both budgets.
  - Everything else is described, not tested.

### 4b. First change: the gate fails, SH is dropped (addenda A2–A3)

| | after 1,125 updates | after 2,250 updates | needed |
|---|---:|---:|---:|
| ρ: short-run H error vs final H error | −0.67 | −0.72 | ≥ 0.5 |
| seed noise / difference between masks | 0.74 | 1.52 | < 0.5 |

- Short-run H-force rankings were *reversed* relative to the final ones.
- Retraining the same mask with another seed moved its score about as much as switching to a
  different mask.
- SH would therefore eliminate masks on noise. It was not run.

Note the contrast with Stage 3: short training predicts the final *objective* well, but not the
final *H-force* error. This is consistent with the two metrics ranking masks in opposite orders.

### 4c. Second change: FA-JOINT-Full-H becomes the primary method (addenda A4–A5)

**Idea.** Keep FA-JOINT's selection rule exactly, but replace the responses.

**How the responses are made.**
1. Train Full LoRA once (all 30 groups, under the 30-group protocol).
2. Measure each group's response by switching on only that group's trained adapter.
3. Fit and score J on the hydrogen-force rows only.

**Why this might fix Stage 3's problems.**
- The responses come from full training, not 1,000-update probes on 50 configurations.
  This addresses assumption A.
- Scoring on H rows targets the primary metric instead of the copper-dominated objective.

FA-JOINT-Full (the same method on all rows) is a secondary arm.

**Cost.** One Full LoRA run (about 1.85 GPU-h) plus the responses (about 0.5 GPU-h), shared by both
budgets.

**Diagnostics of the new responses.**
- They are more varied than the probes: the top direction carries 44% of the combined size on all
  rows, against 88% for the probes.
- They add up well on H rows: the sum of the 30 responses differs from Full LoRA's own response
  by 3% on selector_dev (25% on all rows).

**Check on the nine 50% masks.** Spearman of the new J against the final H-force MAE: ρ = 0.33,
below the 0.5 we hoped for. A5 had already made this check *reported only*: nine single-seed
points cannot decide it. So FA-JOINT-Full-H was trained at both budgets anyway, together with
RandomFill_01–03, which gives six random masks per budget.

### 4d. Results, seed 41

**10% budget (34,304)**, sorted by H-force MAE:

| Mask | Params | H force (meV/Å) | Cu force (meV/Å) | Objective |
|---|---:|---:|---:|---:|
| RandomFill_02 | 34,304 | 8.164 | 4.902 | 0.0383 |
| FA-JOINT-Full | 30,208 | 8.894 | 6.155 | 0.0415 |
| Random_02 | 33,536 | 8.895 | 5.052 | 0.0378 |
| RandomFill_03 | 32,768 | 9.058 | 6.699 | 0.0457 |
| RandomFill_01 | 30,208 | 9.071 | 6.191 | 0.0537 |
| Force-Gradient | 31,744 | 9.217 | 5.223 | 0.0322 |
| FA-Independent | 31,744 | 9.385 | 6.294 | 0.0421 |
| Random_01 | 31,744 | 9.411 | 5.800 | 0.0360 |
| **FA-JOINT-Full-H** (primary) | 30,208 | 9.423 | 4.482 | 0.0324 |
| Random_03 | 30,208 | 9.444 | 6.461 | 0.0443 |
| FA-JOINT | 33,536 | 9.854 | 7.113 | 0.0474 |
| *Mean of the six random masks* | | *9.007* | *5.851* | *0.0426* |

**25% budget (85,760)**, sorted by H-force MAE:

| Mask | Params | H force (meV/Å) | Cu force (meV/Å) | Objective |
|---|---:|---:|---:|---:|
| Random_02 | 81,408 | 8.048 | 4.589 | 0.0264 |
| RandomFill_02 | 80,640 | 8.053 | 4.886 | 0.0338 |
| FA-JOINT-Full | 84,480 | 8.241 | 5.051 | 0.0291 |
| RandomFill_03 | 84,480 | 8.245 | 6.265 | 0.0497 |
| Random_01 | 81,408 | 8.249 | 5.535 | 0.0365 |
| Random_03 | 82,944 | 8.375 | 4.861 | 0.0309 |
| RandomFill_01 | 80,384 | 8.515 | 5.467 | 0.0369 |
| **FA-JOINT-Full-H** (primary) | 85,248 | 8.523 | 4.420 | 0.0271 |
| FA-JOINT | 82,176 | 8.594 | 5.475 | 0.0318 |
| FA-Independent | 79,616 | 8.747 | 4.348 | 0.0217 |
| Force-Gradient | 82,688 | 8.752 | 4.642 | 0.0218 |
| *Mean of the six random masks* | | *8.248* | *5.267* | *0.0357* |

References on the same checkpoint_val set:
- U0: 37.19 meV/Å.
- Full LoRA retrained under the 30-group protocol (100%, 343,040 parameters): 8.370 meV/Å,
  objective 0.0237.

**Verdict on the primary method (final for seed 41, addendum A6).** FA-JOINT-Full-H fails both
success levels.
- Its H-force MAE is above the random mean at both budgets: +4.6% at 10%, +3.3% at 25%.
- It beats one of six random masks at 10% and none at 25%.

**Other observations (described, not tested).**
- **FA-JOINT** is worse than all six random masks at both budgets. FA-Independent and
  Force-Gradient each beat two of the six random masks at 10%, and none at 25%.
- **FA-JOINT-Full** (secondary arm, all rows) sits just below the random mean at both budgets. At
  25% the gap is 0.007 meV/Å, which is negligible.
- **The hydrogen-versus-copper trade-off seen at 50% is back.** FA-JOINT-Full-H has the lowest
  Cu-force error at 10% and the second lowest at 25%, and the methods with the lowest objective at 25%
  (FA-Independent, Force-Gradient) have the highest H-force error.
- **The masks barely differ.** At 25%, four of the six random masks beat Full LoRA
  (8.370), and all 11 masks lie within 0.7 meV/Å. At 10% they lie within 1.7 meV/Å.
- **The search worked; the proxy did not.** FA-JOINT-Full-H's mask ranks 4th of all 7,237
  inclusion-maximal masks by its own J at 10%, and in the best 0.05% of 3,373,725 at 25%. So the
  greedy search found nearly the best mask *by J*. What fails is the link from J to trained
  accuracy.
- **Post-hoc check: J against final H-force MAE** over all 11 masks:
  - 10%: ρ = −0.12 (−0.23 without the two FA-JOINT-Full masks);
  - 25%: ρ = −0.49 (−0.52 without them).
  - Lower J goes with slightly *higher* error, the wrong sign, and neither value is significant.

## Stage 5. Seed-42 repeat (addendum A6)

**Why.** Every comparison above uses one training seed. In Stage 4b, a second seed moved a mask's
short-run score about as much as switching masks. One seed therefore cannot separate a mask
effect from seed noise.

**What.** Benny's six seed-41 masks (FA-JOINT, Force-Gradient, FA-Independent, Random_01–03) are
trained again with `--seed 42`. Nothing else changes: same masks, configs and code.
- Benny trains the 25% runs.
- The AWS instance trains the 10% runs, as two suites at once.
- FA-JOINT-Full-H, FA-JOINT-Full and RandomFill get no seed-42 run, so the primary's verdict
  rests on seed 41.
- Runs that finish by 2026-12-09 12:00 EST enter the analysis. All 12 did; the last AWS run
  finished at 06:56 EST.

**H-force MAE (meV/Å), checkpoint_val.**

| Mask | 10% seed 41 | 10% seed 42 | 10% mean | 25% seed 41 | 25% seed 42 | 25% mean |
|---|---:|---:|---:|---:|---:|---:|
| FA-JOINT | 9.854 | 9.080 | 9.467 | 8.594 | 8.281 | 8.438 |
| Force-Gradient | 9.217 | 9.247 | 9.232 | 8.752 | 8.507 | 8.630 |
| FA-Independent | 9.385 | 9.298 | 9.341 | 8.747 | 8.603 | 8.675 |
| Random_01 | 9.411 | 9.170 | 9.291 | 8.249 | 8.219 | 8.234 |
| Random_02 | 8.895 | 9.139 | 9.017 | 8.048 | 7.906 | 7.977 |
| Random_03 | 9.444 | 9.640 | 9.542 | 8.375 | 8.558 | 8.466 |
| *Mean of Random_01–03* | *9.250* | *9.317* | *9.283* | *8.224* | *8.228* | *8.226* |

**Reported items (all decided in A6).**

| Item | 10% | 25% |
|---|---|---|
| Seed-to-seed difference within a mask (mean absolute), against the spread between masks | 0.26 meV/Å, against an SD of 0.31 (seed 41) and 0.20 (seed 42); the two seeds rank the masks in unrelated orders (ρ = −0.03) | 0.18 meV/Å, against an SD of 0.29 and 0.26; similar rankings (ρ = 0.71) |
| FA-JOINT, Force-Gradient, FA-Independent vs Random_01–03 at seed 42 (rank of 6, % vs random mean) | FA-JOINT 1st (−2.5%), Force-Gradient 4th (−0.7%), FA-Independent 5th (−0.2%) | FA-JOINT 3rd (+0.6%), Force-Gradient 4th (+3.4%), FA-Independent 6th (+4.6%) |
| The same on the two-seed mean | Force-Gradient 2nd (−0.6%), FA-Independent 4th (+0.6%), FA-JOINT 5th (+2.0%) | FA-JOINT 3rd (+2.6%), Force-Gradient 5th (+4.9%), FA-Independent 6th (+5.5%) |
| Post-hoc J vs final H-force MAE over these six masks (seed 42 / two-seed mean) | ρ = −0.03 / 0.37 | ρ = −0.37 / −0.54 |

**Found.**
- **At 10%, the seed matters as much as the mask.** FA-JOINT moved by 0.77 meV/Å, from the worst
  of the six masks at seed 41 to the best at seed 42. One training run cannot rank masks at this
  budget.
- **At 25%, the differences between masks are real.** Seed noise is smaller than the spread
  between masks, and Random_02 is the best mask at both seeds.
- **No selector beats random on the two-seed mean at both budgets.** Only Force-Gradient at 10% is
  below the Random_01–03 mean, by 0.6%, which is within the seed noise. At 25% all three
  selectors are 2.6–5.5% above it.

## Where things stand

| Statement | Evidence | Status |
|---|---|---|
| LoRA adaptation of UMA works on this data | 37.2 → about 8–9 meV/Å for every adapted model, at every budget | Firm |
| Half of the adapter parameters are enough | 50% masks ≈ Full LoRA; at 25%, most random masks ≈ Full LoRA | Firm for seed 41 |
| FA-JOINT beats random selection | Inside the random range at 50%; worse than every random mask at 10% and 25% | Not supported |
| FA-JOINT-Full-H beats random selection | Above the random mean at both budgets | Not supported (seed 41) |
| Probe-based J predicts trained accuracy | ρ = −0.15 at 50%; wrong sign at 10% and 25% | Not supported |
| Short real training predicts final H-force error | Reversed rankings in the gate (ρ ≈ −0.7) | Not supported |
| Differences between masks exceed seed noise | Seed-42 repeat: no at 10% (seed rankings unrelated), yes at 25% (ρ = 0.71) | Two seeds |
| Any selector beats random with two seeds | None is below the Random_01–03 mean at both budgets | Not supported |

## Not done yet

- **Test set.** Adapted models have not been evaluated on the test family. U0 was evaluated on it
  once (2026-12-01), so its labels have been seen. Whether and when to evaluate the final models
  on it is a team decision: TBD.
- **checkpoint_val does two jobs.** It both picks each run's best checkpoint and reports every
  number above. This is a known limitation and is listed in the report.

## Where the files are

| Stage | Folder |
|---|---|
| 1. U0 and Full LoRA | `experiments/uma_cuh_baseline/`, `experiments/u0_full_test/`, `experiments/full_lora/` |
| 1. Five six-group random masks | `experiments/random_lora/` (`random_lora_preliminary/` is an earlier 500/100 split) |
| 2. Six-group pilot | `experiments/fa_joint_independent_2250/` (v1), `experiments/protocol_v2_L1000/` (v2) |
| 3. 30-group probes and selection | `experiments_30groups/probes_30g_L1000_s41/`, `_s42/`, `selection_30g_L1000/` |
| 3. 30-group final runs (50%) | `experiments_30groups/final_30g_s41/` (selectors), `random_lora_seed41_results/` (six random masks, ablation, diagnostics) |
| 4. Masks at 10% / 25% | `experiments_30groups/selection_30g_L1000_b{10,25}/`, `random_lora_30g_b{10,25}/`, `random_lora_30g_fill_b{10,25}/` |
| 4. Old methods and Random_01–03, seed 41 | `results/tight_budget_seed41/` |
| 4. Full LoRA (30-group), FA-JOINT-Full, RandomFill, seed 41 | `experiments_30groups/full_lora_30g_s41/`, `fa_joint_full_*`, `final_30g_b{10,25}_fajf_s41/` ([README](../experiments_30groups/README_fa_joint_full_s41.md)) |
| 4–5. Decisions and their timing | [PREREG_TIGHT_BUDGET.md](PREREG_TIGHT_BUDGET.md); how to run: [TIGHT_BUDGET.md](TIGHT_BUDGET.md) |
| 5. Seed 42, 10% (AWS) | `experiments_30groups/final_30g_b10_s42_a/`, `final_30g_b10_s42_b/` |
| 5. Seed 42, 25% (Benny) | `results/tight_budget_25_seed42/` |
