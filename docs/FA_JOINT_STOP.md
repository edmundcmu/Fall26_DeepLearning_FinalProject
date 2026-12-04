# FA-JOINT-stop and unequal parameter counts (for discussion)

Proposed 2026-12-04 by the selector lead. **Post hoc and not in IDL.** Uncommitted on branch
`edmund/fa-joint-stop`. Nothing here changes the reported comparison at 171,520 parameters or
the official selection run on main.

**The question for Vincent:** FA-JOINT-stop ends at 14,336 parameters, while every other method
fills 171,520. How should we compare methods that use different parameter counts? The proposal
is option B below: keep 171,520 as the primary table, and report FA-JOINT-stop as a labelled
secondary result against controls re-selected at its own count. The open questions are at the end.

## 1. What the selection showed

The official run on main is in `runs/selection_30g_L1000`, not in the repo yet. Settings: seed
41, 50-frame fit set, a <= 10, bootstrap 1000, every maximal set at 171,520 enumerated. Its
selections match the earlier smoke run exactly.

- FA-JOINT's J(selector_dev) is lowest after two greedy steps: J(empty) 0.9235, then R9 0.4148,
  then R9 + A9 0.3871. After that, every best gain is about zero (the group enters with a* = 0)
  or negative. `fill_budget` keeps adding groups until nothing fits, so 17 more groups end at
  0.4222.
- No set that fills the budget gets near R9 + A9. Over all 75,988,930 maximal sets at 171,520,
  J runs from 0.4186 to 0.5127 (median 0.4363). Adding groups raises J on selector_dev, because
  a* is fit on 50 other frames.
- At 171,520 the methods are therefore close:
  - FA-JOINT is in the best 1.7% of maximal sets.
  - Random_03 (0.4217) is in the best 1.1%, ahead of FA-JOINT.
  - The six committed Random masks score 0.4217 to 0.4363.
  - Force-Gradient is worse than 95.9% of the sets.
- The likely reason is collinearity: the top singular direction of the probe responses holds 88%
  of the D-weighted response energy. So almost any half of the groups covers it.
- The 19-group FA-JOINT set is unstable. Seeds 41 and 42 share 15 of 19 groups. In 1000 bootstrap
  resamples, FA-JOINT picks 125 different sets, and the reported one only 1.4% of the time.
  FA-Independent picks the same set in all 1000.
- A "least harm" rule (take the smallest loss when every gain is negative) changed two late picks
  (R8 to R6, both a* = 0) but not the final J (0.4222). It was dropped.

## 2. FA-JOINT-stop

**Rule:** FA-JOINT under `stop_policy: positive_gain`. It stops at the first step whose best
gain is not above the tie tolerance (`TIE_RTOL * J_empty / min cost`). Its set is a prefix of
FA-JOINT's greedy path.

**A bug that this rule exposed:** `positive_gain` stopped only on `gain <= 0`. On seed 41 the
third step's best gain is +2.6e-20, which is rounding. So the rule added A7 with a* = 0: 6,400
parameters that the fit does not use. The fix applies the same tolerance that already decides
ties. It changes nothing under `fill_budget`, which is what the reported selection uses.

**Same choice in every setting run so far:**

| Setting | FA-JOINT-stop | Params (share of 171,520) | J stop | J FA-JOINT at 171,520 |
| --- | --- | --- | --- | --- |
| Seed 41, 50 frames (reported) | R9 + A9 | 14,336 (8.4%) | 0.3871 | 0.4222 (19 groups) |
| Seed 42, 50 frames | R9 + A9 | 14,336 (8.4%) | 0.3728 | 0.4308 (18 groups) |
| Seed 41, 100 frames | R9 + S5 + A9 | 34,304 (20.0%) | 0.3710 | 0.3710 (20 groups) |
| Seed 41, 150 frames | R9 + S5 + A9 | 34,304 (20.0%) | 0.3739 | 0.4406 (21 groups) |

- Bootstrap of the seed-41 fit set: R9 + A9 in 198 of 200 resamples in the exploratory script,
  and 20 of 20 in the branch smoke run.
- Eq. 5 bound 1, 10 or none: R9 + A9 every time.

**At its own count b\* = 14,336** (seed 41; the branch writes these to `budget_matched/`). There are
145 inclusion-maximal sets: one R group with one A group (100 sets), or two A groups (45 sets).

| Method at b* | Groups | Params | J | Rank among 145 maximal sets |
| --- | --- | --- | --- | --- |
| FA-JOINT-stop | R9 + A9 | 14,336 | 0.3871 | 1 |
| FA-Independent | R9 + A9 | 14,336 | 0.3871 | 1 |
| Force-Gradient | R9 + A0 | 14,336 | 0.4578 | 19 |
| Random_02 | R4 + A4 | 14,336 | 0.5888 | 54 |
| Random_01 | A0 + A2 | 12,800 | 0.6209 | 74 |
| Random_03 | A5 + A8 | 12,800 | 0.6237 | 83 |

- Over all 145 maximal sets, the uniform-Random expectation is J 0.5887 (median 0.6186, worst
  0.7463). At 171,520 the whole population spans only 0.4186 to 0.5127. On the proxy, the
  choice of groups matters much more at the small count.
- The other settings show the same pattern at their own b\* (exploratory script):
  - Force-Gradient: 0.41 to 0.44.
  - Random mean: 0.52 to 0.60.
  - FA-Independent: within 0.002 of FA-JOINT-stop.

## 3. What the branch changes (uncommitted)

| File | Change |
| --- | --- |
| `src/selection.py` | `positive_gain` ignores gains within `TIE_RTOL`, in FA-JOINT and in FA-Independent. New `StoppingGreedySelector` ("FA-JOINT-stop"), run by `run_fa_selectors` when `report_stop_variant` is true, so it also appears in bootstrap, the fit-set, seed and bound sensitivity checks, and the enumeration at 171,520. New `budget_matched()` and `--stop-random-manifest`. |
| `src/random_masks.py` | `--budget` draws masks for another parameter count, with the same seed and count. |
| `configs/adapter_selection_30g_L1000.yaml` | `report_stop_variant: true`, in the selection section only. That section is not in the protocol hash, so the probes stay valid. |
| `experiments_30groups/random_lora_30g_b14336/` | Three `maximal_uniform` masks at 14,336 (seed 20261203, population 145), drawn after b\* was known. |
| `tests/` | 4 new tests: rounding-size gain, stop-variant reporting, budget-matched controls, mask `--budget`. 145 pass. |

How b\* works in `main()`:

- b\* is FA-JOINT-stop's parameter count on the reported seed and fit set.
- The `--stop-random-manifest` masks must reproduce at exactly b\*, or the run stops before
  writing anything and prints the `src.random_masks --budget` command to use.
- `budget_matched/` holds FA-Independent and Force-Gradient re-selected at b\*, the Random masks
  at b\*, and an enumeration of every maximal set at b\*. That enumeration always runs, because its
  mean is the uniform-Random expectation at b\*.
- `summary.json` gains a `budget_matched` block.

Unchanged: `src/train.py` and `configs/final_runs.txt`. `src.train` refuses any selection whose
recorded budget is not 171,520, so the b\* controls cannot be trained yet (question 2).

To run it on the real probes:

```
python -m src.selection --probes runs/probes_30g_L1000 --out runs/selection_30g_L1000_stop \
    --gradient-scores runs/probes_30g_L1000/force_gradient.json \
    --random-manifest experiments_30groups/random_lora_30g/mask_manifest.json \
                      experiments_30groups/random_lora_30g_fill/mask_manifest.json \
    --stop-random-manifest experiments_30groups/random_lora_30g_b14336/mask_manifest.json
```

The run takes as long as the reported one, because it repeats the enumeration at 171,520. Add
`--enumeration none` to skip that enumeration; the one at b\* still runs.

## 4. Options for unequal parameter counts

| Option | What is compared | Extra training runs (per seed) | Main risk |
| --- | --- | --- | --- |
| A. Equal budget only | All methods at 171,520, as in IDL; FA-JOINT-stop not reported | 0 | Hides that FA-JOINT's proxy gain comes from two groups, and that its 19-group set is unstable (1.4% of bootstrap resamples) |
| **B. Primary + budget-matched secondary (proposed)** | Primary table unchanged. Secondary: FA-JOINT-stop vs Force-Gradient, FA-Independent and Random, all at b\* | 5: R9 + A9 (also FA-Independent's set), R9 + A0, 3 Random masks | Post hoc; b\* was found on selector_dev; needs a `src.train` change |
| C. Accuracy vs parameters curve | Every method at several predeclared budgets (e.g. 14,336 / 43k / 86k / 171,520); validation H force MAE against parameter count | 6 to 9 per budget (3 selectors, 3 or 6 Random masks) | Many runs; the budgets would still be chosen after seeing this |
| D. FA-JOINT-stop replaces FA-JOINT | FA-JOINT-stop at its own count vs controls at 171,520 | 1 | Unequal comparison, and a post hoc swap of the primary method; not defensible |

With B, the report would show one comparison at each parameter count, and never compare methods
across counts. If both FA-JOINT runs are trained, the gap between the 14,336 and 171,520 FA-JOINT
runs also shows how much validation accuracy the extra 157,184 parameters buy. That is the
first point of option C, at no extra cost.

## 5. Concerns

1. **The proxy comparison is in-sample for FA-JOINT.** The greedy picks by J(selector_dev), the
   same quantity it is scored on. Rank 1 of 145 shows the greedy optimises J well. It does not show
   the set trains better. Random and Force-Gradient never see J.
2. **J is a linear proxy.** It combines 1000-update probe responses linearly, with a fit on 50
   frames. Training 171,520 parameters for 27,000 updates may beat 14,336 even where the proxy is
   flat. FA-JOINT-stop answers "the smallest set that captures the predicted gain", not "the best
   set at the budget".
3. **The rule is post hoc.** It was added after seeing the smoke selection path. No training or
   validation result had been seen. The Random@b\* masks were drawn after b\* was known; they
   depend on b\*, not on any probe response. The report has to say all of this.
4. **The proxy does not support complementarity.** At b\*, FA-Independent picks the same set. At
   171,520, FA-JOINT and FA-Independent differ by 0.0013 in J. If FA-JOINT-stop becomes a
   headline result, the comparison with FA-Independent is a tie by construction. That bears
   directly on the project's complementarity claim.
5. **b\* depends on the fit set.** It is 14,336 with 50 frames and 34,304 with 100 or 150 frames.
   The reported b\* uses `fit_sets[0]`, like every reported selection.
6. **Random@b\* masks are not all at b\*.** Two of the three hold 12,800 parameters, because two A
   groups leave no room for a third group. The maximal sets at 171,520 also vary in size. Each
   run's parameter count is reported.
7. **Small masks use the Full LoRA hyperparameters.** lr 1e-4 and 27,000 updates were not tuned
   for 14,336 parameters, and retuning only these runs would break pairing with the others.

## 6. Questions for Vincent

1. Option A, B or C? If B, is the secondary table enough, or do you also want the 171,520 vs
   14,336 FA-JOINT gap stated as an accuracy-vs-parameters point?
2. How should `src.train` accept the b\* controls? One choice is a `--budget` flag that must
   match the file's recorded budget, mirroring `src.random_masks`. Another is to accept files
   under `budget_matched/` only when their budget equals `summary.json` `budget_matched.params`.
3. Should the five extra runs use repeat seed 41 only, like the rest of `final_training`?
4. Should the `TIE_RTOL` fix to `positive_gain` go to main on its own, whatever we decide? No
   reported result uses `positive_gain`.
5. Should FA-JOINT-stop stay in the main `summary.json` and `bootstrap.json`, or should the stop
   variant write to its own output directory?
6. At b\* the population is only 145 sets. Are uniform masks enough, or should RandomFill masks
   be drawn at b\* as well?
