# Standard training procedure

Every final training run in this project is started the same way: list the runs in a runs file,
then start `scripts/run_suite.sh` on the shared GPU host. The runner keeps the routine of the Full
and Random LoRA runs (`experiments/random_lora/scripts/run_random_suite.sh`):

- one runner trains, then evaluates, each run in turn;
- each step writes its own console log, ending with the exit code;
- marker files record finished steps, and `status.txt` shows where the suite is;
- an interrupted run resumes from its `latest_state.pt` when you start the same command again.

The training loop itself is `python -m src.train`. It is the same loop as the old
`train_*_2250.py` scripts: same data order, optimizer, objective and checkpoint selection. The
equivalence is checked by `tests/test_train.py`. Every setting comes from the protocol config
(`final_training`, the same in every protocol config). The default experiment, used whenever no
config is named, is `configs/adapter_selection_30g_L1000.yaml`: thirty groups, 1000-update probes,
Eq. 5 coefficients a ≤ 10. The six-group runs (Full / Random LoRA so far, v1 and v2 selection)
used `configs/adapter_selection.yaml`. A runs file only says which adapter groups each run trains.

## 1. Once per GPU host

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uma                       # or: conda env create -f environment.yml
git clone <repository URL> ~/uma-project
ls /home/ubuntu/uma_cuh_baseline/checkpoints/checkpoints/uma-m-1p1.pt   # the pinned UMA-M checkpoint
```

The Cu/H data are in the repository (`experiments/uma_cuh_baseline/data/prepared_full`), so nothing
else needs to be copied. If the checkpoint is somewhere else, set `export UMA_CHECKPOINT=<path>`
before starting the runner. `src.train` refuses any file whose sha256 differs from the locked
checkpoint.

## 2. Pin the code for one suite

```bash
cd ~/uma-project
git fetch origin && git checkout --detach origin/main
git rev-parse HEAD                       # recorded automatically in every provenance.json
```

Keep this checkout unchanged until the suite has finished. A run started under one version of
`src/train.py` refuses to resume under another.

## 3. Write the runs file

One run per line: a name, then the `src.train` arguments that choose the adapter groups.
`configs/final_runs.txt` is the template:

```
# name          groups
Full_LoRA       --groups all
Random_01       --mask experiments_30groups/random_lora_30g/Random_01.json
FA-JOINT        --mask runs/selection/FA-JOINT.json
FA-JOINT_s42    --mask runs/selection/FA-JOINT.json --seed 42
```

- `--groups all`: Full LoRA (all thirty groups under the default config). `--groups R0 A9` also
  works, for checks only.
- `--mask <dir>/Random_0k.json` (or `RandomFill_0k.json`): a thirty-group Random mask written by
  `python -m src.random_masks` (section 7).
- `--mask experiments/random_lora/mask_manifest.json --run random_0k`: six-group Random LoRA mask
  k, in a suite started with `SELECTION_CONFIG=configs/adapter_selection.yaml`. The manifest is
  verified against the locked sampling seed and budget.
- `--mask runs/selection/<method>.json`: a mask chosen by `src.selection` (FA-JOINT,
  FA-Independent, Force-Gradient, Random_0k). Its budget and parameter count are verified.
- `--budget 17152`, with `--mask`: the mask was selected under another parameter budget than
  config `selection.parameter_budget` (the tighter-budget runs; of the 343,040 adapter
  parameters, 5% is 17,152, 10% 34,304, 25% 85,760). Give the same count to `src.selection
  --budget` and `src.random_masks --budget`. The mask file must record exactly this budget, and
  its groups must fit in it. Put each budget in its own suite directory.
- `--seed 42`: a repeat with another training seed. The locked protocol has one seed (41), so add
  repeats for every method or for none.

Relative paths are from the repository root. Comments must be whole lines. Do not put lr, update
counts or any other setting in the runs file: protocol changes go into the protocol config
through a reviewed commit, and then apply to every method.

## 4. Start, watch, resume

```bash
cd ~/uma-project
nohup bash scripts/run_suite.sh runs/final_s41 configs/final_runs.txt > /dev/null 2>&1 &

cat runs/final_s41/status.txt                         # RUNNING=FA-JOINT, FAILED=..., SUITE_COMPLETE
tail -f runs/final_s41/FA-JOINT/training_console.log  # "Update 2500/27000 | loss ... | ETA ... h"
grep Validation runs/final_s41/FA-JOINT/training_console.log
```

One 27,000-update run took about 0.28 s per update on the host, plus the checkpoint_val passes:
roughly 2–2.5 hours per run. The suite first evaluates U0 once (`runs/final_s41/U0/`), so every
suite carries its own reference.

- **Interrupted** (instance stopped, crash, session closed): start the same command again.
  Finished runs and evaluations are skipped, and the interrupted run continues from its last state
  (saved every 50 updates).
- **Failed**: `status.txt` says `FAILED=<run>:<train|evaluation>:<exit code>`. The reason is at the
  end of that run's console log. Fix it, then start the same command again.
- **More runs later** (e.g. after selection finished): append lines to the runs file and start the
  same command again. Changing or removing existing lines is refused. For that, use a new suite
  directory.
- **Another protocol config** (e.g. the six-group `configs/adapter_selection.yaml`, to retrain a
  six-group run): set it for the whole suite, never in a run line:
  `SELECTION_CONFIG=configs/adapter_selection.yaml nohup bash scripts/run_suite.sh ...`.
  Without it a suite uses the default thirty-group config. Every `src.train` and `src.evaluate`
  call of the suite then uses it. The suite records it in `config.txt` and refuses to continue
  under another config, so set the same variable when you resume. A suite started before
  `config.txt` existed keeps the six-group config it was started with. Thirty-group Random masks
  come from `python -m src.random_masks`, uniform
  (`Random_0k.json`) or with `--method random_order_fill` (`RandomFill_0k.json`), one file per
  mask, used as `--mask <file>`; `src.selection --random-manifest` scores both kinds. The
  Random sampler inside `src.selection` lists every subset, which thirty groups do not allow.

## 5. What a run leaves behind

```
runs/final_s41/
  status.txt  runs.txt
  U0/eval_checkpoint_val/metrics.json
  FA-JOINT/
    provenance.json          groups, mask file + sha256, seed, input sha256s, git commit per invocation
    training.jsonl           one row per update: step, train_loss, grad_norm, source_index, val_loss
    training_console.log     progress, validation lines, TRAIN_EXIT_CODE=
    best_adapters.pt         lowest checkpoint_val objective (metadata: step, val_loss, seed)
    final_adapters.pt  latest_state.pt  training_summary.json
    eval_checkpoint_val/     metrics.json, checkpoint_val_predictions.npz
    evaluation_console.log   EVALUATION_EXIT_CODE=
    training_complete.txt  evaluation_complete.txt
```

`metrics.json` uses the U0 baseline's metric (`experiments/uma_cuh_baseline/scripts/common.py`):
H / Cu / all force-component MAE and RMSE, raw energy MAE, energy MAE after the U0 train offsets,
and `normalized_objective`, the mean training objective. All of these are computed on the 466
checkpoint_val frames.

## 6. Analyse the suite

```bash
python -m src.analysis suite runs/final_s41 --out runs/final_s41/analysis --full --random
```

This compares every evaluated run of the suite with U0, and with the finished Full LoRA run and the
five Random LoRA runs (`--full`, `--random`). It writes the same files as the Random LoRA analysis:
- `01_validation_curves.png`: checkpoint_val objective per half epoch
- `02_metric_comparison.png`: aligned energy, H and Cu force MAE per run
- `03_residual_distributions.png` and `04_energy_parity.png`
- `per_configuration.csv`: per-frame residuals of every run
- `run_metrics.csv`, `summary.json` and `ANALYSIS.md`: one row per run with its groups, parameter
  count, best step and scores

It also prints the table. Several suites can be analysed together
(`python -m src.analysis suite runs/final_s41 runs/final_s42 --out ...`). A suite that retrained
Full LoRA (a `Full_LoRA` line) uses that run instead of `--full`.

To share results, copy everything except the `.pt` files into `experiments/<suite name>/` on a
branch and open a pull request, as was done for `experiments/full_lora` and
`experiments/random_lora`. Weights stay on the host or go in a release asset.

## 7. Before the selector runs: probes and selection

The FA-JOINT / FA-Independent / Force-Gradient lines need `runs/selection/<method>.json`:

With the default (thirty-group) config:

```bash
python -m src.probes --checkpoint <uma-m-1p1.pt> --out runs/probes --seeds 41 --u0-only
python -m src.random_masks --costs runs/probes/manifest.json --out experiments_30groups/random_lora_30g
python -m src.random_masks --costs runs/probes/manifest.json --out experiments_30groups/random_lora_30g_fill \
    --method random_order_fill      # commit both mask directories before any probe response is seen
python -m src.probes --checkpoint <uma-m-1p1.pt> --out runs/probes --seeds 41 --force-gradient
python -m src.selection --probes runs/probes --out runs/selection --seeds 41 \
    --gradient-scores runs/probes/force_gradient.json \
    --random-manifest experiments_30groups/random_lora_30g/mask_manifest.json \
                      experiments_30groups/random_lora_30g_fill/mask_manifest.json
```

Probe seed 42 (the stability check) can follow later into the same `--out`; until then pass
`--seeds 41` to `src.selection`, which loads every probe it needs before writing anything. It also
refuses probes run under another protocol config. Both refuse to overwrite their output; probes
skip finished (group, seed) pairs when rerun. The six-group protocols need
`--config configs/adapter_selection.yaml` (v1) or `configs/adapter_selection_v2_L1000.yaml`, and
take the six-group Random manifest `experiments/random_lora/mask_manifest.json`.

The diagnostic `enumeration.json` ranks each method among the possible group sets. Six groups:
every feasible set, in seconds. Thirty groups: the 75,988,930 inclusion-maximal sets only, in
`--workers` processes (default: every CPU), several CPU-hours and 0.7 GB per enumeration.
`--enumeration auto` (default) enumerates for the reported selection only with thirty groups,
everything with six; `all` also enumerates for the two upper-bound sensitivity fits (three
enumerations), `reported` only the first, `none` skips it.

## 8. Rules

- checkpoint_val is the only evaluation set for training decisions. The test set is sealed:
  `src.evaluate --dataset test` also needs `--unlock-test` and the frozen selection record, after
  every choice is fixed.
- Never delete or reuse a finished run directory. A new attempt is a new suite directory.
- One suite runs from one commit (step 2).

## From the old scripts

| Before | Now |
|---|---|
| copy of the code in `~/uma_full_2250_run` | the repository at a pinned commit |
| `train_full_2250.py`, `train_random_2250.py` | `python -m src.train` (called by the runner) |
| `evaluate_checkpoint_val.py`, `evaluate_random_2250.py` | `python -m src.evaluate` (called by the runner) |
| `RANDOM_RUN_DIR`, per-run `config.yaml` | one line in the runs file |
| `run_random_suite.sh` | `scripts/run_suite.sh <suite> <runs file>` |
| `analyze_random_suite.py`, `analyze_full_lora.py` | `python -m src.analysis suite` (step 6) |
| `checkpoint_val_metrics.json` | `<run>/eval_checkpoint_val/metrics.json` |
| `<name>_checkpoint_val_predictions.npz` | `<run>/eval_checkpoint_val/checkpoint_val_predictions.npz` |
| `training.jsonl`, `latest_state.pt`, `best_adapters.pt`, `provenance.json` | same names, same place |

The old training and evaluation scripts are in commit b03b57a (e.g.
`git show b03b57a:RandomLoRA/full_2250_five_masks/scripts/train_random_2250.py`), the old analysis
scripts in commit a6c1fc9. `src/analysis` still regenerates every analysis committed under
`experiments/` from the stored predictions and logs. To check this:

```bash
python -m src.analysis reproduce --out /tmp/analysis_check
```

Text outputs come out identical (U0 test-family numbers to the last digit's rounding). Figures
are compared pixel by pixel when matplotlib 3.10.0, the version that drew them, is installed.
