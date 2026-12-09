# FA-JOINT-Full and thirty-group Full LoRA results (AWS, seed 41)

These folders were produced on the AWS g7e instance (one RTX PRO 6000) by `scripts/run_fa_joint_full.sh` and `scripts/run_suite.sh`, following prereg addenda A4–A5 in `docs/PREREG_TIGHT_BUDGET.md`. Model checkpoints (`*.pt`) are not committed.

| Folder | What it holds |
|---|---|
| `full_lora_30g_s41/` | Full LoRA with all 30 groups (343,040 parameters), seed 41, 27,000 updates, plus U0. `final_adapters.pt` sha256 `0ce77616b154…` (recorded in `fa_joint_full_responses/manifest.json`). |
| `fa_joint_full_responses/` | Per-group responses of the trained Full LoRA model (`<group>_seed41/`), `u0.npz`, `full_response.npz`, the additivity check and the run log `fa_joint_full.log`. |
| `fa_joint_full_b10/`, `fa_joint_full_b25/` | FA-JOINT-Full selections at 10% (34,304) and 25% (85,760): masks, `summary.json` (includes `J_by_mask`), enumeration results and `enumeration.log`. |
| `final_30g_b10_fajf_s41/`, `final_30g_b25_fajf_s41/` | Final training (seed 41, 27,000 updates) of FA-JOINT-Full-H, FA-JOINT-Full and RandomFill_01–03, plus U0, at each budget. |

The other seed-41 runs at these budgets (FA-JOINT, Force-Gradient, FA-Independent, Random_01–03) were trained on Benny's machine: `results/tight_budget_seed41/`.

## Paths in the run files

`runs.txt` and `provenance.json` record the paths used on the instance. Map them as follows:

| On the instance | In the repository |
|---|---|
| `/home/ubuntu/uma-data/runs/fa_joint_full_b10/` | `experiments_30groups/fa_joint_full_b10/` |
| `/home/ubuntu/uma-data/runs/fa_joint_full_b25/` | `experiments_30groups/fa_joint_full_b25/` |
| `/home/ubuntu/uma-data/runs/fa_joint_full_responses/` | `experiments_30groups/fa_joint_full_responses/` |

## Not included

- Seed 42 (prereg A6) is still training. It will be added when both budgets finish.
- `experiments_30groups/sh_b10/` and `sh_b25/` (successive-halving pools) are not committed.
