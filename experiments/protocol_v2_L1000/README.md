# Protocol v2: 1,000-update probes

This experiment used commit `293843b` and `configs/adapter_selection_v2_L1000.yaml` on one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU. It ran all six groups for seeds 41 and 42, 1,000 updates each, followed by the Force-Gradient control and the selection command specified in the config. The 12 probe and selection unit tests comprised 18 passing tests.

The checkpoint SHA-256 matched the value pinned in the config. The 12 probe records report 1,000 steps and finite mean training losses; the saved U0 and 12 response arrays were checked for finite numeric values. Selection fits on `probe_pool` and scores on `selector_dev`; no checkpoint-validation or test data were used for model selection.

## Result

The predeclared L1000 criterion did not pass: all six seed-41 singleton coefficients equal 1.0, exceeding the 0.9 bound. FA-JOINT, FA-Independent and Force-Gradient each selected R_early, R_late, A_early and A_late (143,360 parameters; selector-development J = 0.26320678634509237). These are proxy scores, not final model accuracy or a held-out test result. The config prescribes evaluating L2000 next; it was not run in this experiment.

The complete local archive includes adapter weights; per repository policy, `.pt` files are excluded from this directory. See `probes_v2_L1000/manifest.json`, `selection_v2_L1000/summary.json`, and the per-group records for provenance and details.
