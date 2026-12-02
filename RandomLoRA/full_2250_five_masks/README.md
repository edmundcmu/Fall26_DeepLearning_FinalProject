# Random LoRA: 2,250 training frames, five masks

Status: training in progress; results have not yet been added.

The suite uses the same pretrained U0 checkpoint, training frames, 466-frame checkpoint validation split, calibration and training settings as the Full LoRA full-data run. Each mask starts from fresh adapters; all use training seed 41, batch size 1, 27,000 updates and validation every 1,125 updates. No test split is used.

`mask_manifest.json` records the predeclared selections. Python `random.Random(20261202).sample` selected five distinct indices without replacement from the 11 inclusion-maximal subsets under the 171,520-parameter budget. `candidate_population.json` records that population in enumeration order. The 163,840-parameter mask uses less than the budget because of discrete group sizes. This without-replacement protocol differs from the earlier preliminary with-replacement runs.

The accompanying source is the run configuration and experiment implementation. Results and analysis will be added after all five evaluations have completed.
