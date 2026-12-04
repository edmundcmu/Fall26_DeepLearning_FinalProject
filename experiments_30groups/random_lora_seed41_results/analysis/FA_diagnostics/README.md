# FA and Random diagnostic plots (interim)

`adapter_group_selection.png` shows which 30-group adapter sites are enabled for each final run; blue is a binary mask, not an attention strength. FA and the five completed Random runs share the pinned checkpoint, commit, split and calibration; RandomFill_03 is still running.

`paired_force_errors.png` compares FA-JOINT and FA-Independent per-frame H or Cu force component MAE, on the same checkpoint_val frames. H is absent in 167 of 466 frames. Frame counts give equal weight to frames and therefore are not the same as global atom-component MAE.

`atom_force_error_examples.png` colors atoms by the norm of the difference between predicted and reference force. Frame 68 and frame 1497 were deliberately selected as the extremes of the per-frame H component-MAE difference between the two FA runs. These are illustrative, not representative. The figure is a top-view projection; atoms at different heights may overlap.

These plots are not attention maps: the UMA eSCN backbone uses message passing with MoE routing, and high error is not evidence of attention or causality. The validation set was also used to select checkpoints. Inference-time group ablation is being prepared to assess checkpoint-specific dependence; it does not replace retraining with a group removed.
