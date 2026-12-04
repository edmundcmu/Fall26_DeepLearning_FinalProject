# Checkpoint-validation comparison

466 checkpoint_val frames; each run's best checkpoint (lowest checkpoint_val objective). The same frames selected the checkpoints, so these are not test estimates.

| Run | Groups | Parameters | Best step | Normalized objective | Aligned energy MAE (eV/config.) | Raw energy MAE (eV/config.) | H force MAE (eV/Å) | Cu force MAE (eV/Å) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| U0 | | | | 0.88011 | 0.52661 | 1.39939 | 0.0371871 | 0.0195375 |
| Full LoRA | | | | 0.0240363 | 0.09529 | 1.52 | 0.00833772 | 0.00405184 |
| FA-JOINT | R0,R1,R2,R3,R8,R9,S4,S5,S9,A0,A1,A2,A3,A4,A5,A6,A7,A8,A9 | 171520 | 27000 | 0.0325885 | 0.118121 | 1.50738 | 0.00841102 | 0.00494039 |
| FA-Independent | R0,R1,R2,R3,R4,R5,R6,R7,R8,R9,S4,A0,A1,A2,A3,A4,A5,A6,A7,A8,A9 | 163328 | 27000 | 0.0216176 | 0.086045 | 1.52878 | 0.00859228 | 0.00421419 |
| Force-Gradient | R1,R2,R3,R4,R5,R6,R7,R8,R9,S7,S9,A0,A1,A2,A3,A5,A6,A7,A8,A9 | 168960 | 27000 | 0.0228367 | 0.0910701 | 1.5239 | 0.00859662 | 0.00418554 |
| random_01 | R_early,S_late,A_early | 171520 | 27000 | 0.0332927 | 0.129908 | 1.5064 | 0.00813639 | 0.00442584 |
| random_02 | S_late,A_early,A_late | 163840 | 27000 | 0.0319177 | 0.127795 | 1.50324 | 0.00789823 | 0.00436228 |
| random_03 | R_late,S_early,A_early | 171520 | 22500 | 0.0217234 | 0.0863885 | 1.52847 | 0.00864922 | 0.00405625 |
| random_04 | R_early,S_early,A_early | 171520 | 22500 | 0.0259051 | 0.101605 | 1.51952 | 0.00874888 | 0.00415147 |
| random_05 | R_late,S_early,A_late | 171520 | 22500 | 0.0220525 | 0.088032 | 1.52685 | 0.00858749 | 0.00406874 |
