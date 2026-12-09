# 25% budget, seed 42

Six runs completed training and checkpoint validation on 466 structures; no test evaluation. Models use frozen UMA U0, 2,250 training frames, 27,000 updates and a maximum of 85,760 adapter parameters. Training commit: `32dc7c2acff18400a4b9c9dc00e8311b1d86558f`. See CSV for per-mask actual parameter counts and errors. Best checkpoints were chosen on this same validation set, so comparisons may be optimistic and are not independent test results.

The archive includes adapter weights, resume state, training logs, metrics and provenance. Its SHA-256 is `4330c19e505a9b4500cedcda905e3a8f883859811bc789ae3ed825c224a01246`. Configuration records `repeat_seeds: [41]`, but each run explicitly uses seed 42, confirmed by run provenance and adapter metadata.
