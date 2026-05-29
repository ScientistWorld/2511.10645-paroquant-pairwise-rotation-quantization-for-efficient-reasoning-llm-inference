# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-29 08:18] - none
- Started reproduction work for ParoQuant.
- Identified the core W4A16 post-training quantization method: channel-wise scaling, sparse independent Givens rotations, group-wise quantization, and QAT-style refinement.

### [2026-05-29 08:39] - method_runs
- Implemented and packaged the ParoQuant transform on a compact outlier-heavy linear-layer benchmark.
- CPU compute jobs completed end-to-end with method artifacts and evaluator output.

### [2026-05-29 08:46] - core_claim
- Corrected the inverse activation transform and reran the packaged target.
- ParoQuant reduced relative output MSE from RTN `0.0559` and scaling-only `0.0219` to `0.00133`, while using sparse pairwise rotations with `full_rotation_param_ratio` `0.158`.

### [2026-05-29 08:52] - core_claim
- Continuation audit found the existing implementation faithful to the paper's actual computation rather than a surrogate.
- Added a second independent-seed target and appendable evaluation so the next submitted job can test whether the core effect generalizes beyond one sampled setting.

## Stop Justification
- Completed at milestone `core_claim`. The packaged environment demonstrates the central claim on the runnable target: optimized scaled pairwise rotations improve 4-bit quantization fidelity over RTN and scaling-only baselines while reporting sparse-transform constraints.
