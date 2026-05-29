# Progress

## What Works

- Paper analysis completed for the main W4A16 ParoQuant method.
- `method/paroquant.py` implements Algorithm A1 independent pair selection, channel-wise scaling, independent Givens rotations, group-wise 4-bit fake quantization, inverse activation transform, stage-1 transform optimization, and stage-2 weight/quantizer refinement.
- Continuation audit confirmed the implementation is identifiable as ParoQuant rather than a surrogate: the paper's transform, group-wise quantizer, inverse activation path, sparse independent pair structure, and two-stage optimization are present.
- `eval/evaluate_paroquant.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- `scripts/reproduce.sh` runs the method and evaluator end to end.
- `scoring/reference.json` now includes real paper-reported reference-only entries
  for Qwen3-1.7B perplexity/efficiency and Table 2 reasoning average, while the
  runnable synthetic targets remain explicitly marked as scaled gym targets.
- CPU test jobs `dfe42d07-f4e` and `87e63d81-a09` completed successfully with the packaged container and wrote checkpoints plus `scoring/scores.json`.
- Evaluation now supports appending multiple experiment artifacts into one `scores.json`, enabling a second independent-seed target for `core_claim_plus`.
- Synthetic benchmark generation has been moved into `data/` so future methods can reuse the same problem setup without importing from `method/`.
- A compact two-layer `outlier_decoder_layerwise` target has been added to exercise the paper's layer-wise compensation protocol on outputs from already-quantized preceding layers.
- Continuation audit on 2026-05-29 confirmed syntax, reference validation, import separation, and artifact-based evaluation all pass.
- Job `6531b54a-1fe` exposed a direct-script import bug in the container: `python method/paroquant.py` could not import the sibling `data/` package under Apptainer's clean environment. The method entrypoint now adds the workspace root to `sys.path` when run as a script.
- CPU test job `1663de8a-105` completed successfully after the import fix and regenerated `scoring/scores.json` with all three declared targets.

## Results

Job `dfe42d07-f4e` completed with:

- RTN `relative_mse`: 0.0559
- Scaling-only `relative_mse`: 0.0220
- ParoQuant `relative_mse`: 0.0233

This verifies `method_runs` but not `core_claim`, because ParoQuant did not yet beat the scaling-only baseline. The likely cause was an inverse-rotation sign bug in the activation transform; that has been fixed for the next run.

Job `87e63d81-a09` completed after the fix with:

- RTN `relative_mse`: 0.0559
- Scaling-only `relative_mse`: 0.0219
- ParoQuant `relative_mse`: 0.00133
- ParoQuant `output_snr_db`: 28.76
- ParoQuant `full_rotation_param_ratio`: 0.158
- ParoQuant `valid_pairs`: 509

This supports the core claim on the packaged target: the paper's sparse scaled
pairwise rotation transform substantially reduces 4-bit quantization output
error compared with RTN and scaling-only baselines while reporting sparse
transform overhead constraints.

Job `79607e42-d2d` completed the expanded two-setting run:

- `outlier_linear_g64`: reproduced the prior result with ParoQuant `relative_mse` `0.00133` versus RTN `0.0559` and scaling-only `0.0219`.
- `outlier_linear_g64_seed1`: ParoQuant `relative_mse` `0.00160` versus RTN `0.0642` and scaling-only `0.0281`.
- Both ParoQuant runs report `full_rotation_param_ratio` about `0.158` and valid pair counts around `510`, preserving the sparse-transform constraint.

This supports `core_claim_plus`: the core ParoQuant effect holds on an additional independent setting beyond the minimum target. A follow-up job is prepared to add the layer-wise target to `scores.json`.

Continuation audit found that the workspace already declares the layer-wise target
in `reference.json`, `TARGETS.md`, and `EXPERIMENTS.md`, but the current
`scores.json` only contains the two single-layer targets. The next submitted CPU
test job reruns `scripts/run.sh` to regenerate `scores.json` with all three
declared targets.

Job `6531b54a-1fe` failed before training started with `ModuleNotFoundError:
No module named 'data'`. No new scores or checkpoints were produced. The import
path fix is committed and the same scoring job is being resubmitted.

Job `1663de8a-105` completed the full packaged run:

- `outlier_linear_g64`: ParoQuant `relative_mse` `0.00145` versus RTN `0.05633` and scaling-only `0.02166`.
- `outlier_linear_g64_seed1`: ParoQuant `relative_mse` `0.00143` versus RTN `0.06421` and scaling-only `0.02848`.
- `outlier_decoder_layerwise`: ParoQuant `relative_mse` `0.00122` versus RTN `0.13760` and scaling-only `0.03494`.
- The layer-wise ParoQuant run reports `output_snr_db` `29.14`, `full_rotation_param_ratio` `0.158`, and `valid_pairs` `1017`, preserving the sparse-transform constraint while exercising the sequential layer-wise compensation protocol.

This supports `secondary_claims`: in addition to two independent single-layer
targets, the reproduction now validates the paper's layer-wise compensation
claim on a compact two-layer synthetic decoder stack.

## Remaining

- Future expansion should add a real small LLM perplexity target using a cached open checkpoint and held-out language-model data.
- Higher milestones should reproduce the paper's C4/WikiText2 perplexity tables and reasoning-task accuracy on at least one open checkpoint.
- A CPU test job is being submitted to verify that the updated reference-only
  paper targets do not break the artifact-based train/test scoring split.

## Issues

- The login-node Python environment does not have Torch, so local runtime smoke testing is limited to syntax validation.
- First completed run showed ParoQuant worse than scaling-only, prompting a correction to inverse transform implementation.
- The corrected run resolved the regression and supports `core_claim`.
- Compute job `6531b54a-1fe` failed before running experiments because the direct method script did not include the workspace root on `sys.path`; fixed in `method/paroquant.py`.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The first runnable target uses a compact synthetic outlier-heavy linear layer instead of full LLM checkpoints and WikiText2/C4 perplexity. This preserves the paper's core computation while keeping the first validation job small.
- The reference numbers for `outlier_linear_g64` are target-pattern values for this gym target, not paper table values. Paper table targets remain documented in the briefing/scoring notes for future expansion.
