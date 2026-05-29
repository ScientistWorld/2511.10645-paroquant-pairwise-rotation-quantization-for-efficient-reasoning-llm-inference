# Progress

## What Works

- Paper analysis completed for the main W4A16 ParoQuant method.
- `method/paroquant.py` implements Algorithm A1 independent pair selection, channel-wise scaling, independent Givens rotations, group-wise 4-bit fake quantization, inverse activation transform, stage-1 transform optimization, and stage-2 weight/quantizer refinement.
- `eval/evaluate_paroquant.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- `scripts/reproduce.sh` runs the method and evaluator end to end.

## Results

No scheduled job has completed yet. Local smoke execution was not run because Torch is not installed on the login node; the submitted container job will install dependencies through `environment/setup.sh` and execute the pipeline.

## Remaining

- Run the scheduled smoke job and inspect `scoring/scores.json`.
- If the small-scale target supports the transform-error claim, update the milestone to `core_claim`.
- Future expansion should add a real small LLM perplexity target using a cached open checkpoint and held-out language-model data.

## Issues

- The login-node Python environment does not have Torch, so local runtime smoke testing is limited to syntax validation.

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
