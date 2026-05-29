# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste errors, hardcoded method names, and wrong output paths.
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` for train/test leakage, method coupling, and whether scoring depends on method-produced artifacts.
- Checked `scoring/reference.json` for paper-agreement metric names and required metric fields.
- Ran `bash -n` on both split evaluator scripts.
- Ran job `108efbc0-b48` with `scripts/run.sh`; it produced complete
  `scoring/scores_train.json` and `scoring/scores_test.json` files.

## Changed

- Fixed a schema gap in `scoring/reference.json`: every nonzero metric now has `higher_is_better`, `coefficient`, and `description`.
- Removed the test evaluator's dependency on `scoring/scores_train.json`.
- Replaced aggregate `metrics.json` copying in the split evaluators with
  checkpoint-based scoring on deterministic input slices. The train evaluator
  uses seed offset 20000 and the held-out evaluator uses seed offset 30000,
  while both load the same frozen checkpoint directories.
- Added identical artifact configuration checks to both train and test evaluators for the benchmark-critical settings: 4-bit quantization, group size 64, and 128-by-128 linear target dimensions.
- Added an `artifact_config` marker to train/test score payloads so runner-side inspection can see which benchmark contract was scored without exposing extra method internals.
- Updated `scripts/run.sh` to run only `evaluate_train.sh` and
  `evaluate_test.sh`, then verify that both score files cover every reference
  experiment, method set, and metric without nulls.

## Runtime Result

- The job completed with real numbers for all 3 experiments, 3 methods, and 6
  metrics per method on both train and test.
- Train/test relative-MSE gaps were small for the two linear experiments
  (within about 3% for all methods) and moderate for the layer-wise ParoQuant
  score (about +12% on test). This is not byte-identical and not a collapse.
- ParoQuant remains substantially better than RTN and scaling-only on
  reconstruction metrics while still carrying nonzero sparse-transform
  constraint costs.
- Input-independent constraint metrics such as `valid_pairs` and
  `full_rotation_param_ratio` are intentionally identical between train and
  test for a fixed checkpoint; they still differ across methods and constrain
  future improvements.
