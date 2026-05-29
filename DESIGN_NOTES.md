# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste errors, hardcoded method names, and wrong output paths.
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` for train/test leakage, method coupling, and whether scoring depends on method-produced artifacts.
- Checked `scoring/reference.json` for paper-agreement metric names and required metric fields.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split evaluator scripts.

## Changed

- Fixed a schema gap in `scoring/reference.json`: every nonzero metric now has `higher_is_better`, `coefficient`, and `description`.
- Removed the test evaluator's dependency on `scoring/scores_train.json`. The held-out slice now scores the methods present in its own method artifact, so test scoring is not coupled to a visible train-side score file.
- Added identical artifact configuration checks to both train and test evaluators for the benchmark-critical settings: 4-bit quantization, group size 64, and 128-by-128 linear target dimensions.
- Added an `artifact_config` marker to train/test score payloads so runner-side inspection can see which benchmark contract was scored without exposing extra method internals.

## Remaining Runtime Concerns

- The split still reads aggregate `metrics.json` artifacts rather than per-sample predictions or saved quantized outputs. This keeps test scoring lightweight, but a future runner should watch for methods that fabricate metrics instead of producing auditable artifacts.
- The default train/test split currently triangulates mainly by independent seed for `outlier_linear_g64`; there is not yet a separate hidden layer-wise counterpart. If the next runner iteration can afford it, generating a held-out layer-wise artifact with a different seed would strengthen shortcut detection for the sequential-calibration claim.
- The config contract intentionally checks only invariant benchmark settings, not training-step count or sample count. This avoids penalizing legitimate larger-scale runs, but runner-side review should still flag suspiciously tiny sample counts if they appear in artifacts.
