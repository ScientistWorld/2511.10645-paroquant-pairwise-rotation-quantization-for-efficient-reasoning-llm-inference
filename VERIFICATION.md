# Verification Report

## Initial Assessment
The workspace started at milestone `secondary_claims` with a working small-scale reproduction, scored outputs for three runnable targets, train/test scoring artifacts, and a passing validator. The milestone was justified, but several gym-facing documents and scoring details needed cleanup before the workspace was ready for future scientist agents.

## Issues Found
- Critical: Method-agnostic documentation leaked method and baseline details in `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and `scoring/TARGETS.md`.
- Critical: `scoring/reference.json` gave a nonzero coefficient to a hardware-dependent speedup metric and weighted all experiments equally, which overemphasized unreproduced reference-only paper tables.
- Minor: The top-level evaluator only copied a fixed set of known method names from method artifacts, so a future method with a different identifier would not be scored automatically.
- Minor: The runnable synthetic reference anchors were not clearly marked as scaled gym targets rather than paper-reported numbers.
- Residual limitation: The hidden train/test evaluators are calibrated to the packaged checkpoint artifact format. The public evaluator is method-name agnostic and artifact-based, but future agents should keep the same output schema.

## Fixes Applied
- Rewrote strict method-agnostic documents to describe the problem, targets, and evaluation at a high level without exposing architecture, algorithm steps, or implementation details.
- Adjusted experiment weights so the primary runnable target dominates after renormalization, while full-model paper tables remain low-weight reference-only context.
- Set the paper-reported decoding speedup coefficient to `0.0` because wall-clock throughput is hardware-dependent and should not score this gym.
- Generalized `eval/evaluate_paroquant.py` to enumerate all methods present in the method artifact instead of hardcoding method names.
- Added explicit notes to synthetic experiments in `scoring/reference.json` explaining that their values are runnable gym anchors, not paper-reported results.
- Re-ran validation after restoring all three scored targets in `scoring/scores.json`.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can compare against the packaged method and baselines, and from-scratch agents can use the method-agnostic problem, data, and evaluation interface without seeing the paper method. The key limitation is that the runnable benchmark is a small-scale synthetic proxy; the full Qwen3-1.7B perplexity and reasoning tables remain reference-only.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: Small-scale synthetic targets only; full LLM paper tables are not reproduced.
