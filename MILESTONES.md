# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-05-29 00:00] - core_claim_plus
- Reproduced the scaled pairwise rotation benefit on two independent synthetic
  outlier-linear settings.
- Prepared an additional layer-wise compensation target for the next job.

### [2026-05-29 08:59] - core_claim_plus
- Continuation audit restored `core_claim_plus` based on the two completed
  independent single-layer runs and confirmed the method/eval separation checks.
- Found that the declared layer-wise target is not yet present in `scores.json`;
  submitting the prepared CPU job to regenerate all scores.

### [2026-05-29 09:06] - core_claim_plus
- Job `6531b54a-1fe` failed before experiments due to a direct-script import
  path issue for the sibling `data/` package.
- Patched `method/paroquant.py` so direct execution inside the clean container
  can import workspace packages, then resubmitting the same scoring job.

### [2026-05-29 09:18] - secondary_claims
- Job `1663de8a-105` completed `scripts/run.sh` successfully and validation
  passed with all three declared scored targets.
- Reproduced the layer-wise compensation target: ParoQuant reached `0.00122`
  relative MSE versus RTN `0.13760` and scaling-only `0.03494`, while keeping
  sparse rotation overhead near `0.158` of full rotations.

### [2026-05-29 09:31] - secondary_claims
- Added paper-reported reference-only entries for Qwen3-1.7B perplexity,
  decoding speedup, and Table 2 average reasoning accuracy.
- Updated `scripts/run.sh` so runnable synthetic train/test scoring is checked
  against the experiments it actually evaluates, without requiring fabricated
  scores for unreproduced full-LLM paper tables.

### [2026-05-29 09:47] - secondary_claims
- Final verification cleaned method-agnostic documentation and scoring weights.
- Confirmed the runnable evaluator scores all three synthetic targets and kept
  the milestone at `secondary_claims`.

### [2026-12-01 00:30] - secondary_claims
- Final hardening (iteration 11): gym rebuilt on Qwen3-0.6B-Base W4 g128 with the paper's
  ParoQuant as reference; hidden test moved to 32+32 seeded windows of non-public-split
  WikiText/C4 text (calibrate-on-test shortcut −0.053 → +0.010); every directory scored;
  failures get worst values; rotation cost reported, not scored.
- Hidden-test reference: WikiText log-PPL 2.6973, C4 3.1404 (FP 2.6664 / 3.1094, RTN
  2.9129 / 3.3508, scaling-only 2.7119 / 3.1546). Honest better variants beat it by
  0.007-0.014 (about 7 paired SE); all weaker variants and shortcuts rank below or tie.
  Details in HARDENING.md.

## Stop Justification
- Completed at milestone `secondary_claims`.
