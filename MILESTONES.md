# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Not stopping; next job expands the packaged target set.
