# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-29 08:45] - none
- Read the ParoQuant paper and identified the core algorithm: scaled pairwise rotation, Algorithm A1 independent pair selection, group-wise INT4 quantization, layer-wise transform optimization, and QAT-like quantizer refinement.
- Implemented a runnable small-scale ParoQuant reproduction target, but no scheduled job has completed yet, so no milestone above `none` is claimed.

### [2026-05-29 09:04] - method_runs
- CPU test job `dfe42d07-f4e` completed successfully and produced `scoring/scores.json`.
- The implemented ParoQuant pipeline ran end to end, but the proposed method was slightly worse than the scaling-only baseline on relative MSE, so `core_claim` is not yet claimed.
- Fixed the inverse activation rotation sign and transform constraint accounting for the next run.

## Stop Justification
- Not stopped.
