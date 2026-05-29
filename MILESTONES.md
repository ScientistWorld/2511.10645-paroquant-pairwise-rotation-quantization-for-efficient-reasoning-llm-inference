# Reproduction Milestones

**Current: core_claim**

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

### [2026-05-29 09:17] - core_claim
- CPU test job `87e63d81-a09` completed successfully after the inverse-rotation fix.
- ParoQuant achieved `relative_mse = 0.00133`, outperforming RTN (`0.05593`) and scaling-only (`0.02193`) on the packaged outlier-heavy linear-layer target.
- Constraint metrics were reported alongside the benefit metric: ParoQuant used 509 valid sparse rotation pairs and `full_rotation_param_ratio = 0.15799`, preserving the sparse-transform condition rather than using a dense full rotation.

## Stop Justification
- Reached `core_claim` on the packaged small-scale reproduction. Remaining work for higher milestones would require adding full LLM perplexity/accuracy targets and larger checkpoint downloads.
