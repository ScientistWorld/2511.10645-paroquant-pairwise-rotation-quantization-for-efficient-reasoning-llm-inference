# Overview

- **Paper ID:** 2511.10645
- **Title:** ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference
- **Domain:** LLM post-training quantization
- **TL;DR:** ParoQuant improves 4-bit weight-only LLM quantization by making weights more quantization-friendly with a lightweight learned transform that keeps inference overhead close to fast linear-quantization baselines.

## Short Summary

The paper targets post-training quantization for large language models, with emphasis on reasoning models where quantization error can accumulate across long generated chains. Existing efficient weight-only methods such as AWQ are fast but can lose accuracy, while stronger rotation or vector-quantization methods often add substantial inference overhead. ParoQuant introduces a scaled pairwise rotation transform for each quantization group, optimizes it layer by layer, then quantizes transformed weights with 4-bit block-wise linear quantization. The reported result is a better accuracy and perplexity tradeoff: near-QTIP quality, stronger reasoning accuracy than AWQ, and only about 10% decoding-throughput overhead relative to AWQ.

## Key Results

- Under W4A16 linear quantization with group size 128, ParoQuant reports lower WikiText2 and C4 perplexity than AWQ across the main model set in Table 1.
- On reasoning tasks, ParoQuant reports an average 61.9% accuracy versus 59.5% for AWQ and 61.0% for QTIP in Table 2.
- On RTX A6000 decoding, ParoQuant reports about 2.2x geometric mean speedup over FP16, compared with 2.4x for AWQ and 1.7x for QTIP in Table 1.

---

# Problem Definition

## Research Question

Can a post-training quantization method compress pretrained LLM weights to low-bit representations while preserving model quality and keeping decoding overhead small? The central challenge is that weight outliers widen the quantization range within each group, increasing error. This is especially damaging for reasoning models and long generation because small per-step errors can accumulate across many decoded tokens.

## Why It Matters

High-quality low-bit quantization reduces memory footprint and improves inference throughput. A useful solution must not merely improve accuracy by adding an expensive preprocessing or online transform, because that would erase the practical efficiency benefit of quantization.

## Success Criteria

A successful method should:

- reduce 4-bit weight-only quantization degradation on perplexity and downstream accuracy relative to fast linear PTQ baselines;
- keep the quantized model substantially faster than FP16 decoding;
- introduce only lightweight transform state and runtime overhead;
- preserve a fair comparison setup: same pretrained model, same bit width, same quantization grouping, same calibration/evaluation data, and no evaluation-data tuning.

---

# Paper's Method

## Key Contribution

ParoQuant is a post-training quantization method for LLMs that applies a learned scaled pairwise rotation transform before 4-bit block-wise linear weight quantization. Its key contribution is the transform design: combine per-channel scaling with multiple independent Givens-rotation layers inside each quantization group, so outliers are reduced while the inverse transform remains cheap to apply to activations at inference time.

## Approach

For a linear layer, the paper uses the equivalence:

`Y = XW + b = (X T^-1)(T W) + b`

It quantizes `T W` rather than `W`, then applies `T^-1` to activations during inference. The transform `T` is built per input-channel group, matching the block-wise quantization group. In the main setup, each group has size 128.

The transform contains:

- channel-wise scaling factors initialized to 1;
- `K` independent rotation stages, with the paper's main setting using `K = 8`;
- up to 64 non-overlapping channel pairs per rotation stage for a 128-channel group;
- one learned angle per selected pair.

Each pair is a Givens rotation over two channels. Within a rotation stage, pairs are independent: a channel appears in at most one pair. This makes the rotations commutative within the stage and parallelizable across pairs. The paper selects pair sets by shuffling all within-group channel pairs, greedily adding still-available non-overlapping pairs to each rotation, and skipping pairs already used by earlier rotations.

Optimization is layer-wise and uses calibration activations. For each decoder layer, the original FP16 layer output is the training target, while the input to the candidate quantized layer comes from the already quantized preceding layers. The paper uses two stages:

1. optimize rotation angles and channel-wise scaling to minimize layer output error;
2. fine-tune weights plus linear quantizer scales and zero points to further reduce the same output error.

The main W4A16 setup uses block-wise 4-bit linear quantization with group size 128, 2048 calibration samples drawn evenly from WikiText2, C4, and RedPajama, 64 Pile validation samples for parameter selection, sequence length 2048, AdamW, SmoothL1 loss, and 10 epochs per optimization stage.

## Main Claims

- **Primary claim:** For 4-bit weight-only LLM quantization, the scaled pairwise rotation transform reduces quantization degradation compared with efficient linear PTQ baselines, especially for reasoning models.
- **Constraint claim:** The transform remains inference-efficient because the rotation structure is sparse, group-local, and pair-independent; reported decoding overhead is under about 10% relative to AWQ while staying much faster than FP16.
- **Secondary claim:** The same transform idea can be extended to W4A4 quantization, where preliminary results are competitive with methods designed for weight-activation quantization.

---

# Evaluation

## Metrics

Use benefit metrics that measure model quality after quantization and constraint metrics that measure whether the method preserves the intended efficiency regime.

- **Perplexity:** WikiText2 and C4 perplexity on the held-out test setting. Lower is better.
- **Local quantization error:** layer or linear-module output error between the original FP16 module and the quantized module under the same calibration/evaluation activations. Lower is better.
- **Resource overhead:** machine-independent metadata such as transform parameter count, auxiliary state size, or extra operations required during inference. Lower is better.
- **Deployment constraint checks:** submitted low-bit models should preserve the intended quantization setting and should not rely on hidden high-precision escape hatches or unreported dense online computation.

## Baselines and Targets

The main reference setting is W4A16 4-bit block-wise linear quantization with group size 128. Important reference points are:

- FP16 pretrained model quality and throughput;
- a fast 4-bit linear weight-only baseline;
- a stronger low-bit baseline with larger overhead;
- ablations that isolate whether quality gains survive when efficiency constraints are held fixed.

Targets should emphasize the tradeoff: lower perplexity or output error than a fast linear quantization baseline while maintaining lightweight model state and inference overhead. A result that improves quality by adding substantial unreported online computation should not count as a clean improvement.

## Evaluation Protocol

Evaluate all methods with the same pretrained model checkpoint, tokenizer, calibration samples, sequence length, bit width, quantization group size, and held-out evaluation splits. Calibration data must not include evaluation examples. Perplexity should use the same context length per model family as the paper: 8192 for LLaMA-3 and Qwen3 base models and 4096 for LLaMA-2.

When reporting runtime, run decoding at batch size 1 with the same prompt length, generation length, hardware class, software stack, and kernel options across methods. Runtime should be documented but not used as a scored metric across machines; scored efficiency metrics should use machine-independent quantities such as parameter counts, auxiliary state, operation counts, or samples processed. For stochastic evaluations or small reasoning benchmarks, average over fixed seeds.

Evaluation code must remain method-agnostic. It may inspect model outputs, quantized weights, and submitted efficiency metadata, but it must not import the reproduced method implementation.

## Packaged Small-Scale Evaluation

The packaged runnable reproduction uses compact outlier-heavy linear-layer
benchmarks. They report `relative_mse`, `output_snr_db`,
`weight_relative_mse`, `max_channel_abs`, and transform-overhead constraint
metrics. These small targets do not replace full LLM perplexity tables, but
they exercise the same W4A16 group-wise quantization problem under a lightweight
evaluation budget.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-29 08:52] - core_claim_plus
- CPU test job `79607e42-d2d` completed successfully and validated both runnable experiments.
- On `outlier_linear_g64_seed1`, ParoQuant reduced relative output MSE from RTN `0.0642` and scaling-only `0.0281` to `0.00160`, with `full_rotation_param_ratio` `0.158`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 24m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
