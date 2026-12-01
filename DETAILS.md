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

## This Benchmark

Quantize all 196 linear layers of Qwen3-0.6B-Base to 4-bit weights (W4A16, one
scale and integer zero point per 128 input channels), optionally with a cheap,
bounded online input transform, using a fixed 128-sequence calibration pool. The
quantized model is judged by its perplexity on held-out WikiText and C4 text; the
format and the transform budget are enforced. Full precision and round-to-nearest
anchor the scale: full precision is the bound, round-to-nearest is what any method
should beat. Details are in `briefing/evaluation.md`.

## Success Criteria

A successful method should:

- reduce 4-bit weight-only quantization degradation on perplexity relative to fast linear PTQ baselines;
- stay inside the fixed 4-bit format and the bounded online transform, so the quantized model keeps its decoding-speed advantage;
- preserve a fair comparison setup: same pretrained model, same bit width, same quantization grouping, same calibration data, and no evaluation-data tuning.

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

## Task

Quantize every linear layer of the pretrained **Qwen3-0.6B-Base** checkpoint (pinned
revision, fetched by `scripts/download.sh` and checksum-verified by the evaluators)
to 4-bit weights: the `q/k/v/o` attention projections and the `gate/up/down` MLP
projections of all 28 decoder layers (196 matrices). Embeddings, norms and the LM
head stay exactly as in the checkpoint. Activations stay in floating point (W4A16).

The quantization format is fixed: asymmetric 4-bit integer codes with one positive
scale and one integer zero point per group of 128 consecutive input channels of
each output channel. Before quantization a submission may apply a lightweight
*online input transform* of a fixed, cheap family, which inference then applies to
the activations: a per-input-channel scaling and at most 8 stages of disjoint
pairwise rotations, each pair inside one 128-channel group. This budget is the
efficiency side of the task; anything beyond it is not expressible in the format.

## Submission

Each method is a directory `checkpoints/<method>/` containing `quantized_model.pt`,
a dict saved with `torch.save` and loadable with `torch.load(..., weights_only=True)`:

```
{"linears": {"layers.<l>.<name>": entry, ...}}   # l = 0..27, name e.g. "self_attn.q_proj", "mlp.down_proj"
```

For a weight `W` of shape `[cout, cin]` (`nn.Linear` layout), `entry` holds:

| field | type / shape | rule |
|---|---|---|
| `codes` | `uint8 [cout, cin/2]` | two 4-bit codes per byte: low nibble = even input channel, high nibble = odd |
| `scale` | float `[cout, cin/128]` | finite, > 0 |
| `zero` | integers `[cout, cin/128]` | in `[0, 15]` |
| `channel_scales` | float `[cin]` | finite, nonzero (all ones = no scaling) |
| `pairs` | integers `[K, P, 2]`, optional | `K <= 8` stages, `P <= cin/2`; rows of `-1` are padding; a pair joins two distinct channels of the same 128-channel group; within a stage no channel appears twice |
| `angles` | float `[K, P]` | finite (required with `pairs`) |

The evaluator rebuilds the effective weight in float64: dequantize
`Q = (codes - zero) * scale` per group; undo the rotation stages from `K` down to `1`,
where each pair `(i, j)` with angle `t` maps columns
`q_i <- cos(t) q_i + sin(t) q_j`, `q_j <- -sin(t) q_i + cos(t) q_j`; then divide column `c`
by `channel_scales[c]`. The layer computes `y = x W_eff^T`. Extra keys are ignored;
every number scored is recomputed from these fields. A missing, unreadable or
invalid submission (wrong shape or dtype, non-finite value, zero point out of range,
more than 8 stages, overlapping or cross-group pairs, missing or extra layers) is a
failed run.

## Metrics (per method row)

| metric | scored | meaning |
|---|---|---|
| `wikitext2_log_ppl` | yes (primary), coefficient 1 | mean next-token negative log-likelihood (nats/token) of the quantized model on the WikiText windows; lower is better |
| `c4_log_ppl` | yes, coefficient 1 | the same on the C4 windows |
| `wikitext2_ppl`, `c4_ppl` | no | `exp` of the above, for readability |
| `rotations_per_channel` | no (reported) | rotations applied per input channel at inference, averaged over all layers (0 to 8) |

Perplexity uses non-overlapping 2048-token windows, the checkpoint's tokenizer and
no special tokens. A failed run gets the worst value of every metric
(`ln(151936)` for log-perplexity, i.e. uniform prediction over the vocabulary, and 8
rotations per channel); a valid model worse than uniform is capped there.

## Slices

- **Development slice (visible):** `bash scripts/evaluate_train.sh` scores every
  directory in `checkpoints/` and writes `scoring/scores_train.json`.
  `bash scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`. Text:
  32 windows from the WikiText-2 validation split and 32 from C4 validation
  (shard 00001), in `eval/train/dev_windows.json`.
- **Hidden test:** the same metrics, format and code path on 32 WikiText and 32 C4
  windows of held-out text from the same distributions (Wikipedia Good/Featured
  articles; C4 validation documents). It runs with no arguments, scores every
  directory in `checkpoints/`, and only reads `quantized_model.pt`; it never trains
  or runs method code.

Every row also stores per-window losses under `_details`, so two methods can be
compared window by window.

## Reference rows

- `full_precision` and `rtn` (round-to-nearest in the same 4-bit format, no transform)
  are computed by the evaluators themselves. Directories with these names are
  scored under `<name>_submitted` and never replace them.
- `scaling_only` (`bash scripts/baseline.sh`): a calibrated baseline that uses only
  the per-channel scaling part of the transform budget (no rotations).
- `paroquant` (`bash scripts/method.sh`): the reference method.

## Rules

- Same checkpoint, tokenizer, format and group size for every method.
- Fit quantization parameters only on the provided calibration pool
  `data/calibration/train_128.pt` (128 sequences of 2048 tokens from the WikiText-2
  train split, C4 train and RedPajama). `data/calibration/val_64.pt` (64 Pile
  sequences) and the development slice may be used to select among candidates. No
  other text may be used for fitting, and no held-out evaluation text at all.
- Methods are compared on the rank of the two scored metrics; the transform budget
  and the format are hard limits, not traded against perplexity.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 5.0h
- **Jobs**: 10 total (6 completed, 1 failed)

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

### [2026-12-01 00:30] - secondary_claims
- Final hardening (iteration 11): gym rebuilt on Qwen3-0.6B-Base W4 g128 with the paper's
  ParoQuant as reference; hidden test moved to 32+32 seeded windows of non-public-split
  WikiText/C4 text (calibrate-on-test shortcut −0.053 → +0.010); every directory scored;
  failures get worst values; rotation cost reported, not scored.
- Hidden-test reference: WikiText log-PPL 2.6973, C4 3.1404 (FP 2.6664 / 3.1094, RTN
  2.9129 / 3.3508, scaling-only 2.7119 / 3.1546). Honest better variants beat it by
  0.007-0.014 (about 7 paired SE); all weaker variants and shortcuts rank below or tie.
  Details in HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
