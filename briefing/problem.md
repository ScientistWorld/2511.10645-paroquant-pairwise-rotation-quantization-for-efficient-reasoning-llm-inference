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
