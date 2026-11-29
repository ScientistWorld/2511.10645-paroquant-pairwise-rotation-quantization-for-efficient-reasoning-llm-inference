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
