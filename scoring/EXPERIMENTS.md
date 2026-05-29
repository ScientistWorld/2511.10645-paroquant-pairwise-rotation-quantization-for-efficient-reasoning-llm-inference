# Experiment Overview

## perplexity_quality

Tests whether a 4-bit weight-only quantized model preserves language-model quality on the paper's main perplexity benchmarks. This experiment establishes the central benefit side of the benchmark: a useful method should reduce the degradation caused by low-bit quantization under a fixed model and evaluation setup.

## transform_error_ablation

Tests whether the quality gain is visible in direct quantization-error measurements and in a controlled ablation-style comparison. The purpose is to separate genuine error reduction from noise in a single downstream metric or from unrelated changes in the evaluation stack.

## decoding_efficiency

Tests whether the submitted method keeps the practical inference advantage of low-bit quantization. This experiment measures whether any quality improvement is achieved without giving up the throughput benefit expected from weight-only quantized decoding.

## transform_structure

Tests whether the submitted method satisfies the lightweight-transform constraint that underlies the paper's efficiency claim. This experiment audits transform state size and online dependency structure so methods cannot trivially improve quality by adding dense or highly sequential computation.
