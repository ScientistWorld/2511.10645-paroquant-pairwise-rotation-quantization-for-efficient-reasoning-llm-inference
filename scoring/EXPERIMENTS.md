# Experiment Overview

## outlier_linear_g64

This is the runnable core-claim experiment currently packaged in the workspace.
It checks whether a 4-bit quantization method can preserve full-precision
outputs on an outlier-heavy linear layer while keeping transform state sparse.
It compares RTN, a scaling-only baseline, and ParoQuant.

## outlier_linear_g64_seed1

This repeats the runnable target with a different random seed. It has the same
success criteria as the first target, but prevents the benchmark from depending
on a single sampled linear layer and calibration set.

## outlier_decoder_layerwise

This extends the target to a compact two-layer stack. It checks whether
quantization preserves final outputs when downstream calibration sees the
already quantized preceding layer, while preserving the same sparse-transform
constraints.

## paper_qwen3_1p7b_perplexity_efficiency

This reference-only entry records the paper's reported Qwen3-1.7B WikiText2/C4
perplexity and batch-1 decoding speedup comparison. It is not reproduced by the
current small synthetic benchmark.

## paper_reasoning_average_accuracy

This reference-only entry records the paper's reported average reasoning
accuracy from Table 2. It is not reproduced by the current small synthetic
benchmark.
