# Experiment Overview

## outlier_linear_g64

This is the runnable core-claim experiment currently packaged in the workspace.
It checks whether a 4-bit quantization method can preserve full-precision
outputs on an outlier-heavy linear layer while keeping transform state sparse.
It compares the submitted method against lightweight reference artifacts under
the same quantization budget.

## outlier_linear_g64_seed1

This repeats the runnable target with a different random seed. It has the same
success criteria as the first target, but prevents the benchmark from depending
on a single sampled linear layer and calibration set.

## outlier_decoder_layerwise

This extends the target to a compact two-layer stack. It checks whether
quantization preserves final outputs when downstream calibration sees the
already quantized preceding layer, while preserving the same overhead
constraints.
