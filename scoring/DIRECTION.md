# Research Direction

## Research Problem

This benchmark is about improving post-training quantization for pretrained LLM inference. The scientific question is how to reduce low-bit weight quantization error while retaining the speed and memory advantages that make quantization useful in deployment.

## Core Contribution Area

Work should target quantization-friendly weight transformations within the allowed online-transform budget, quantizer fitting, rounding, or calibration procedures that improve the perplexity of the 4-bit model at fixed format and fixed calibration data. The contribution must be recognizable as a quantization method evaluated on a fixed pretrained model, not as a new model architecture or post-training alignment method.

## Approach Scope

In-bounds work includes how the transform's parameters (channel scales, rotation pairs and angles) are chosen, the calibration objective, the layer-wise or block-wise optimization schedule, quantizer initialization and fine-tuning, rounding procedures, and selection on the provided validation data and development slice.

## Out of Bounds

- Replacing the task with general model distillation, supervised fine-tuning, RL tuning, or test-set adaptation.
- Using any text other than the provided calibration pool for fitting, or any held-out evaluation text at all.
- Switching to another checkpoint, or changing embeddings, norms or the LM head.
- Higher effective precision, full-precision outlier storage or mixed-precision fallbacks (the format rejects them).
- Online transforms beyond the budget: dense or cross-group rotations, more than 8 stages, or dependent pairs within a stage (the format rejects them).
