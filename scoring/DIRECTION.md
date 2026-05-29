# Research Direction

## Research Problem

This benchmark is about improving post-training quantization for pretrained LLM inference. The scientific question is how to reduce low-bit weight quantization error while retaining the speed and memory advantages that make quantization useful in deployment.

## Core Contribution Area

Work should target quantization-friendly weight or activation transformations, quantizer fitting, or calibration procedures that improve the quality-efficiency tradeoff for 4-bit LLM inference. The contribution must be recognizable as a quantization method evaluated on fixed pretrained models, not as a new model architecture or post-training alignment method.

## Approach Scope

In-bounds work includes changing the transform parameterization, pair or channel grouping policy, calibration objective, layer-wise optimization schedule, quantizer initialization, quantizer fine-tuning, metadata encoding, or inference kernel strategy. Improvements may alter how transform overhead is distributed between offline preprocessing and online inference, but all such costs must be measured.

## Out of Bounds

- Replacing the task with general model distillation, supervised fine-tuning, RL tuning, or test-set adaptation.
- Switching to larger, newer, or instruction-tuned model checkpoints to improve perplexity or downstream scores.
- Using higher effective precision, unreported FP16 outlier storage, or mixed-precision fallbacks while presenting the result as the same 4-bit setting.
- Optimizing for downstream benchmark labels or held-out perplexity windows.
- Ignoring efficiency constraints, such as using dense online matrix multiplication or sequential transforms without reporting throughput and transform-structure penalties.
