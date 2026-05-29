# Evaluation

## Metrics

Use benefit metrics that measure model quality after quantization and constraint metrics that measure whether the method preserves the intended efficiency regime.

- **Perplexity:** WikiText2 and C4 perplexity on the held-out test setting. Lower is better.
- **Local quantization error:** layer or linear-module output error between the original FP16 module and the quantized module under the same calibration/evaluation activations. Lower is better.
- **Decoding throughput:** generated tokens per second at batch size 1. Higher is better.
- **Relative throughput:** quantized throughput divided by FP16 throughput, and method throughput divided by the fast linear-quantization baseline. Higher is better.
- **Transform overhead:** learned transform parameters per quantization group, transform metadata per group, and online transform time or throughput loss. Lower overhead is better.
- **Independence constraint:** for any online group-local transform, report maximum channel reuse within one transform stage and the number of pair-overlap violations. Valid independent-pair structure has no overlap within a stage.

## Baselines and Targets

The paper's main reference setting is W4A16 4-bit block-wise linear quantization with group size 128. Important reference points are:

- FP16 pretrained model quality and throughput;
- AWQ as the fast 4-bit linear weight-only baseline;
- QTIP as a stronger but slower 4-bit vector-quantization baseline;
- ablations that isolate whether the quality gain comes from transform quality rather than only from fine-tuning quantizer parameters.

Targets should emphasize the tradeoff: lower perplexity or output error than AWQ-like fast linear quantization while maintaining a small throughput loss and lightweight transform state. A result that improves perplexity by using a dense online transform should not count as a clean improvement unless its overhead metrics remain competitive.

## Evaluation Protocol

Evaluate all methods with the same pretrained model checkpoint, tokenizer, calibration samples, sequence length, bit width, quantization group size, and held-out evaluation splits. Calibration data must not include evaluation examples. Perplexity should use the same context length per model family as the paper: 8192 for LLaMA-3 and Qwen3 base models and 4096 for LLaMA-2.

For throughput, run decoding at batch size 1 with the same prompt length, generation length, hardware class, software stack, and kernel options across methods. Report raw tokens per second and relative speedups. For stochastic evaluations or small reasoning benchmarks, average over the same seeds when applicable; the paper used seeds 42, 0, and 1 for GPQA and AIME and seed 42 for MMLU-Pro.

Evaluation code must remain method-agnostic. It may inspect model outputs, quantized weights, timing, and submitted transform metadata, but it must not import the reproduced method implementation.

## Packaged Small-Scale Evaluation

The first runnable reproduction uses `outlier_linear_g64`, a compact
outlier-heavy linear-layer benchmark. It reports `relative_mse`,
`output_snr_db`, `weight_relative_mse`, `max_channel_abs`, and sparse-transform
constraint metrics. This does not replace the paper's full LLM perplexity
tables, but it tests the core computational claim under the same W4A16
group-wise quantization procedure.
