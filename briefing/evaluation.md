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
