# Scientist Constraints

## Model

Use the same pretrained checkpoints as the benchmark experiment being run. The primary small-to-midscale targets are LLaMA-3-8B base and Qwen3 base models under 4-bit weight-only quantization. Do not switch to a larger or instruction-tuned checkpoint for a base-model perplexity target. The paper's contribution is the quantization procedure, not scaling the underlying model.

## Quantization Setting

Use W4A16 weight-only quantization unless an experiment explicitly states otherwise. The main comparison must use 4-bit weights, FP16 activations, and block-wise/group-wise quantization along the input-channel dimension with group size 128. A scientist may improve quantization algorithms or transforms, but may not claim improvement by using higher bit width, mixed precision outlier escape hatches, or a smaller effective quantization group without reporting that as a separate non-comparable setting.

## Calibration Data

Use only the benchmark-provided calibration sources for transform or quantizer fitting. The paper's main setup uses samples from WikiText2, C4, and RedPajama for training-style calibration and Pile samples for validation-style selection. Do not use held-out WikiText2/C4 test windows, downstream benchmark labels, or generated answers from evaluation tasks for fitting or selecting quantization parameters.

## Evaluation Data

Perplexity must be measured on held-out WikiText2 and C4 test data using the same tokenizer and context lengths as the target model family. Throughput comparisons must use the same prompts, generation length, batch size, hardware class, and software stack across methods. Report all failed or out-of-memory configurations rather than silently dropping difficult cases.

## Efficiency Accounting

Report the online transform cost and transform metadata for every submitted method. Dense matrix transforms, sequential channel dependencies, larger calibration compute, or extra high-precision residual weights are allowed only if their overhead is included in the constraint metrics. A method that improves perplexity by hiding substantial extra FP16 computation should score worse on the efficiency targets.

## Compliance Checklist

- [ ] Same pretrained checkpoint as the target experiment
- [ ] W4A16, 4-bit weights, FP16 activations for main results
- [ ] Quantization group size is 128 for comparable main results
- [ ] No evaluation split or downstream labels used for calibration or model selection
- [ ] Perplexity evaluated on held-out WikiText2 and C4 with fixed context length
- [ ] Throughput measured with matched batch size, prompts, generation length, hardware, and software
- [ ] Transform parameter count and online dependency metrics reported
- [ ] Any deviation from the main setting is reported as a separate, non-comparable result
