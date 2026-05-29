# Evaluation Targets

## Runnable Target: outlier_linear_g64

Tests whether the implemented ParoQuant transform reduces output distortion on
an outlier-heavy linear layer under 4-bit group-wise quantization.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** `full_rotation_param_ratio`, `valid_pairs`
- **How to run evaluation:** `bash scripts/reproduce.sh`, then inspect
  `scoring/scores.json`.

## Runnable Target: outlier_linear_g64_seed1

Repeats the outlier-heavy linear-layer target with an independent random seed.
This gives future agents a second comparable setting and checks whether the
benefit survives a different sampled weight/input distribution.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** `full_rotation_param_ratio`, `valid_pairs`
- **How to run evaluation:** `bash scripts/run.sh` in the compute container,
  then inspect `scoring/scores.json`.

## Primary: perplexity_quality

Tests whether low-bit quantization preserves language-model quality under the paper's main W4A16 setting.

- **Metric:** `avg_ppl` (lower is better)
- **Supporting metrics:** `wikitext2_ppl`, `c4_ppl` (lower is better)
- **How to run evaluation:** quantize the fixed model checkpoints at 4-bit weight-only precision with group size 128, then evaluate held-out WikiText2 and C4 perplexity with the paper's context-length settings.

## Primary: transform_error_ablation

Tests whether the quantized model's benefit is reflected in lower quantization degradation under controlled ablation settings, not just in a single headline comparison.

- **Metric:** `c4_ppl` (lower is better)
- **Supporting metric:** `c4_ppl_gap_to_fp16` (lower is better)
- **How to run evaluation:** compare ablated quantized variants under the same model, calibration, and evaluation setup, then report held-out C4 perplexity and the gap from the FP16 model.

## Constraint: decoding_efficiency

Tests whether quality gains preserve the intended inference-efficiency regime.

- **Metric:** `avg_awq_throughput_ratio` (higher is better)
- **Supporting metrics:** `avg_speedup_over_fp16`, `throughput_tokens_per_s`, `throughput_overhead_pct_vs_awq` (higher speed is better, lower overhead is better)
- **How to run evaluation:** decode at batch size 1 on the same hardware/software setup for FP16, the fast linear-quantization baseline, and the submitted method.

## Constraint: transform_structure

Tests whether a submitted method keeps transform state and online dependencies lightweight enough to be comparable to the paper's efficiency claim.

- **Metric:** `learned_transform_params_per_group` (lower is better)
- **Supporting metrics:** `max_channel_reuse_per_stage`, `pair_overlap_violations`, `full_rotation_param_fraction` (lower is better)
- **How to run evaluation:** inspect submitted quantized artifacts or metadata for each quantization group and transform stage. Count learned transform parameters, channel reuse within each online stage, and overlapping pair violations.
