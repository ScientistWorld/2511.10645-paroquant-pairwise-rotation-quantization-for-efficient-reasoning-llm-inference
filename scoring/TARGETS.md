# Evaluation Targets

## Runnable Target: outlier_linear_g64

Tests whether a submitted 4-bit quantization method reduces output distortion
on an outlier-heavy linear layer under fixed group-wise quantization.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** transform-state ratio and active transform operation
  count, reported as `full_rotation_param_ratio` and `valid_pairs`
- **How to run evaluation:** `bash scripts/reproduce.sh`, then inspect
  `scoring/scores.json`.

## Runnable Target: outlier_linear_g64_seed1

Repeats the outlier-heavy linear-layer target with an independent random seed.
This gives future agents a second comparable setting and checks whether the
benefit survives a different sampled weight/input distribution.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** transform-state ratio and active transform operation
  count, reported as `full_rotation_param_ratio` and `valid_pairs`
- **How to run evaluation:** `bash scripts/run.sh` in the compute container,
  then inspect `scoring/scores.json`.

## Runnable Target: outlier_decoder_layerwise

Tests whether the quantization benefit survives a compact layer-wise setting
where downstream components receive outputs from already quantized preceding
components.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** transform-state ratio and active transform operation
  count, reported as `full_rotation_param_ratio` and `valid_pairs`
- **How to run evaluation:** `bash scripts/run.sh` in the compute container,
  then inspect `scoring/scores.json`.

## Reference-Only Paper Targets

`scoring/reference.json` also records paper-reported Qwen3-1.7B perplexity and
efficiency numbers from Tables 1 and 4, plus the Table 2 reasoning average. The
current runnable gym does not claim those full-LLM targets; they are included so
future agents can extend the environment without re-extracting the paper tables.
